from __future__ import annotations

import argparse
import gc
import os
import random
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from config import TrainingConfig
from dataset import (
    SingleFileActivationDataset,
    SingleFileActivationSequenceDataset,
    build_file_to_samples,
    build_sample_to_file,
    collate_activation_sequences,
    get_samples_for_file,
    infer_act_dim,
    load_metadata,
)
from model import CacheableTransformerPredictor, GRUPredictor, TransformerPredictor
from trainer import (
    append_jsonl,
    eval_one_file_streaming,
    save_checkpoint,
    set_seed,
    train_one_loader,
    train_one_streaming_loader,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a GRU predictor on activation sequences.")
    parser.add_argument("--metadata-path", type=str, default=None)
    parser.add_argument("--safetensor-dir", type=str, default=None)
    parser.add_argument("--val-metadata-path", type=str, default=None)
    parser.add_argument("--val-safetensor-dir", type=str, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--torch-num-threads", type=int, default=None)
    parser.add_argument("--torch-num-interop-threads", type=int, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainingConfig:
    config = TrainingConfig()
    if args.resume_from is not None:
        resume_path = Path(args.resume_from).expanduser().resolve()
        checkpoint = torch.load(resume_path, map_location="cpu")
        config = TrainingConfig(**checkpoint["config"])

    if args.metadata_path is not None:
        config.metadata_path = args.metadata_path
    if args.safetensor_dir is not None:
        config.safetensor_dir = args.safetensor_dir
    if args.val_metadata_path is not None:
        config.val_metadata_path = args.val_metadata_path
    if args.val_safetensor_dir is not None:
        config.val_safetensor_dir = args.val_safetensor_dir
    if args.save_dir is not None:
        config.save_dir = args.save_dir
    if args.num_epochs is not None:
        config.num_epochs = args.num_epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.learning_rate is not None:
        config.learning_rate = args.learning_rate
    if args.torch_num_threads is not None:
        config.torch_num_threads = args.torch_num_threads
    if args.torch_num_interop_threads is not None:
        config.torch_num_interop_threads = args.torch_num_interop_threads
    return config


def apply_cpu_thread_limits(config: TrainingConfig) -> None:
    if config.torch_num_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(config.torch_num_threads)
        os.environ["MKL_NUM_THREADS"] = str(config.torch_num_threads)
        os.environ["OPENBLAS_NUM_THREADS"] = str(config.torch_num_threads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(config.torch_num_threads)
        torch.set_num_threads(config.torch_num_threads)

    if config.torch_num_interop_threads > 0:
        torch.set_num_interop_threads(config.torch_num_interop_threads)

    print(
        "CPU thread limits: "
        f"torch_num_threads={torch.get_num_threads()}, "
        f"torch_num_interop_threads={torch.get_num_interop_threads()}, "
        f"num_workers={config.num_workers}"
    )


def infer_act_dim_from_files(
    safetensor_paths: list[Path],
    file_to_samples: dict[str, list[str]],
) -> int:
    for file_path in safetensor_paths:
        sample_ids = get_samples_for_file(file_to_samples, file_path)
        if not sample_ids:
            continue
        data = load_file(str(file_path))
        try:
            return infer_act_dim(data, sample_ids)
        finally:
            del data
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    raise ValueError("Could not infer act_dim from any safetensors file.")


def build_model(config: TrainingConfig, act_dim: int) -> nn.Module:
    if config.model_type == "gru":
        return GRUPredictor(
            act_dim=act_dim,
            model_dim=config.gru_model_dim,
            hidden_dim=config.gru_hidden_dim,
            num_layers=config.gru_num_layers,
            dropout=config.gru_dropout,
        )

    if config.model_type in {"transformer", "cacheable_transformer"}:
        if config.transformer_model_dim % config.transformer_num_heads != 0:
            raise ValueError(
                "transformer_model_dim must be divisible by transformer_num_heads: "
                f"{config.transformer_model_dim} % {config.transformer_num_heads} != 0"
            )
        if config.model_type == "cacheable_transformer":
            return CacheableTransformerPredictor(
                act_dim=act_dim,
                input_len=config.input_len,
                model_dim=config.transformer_model_dim,
                num_heads=config.transformer_num_heads,
                ffn_dim=config.transformer_ffn_dim,
                num_layers=config.transformer_num_layers,
                dropout=config.transformer_dropout,
            )
        return TransformerPredictor(
            act_dim=act_dim,
            input_len=config.input_len,
            model_dim=config.transformer_model_dim,
            num_heads=config.transformer_num_heads,
            ffn_dim=config.transformer_ffn_dim,
            num_layers=config.transformer_num_layers,
            dropout=config.transformer_dropout,
        )

    raise ValueError(f"Unsupported model_type: {config.model_type}")


def format_model_hparams(config: TrainingConfig) -> str:
    if config.model_type == "gru":
        return (
            f"model_type=gru, input_len={config.input_len}, prediction_target={config.prediction_target}, "
            f"gru_model_dim={config.gru_model_dim}, gru_hidden_dim={config.gru_hidden_dim}, "
            f"gru_num_layers={config.gru_num_layers}, gru_dropout={config.gru_dropout}"
        )
    if config.model_type in {"transformer", "cacheable_transformer"}:
        return (
            f"model_type={config.model_type}, input_len={config.input_len}, "
            f"prediction_target={config.prediction_target}, "
            f"transformer_model_dim={config.transformer_model_dim}, "
            f"transformer_num_layers={config.transformer_num_layers}, "
            f"transformer_num_heads={config.transformer_num_heads}, "
            f"transformer_ffn_dim={config.transformer_ffn_dim}, "
            f"transformer_dropout={config.transformer_dropout}"
        )
    return f"model_type={config.model_type}"


def run_validation(
    model: nn.Module,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    global_step: int,
    config: TrainingConfig,
    file_to_samples: dict[str, list[str]],
    safetensor_paths: list[Path],
    log_path: Path,
    summary_log_path: Path,
) -> float | None:
    if not safetensor_paths:
        print(f"[Val][Epoch {epoch}] skip: no validation files found")
        append_jsonl(
            log_path,
            {
                "event": "val_skip_no_files",
                "epoch": epoch,
                "global_step": global_step,
            },
        )
        return None

    print(f"[Val][Epoch {epoch}] starting validation over {len(safetensor_paths)} files")
    append_jsonl(
        log_path,
        {
            "event": "val_start",
            "epoch": epoch,
            "num_files": len(safetensor_paths),
            "global_step": global_step,
        },
    )

    file_losses: list[float] = []
    aggregate_sums: dict[str, float] = {}
    aggregate_weights: dict[str, float] = {}
    enabled_metrics = set(config.val_metrics)
    for file_idx, file_path in enumerate(safetensor_paths):
        print(f"[Val][Epoch {epoch}] [File {file_idx + 1}/{len(safetensor_paths)}] loading {file_path.name}")
        append_jsonl(
            log_path,
            {
                "event": "val_file_start",
                "epoch": epoch,
                "file_index": file_idx,
                "num_files": len(safetensor_paths),
                "file_name": file_path.name,
                "global_step": global_step,
            },
        )

        data = load_file(str(file_path))
        sample_ids = get_samples_for_file(file_to_samples, file_path)
        if not sample_ids:
            print(f"[Val][Epoch {epoch}] skip file without metadata samples: {file_path.name}")
            append_jsonl(
                log_path,
                {
                    "event": "val_file_skip_no_metadata",
                    "epoch": epoch,
                    "file_index": file_idx,
                    "file_name": file_path.name,
                    "global_step": global_step,
                },
            )
            del data
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        print(f"[Val][Epoch {epoch}] [File {file_path.name}] start streaming eval")
        file_metrics = eval_one_file_streaming(
            model=model,
            data=data,
            sample_ids=sample_ids,
            input_len=config.input_len,
            prediction_target=config.prediction_target,
            batch_size=config.batch_size,
            criterion=criterion,
            device=device,
            epoch=epoch,
            file_name=file_path.name,
            log_interval=config.log_interval,
            global_step=global_step,
            quantization_bits=config.quantization_bits,
            compression_level=config.compression_level,
            near_zero_thresholds=config.near_zero_thresholds,
            enabled_metrics=enabled_metrics,
            log_path=log_path,
        )
        main_metric = file_metrics.get("predictor_delta_mse", file_metrics["loss"])
        file_losses.append(main_metric)
        sample_count = file_metrics["sample_count"]
        numel = file_metrics["numel"]
        for key, value in file_metrics.items():
            if key in {"sample_count", "numel"}:
                continue
            weight = sample_count if ("delta_mse" in key or "cosine_similarity" in key or key == "loss") else numel
            aggregate_sums[key] = aggregate_sums.get(key, 0.0) + value * weight
            aggregate_weights[key] = aggregate_weights.get(key, 0.0) + weight

        print(f"[Val][Epoch {epoch}] [File {file_path.name}] completed main_metric={main_metric:.6f}")
        append_jsonl(
            log_path,
            {
                "event": "val_file_complete",
                "epoch": epoch,
                "file_index": file_idx,
                "num_files": len(safetensor_paths),
                "file_name": file_path.name,
                **file_metrics,
                "global_step": global_step,
            },
        )

        del data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not file_losses:
        print(f"[Val][Epoch {epoch}] skip: no valid validation subsequences")
        append_jsonl(
            log_path,
            {
                "event": "val_skip_no_valid_subsequence",
                "epoch": epoch,
                "global_step": global_step,
            },
        )
        return None

    summary = {
        key: aggregate_sums[key] / max(aggregate_weights[key], 1.0) for key in aggregate_sums
    }
    val_loss = summary.get("predictor_delta_mse", summary["loss"])

    summary_text = build_validation_summary_text(epoch, summary, config.near_zero_thresholds, enabled_metrics)
    print(summary_text)
    append_text_block(summary_log_path, summary_text)
    append_jsonl(
        log_path,
        {
            "event": "val_epoch_complete",
            "epoch": epoch,
            **summary,
            "global_step": global_step,
        },
    )
    return val_loss


def build_validation_summary_text(
    epoch: int,
    metrics: dict[str, float],
    thresholds: list[float],
    enabled_metrics: set[str],
) -> str:
    lines = [f"[Val][Epoch {epoch}] Summary", f"  Loss                 predictor={metrics['loss']:.6f}"]
    if "delta_mse" in enabled_metrics:
        lines.append(
            f"  Delta MSE            zero={metrics['zero_delta_mse']:.6f}  "
            f"predictor={metrics['predictor_delta_mse']:.6f}"
        )
    if "cosine_similarity" in enabled_metrics:
        lines.append(
            f"  Cosine Similarity    zero={metrics['zero_cosine_similarity']:.6f}  "
            f"predictor={metrics['predictor_cosine_similarity']:.6f}"
        )
    if "residual_energy_ratio" in enabled_metrics:
        lines.append(
            f"  Energy Ratio vs Raw  raw={metrics['raw_residual_energy_ratio']:.6f}  "
            f"zero={metrics['zero_residual_energy_ratio']:.6f}  "
            f"predictor={metrics['predictor_residual_energy_ratio']:.6f}"
        )
    if "residual_l1_ratio" in enabled_metrics:
        lines.append(
            f"  L1 Ratio vs Raw      raw={metrics['raw_residual_l1_ratio']:.6f}  "
            f"zero={metrics['zero_residual_l1_ratio']:.6f}  "
            f"predictor={metrics['predictor_residual_l1_ratio']:.6f}"
        )
    if "near_zero_fraction" in enabled_metrics:
        for tau in thresholds:
            suffix = format_threshold_suffix_local(tau)
            lines.append(
                f"  Near-Zero<{tau:g}      raw={metrics[f'raw_near_zero_fraction_{suffix}']:.6f}  "
                f"zero={metrics[f'zero_near_zero_fraction_{suffix}']:.6f}  "
                f"predictor={metrics[f'predictor_near_zero_fraction_{suffix}']:.6f}"
            )
    if "quantized_entropy" in enabled_metrics:
        lines.append(
            f"  Quantized Entropy    raw={metrics['raw_quantized_entropy']:.6f}  "
            f"zero={metrics['zero_quantized_entropy']:.6f}  "
            f"predictor={metrics['predictor_quantized_entropy']:.6f}"
        )
    if "bits_per_element" in enabled_metrics:
        lines.append(
            f"  Bits / Element       raw={metrics['raw_bits_per_element']:.6f}  "
            f"zero={metrics['zero_bits_per_element']:.6f}  "
            f"predictor={metrics['predictor_bits_per_element']:.6f}"
        )
    if "reconstruction_mse" in enabled_metrics:
        lines.append(
            f"  Reconstruction MSE   raw={metrics['raw_reconstruction_mse']:.6f}  "
            f"zero={metrics['zero_reconstruction_mse']:.6f}  "
            f"predictor={metrics['predictor_reconstruction_mse']:.6f}"
        )
    return "\n".join(lines)


def format_threshold_suffix_local(value: float) -> str:
    text = f"{value:.0e}".replace("-", "m").replace("+", "")
    return text.replace(".", "_")


def append_text_block(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(text)
        fp.write("\n\n")


def main() -> None:
    args = parse_args()
    config = build_config(args)
    apply_cpu_thread_limits(config)
    set_seed(config.seed)

    metadata = load_metadata(config.metadata_path)
    sample_to_file = build_sample_to_file(metadata)
    file_to_samples = build_file_to_samples(sample_to_file)
    val_file_to_samples: dict[str, list[str]] = {}

    if config.run_validation:
        val_metadata = load_metadata(config.val_metadata_path)
        val_sample_to_file = build_sample_to_file(val_metadata)
        val_file_to_samples = build_file_to_samples(val_sample_to_file)

    safetensor_paths = config.resolved_safetensor_paths()
    if not safetensor_paths:
        raise FileNotFoundError("No .safetensors files were found.")
    val_safetensor_paths = config.resolved_val_safetensor_paths() if config.run_validation else []

    device = torch.device(config.device)
    start_epoch = 1
    global_step = 0
    start_file_index = 0
    best_val_loss: float | None = None
    resume_path = Path(args.resume_from).expanduser().resolve() if args.resume_from else None

    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location=device)
        act_dim = int(checkpoint["act_dim"])
    else:
        checkpoint = None
        act_dim = infer_act_dim_from_files(safetensor_paths, file_to_samples)

    model = build_model(config, act_dim).to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint["global_step"])
        start_file_index = int(checkpoint.get("next_file_index", 0))
        best_val_loss = checkpoint.get("best_val_loss")
        print(
            f"Resumed from {resume_path.name}: "
            f"start_epoch={start_epoch}, start_file_index={start_file_index}, "
            f"global_step={global_step}, act_dim={act_dim}, best_val_loss={best_val_loss}"
        )
        print(f"Model hyperparameters: {format_model_hparams(config)}")
    else:
        print(
            f"Starting training from scratch: "
            f"num_epochs={config.num_epochs}, device={device.type}, act_dim={act_dim}"
        )
        print(f"Model hyperparameters: {format_model_hparams(config)}")

    save_dir = Path(config.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_path = save_dir / config.train_log_name
    summary_log_path = save_dir / config.val_summary_log_name

    if checkpoint is None:
        append_jsonl(
            log_path,
            {
                "event": "train_start",
                "num_epochs": config.num_epochs,
                "device": device.type,
                "act_dim": act_dim,
                "seed": config.seed,
            },
        )
    else:
        append_jsonl(
            log_path,
            {
                "event": "train_resume",
                "resume_from": str(resume_path),
                "start_epoch": start_epoch,
                "start_file_index": start_file_index,
                "global_step": global_step,
                "act_dim": act_dim,
            },
        )

    for epoch in range(start_epoch, config.num_epochs + 1):
        epoch_paths = list(safetensor_paths)
        if config.shuffle_files:
            random.Random(config.seed + epoch).shuffle(epoch_paths)

        file_begin = start_file_index if epoch == start_epoch else 0
        if file_begin > 0:
            message = (
                f"[Epoch {epoch}] resume will skip the first {file_begin} files "
                f"and continue from file {file_begin + 1}/{len(epoch_paths)}"
            )
        else:
            message = f"[Epoch {epoch}] starting with file 1/{len(epoch_paths)}"
        print(message)
        append_jsonl(
            log_path,
            {
                "event": "epoch_start",
                "epoch": epoch,
                "num_files": len(epoch_paths),
                "start_file_index": file_begin,
            },
        )

        for file_idx, file_path in enumerate(epoch_paths[file_begin:], start=file_begin):
            load_message = (
                f"[Epoch {epoch}] [File {file_idx + 1}/{len(epoch_paths)}] "
                f"loading {file_path.name} (global_step={global_step})"
            )
            print(load_message)
            append_jsonl(
                log_path,
                {
                    "event": "file_start",
                    "epoch": epoch,
                    "file_index": file_idx,
                    "num_files": len(epoch_paths),
                    "file_name": file_path.name,
                    "global_step": global_step,
                },
            )
            data = load_file(str(file_path))
            sample_ids = get_samples_for_file(file_to_samples, file_path)
            if not sample_ids:
                print(f"Skip file without metadata samples: {file_path.name}")
                append_jsonl(
                    log_path,
                    {
                        "event": "file_skip_no_metadata",
                        "epoch": epoch,
                        "file_index": file_idx,
                        "file_name": file_path.name,
                        "global_step": global_step,
                    },
                )
                del data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            if config.model_type == "gru":
                dataset = SingleFileActivationSequenceDataset(
                    data=data,
                    sample_ids=sample_ids,
                    warmup_len=config.input_len,
                    shuffle_samples=config.shuffle_subsequences,
                    seed=config.seed + epoch,
                )
            else:
                dataset = SingleFileActivationDataset(
                    data=data,
                    sample_ids=sample_ids,
                    input_len=config.input_len,
                    prediction_target=config.prediction_target,
                    shuffle_subsequences=config.shuffle_subsequences,
                    seed=config.seed + epoch,
                )
            if len(dataset) == 0:
                print(f"Skip file without valid training sequences: {file_path.name}")
                append_jsonl(
                    log_path,
                    {
                        "event": "file_skip_no_training_sequence",
                        "epoch": epoch,
                        "file_index": file_idx,
                        "file_name": file_path.name,
                        "global_step": global_step,
                    },
                )
                del dataset
                del data
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            if config.model_type == "gru":
                loader = DataLoader(
                    dataset,
                    batch_size=config.batch_size,
                    shuffle=False,
                    num_workers=config.num_workers,
                    pin_memory=config.pin_memory and device.type == "cuda",
                    collate_fn=collate_activation_sequences,
                )
                avg_loss, global_step = train_one_streaming_loader(
                    model=model,
                    loader=loader,
                    optimizer=optimizer,
                    device=device,
                    epoch=epoch,
                    file_name=file_path.name,
                    warmup_len=config.input_len,
                    prediction_target=config.prediction_target,
                    log_interval=config.log_interval,
                    grad_clip=config.grad_clip,
                    global_step=global_step,
                    log_path=log_path,
                )
            else:
                loader = DataLoader(
                    dataset,
                    batch_size=config.batch_size,
                    shuffle=False,
                    num_workers=config.num_workers,
                    pin_memory=config.pin_memory and device.type == "cuda",
                )
                avg_loss, global_step = train_one_loader(
                    model=model,
                    loader=loader,
                    optimizer=optimizer,
                    criterion=criterion,
                    device=device,
                    epoch=epoch,
                    file_name=file_path.name,
                    log_interval=config.log_interval,
                    grad_clip=config.grad_clip,
                    global_step=global_step,
                    log_path=log_path,
                )
            print(f"[Epoch {epoch}] [File {file_path.name}] completed avg_loss={avg_loss:.6f}")
            append_jsonl(
                log_path,
                {
                    "event": "file_complete",
                    "epoch": epoch,
                    "file_index": file_idx,
                    "num_files": len(epoch_paths),
                    "file_name": file_path.name,
                    "avg_loss": avg_loss,
                    "global_step": global_step,
                    "num_training_items": len(dataset),
                },
            )

            latest_path = save_dir / "latest.pt"
            save_checkpoint(
                save_path=latest_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                config=config,
                act_dim=act_dim,
                next_file_index=file_idx + 1,
                best_val_loss=best_val_loss,
            )

            del loader
            del dataset
            del data
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if config.run_validation and config.val_every_epoch:
            val_loss = run_validation(
                model=model,
                criterion=criterion,
                device=device,
                epoch=epoch,
                global_step=global_step,
                config=config,
                file_to_samples=val_file_to_samples,
                safetensor_paths=val_safetensor_paths,
                log_path=log_path,
                summary_log_path=summary_log_path,
            )
            if (
                val_loss is not None
                and config.save_best_checkpoint
                and (best_val_loss is None or val_loss < best_val_loss)
            ):
                best_val_loss = val_loss
                best_path = save_dir / "best.pt"
                save_checkpoint(
                    save_path=best_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    global_step=global_step,
                    config=config,
                    act_dim=act_dim,
                    next_file_index=0,
                    best_val_loss=best_val_loss,
                )
                print(f"[Val][Epoch {epoch}] saved new best checkpoint to {best_path} with loss={val_loss:.6f}")
                append_jsonl(
                    log_path,
                    {
                        "event": "best_checkpoint_saved",
                        "epoch": epoch,
                        "best_path": str(best_path),
                        "best_val_loss": best_val_loss,
                        "global_step": global_step,
                    },
                )

        should_save_epoch_checkpoint = (
            config.checkpoint_save_interval > 0 and epoch % config.checkpoint_save_interval == 0
        )
        if should_save_epoch_checkpoint:
            epoch_path = save_dir / f"epoch_{epoch}.pt"
            save_checkpoint(
                save_path=epoch_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                config=config,
                act_dim=act_dim,
                next_file_index=0,
                best_val_loss=best_val_loss,
            )
            append_jsonl(
                log_path,
                {
                    "event": "epoch_checkpoint",
                    "epoch": epoch,
                    "checkpoint_path": str(epoch_path),
                    "global_step": global_step,
                },
            )

        latest_path = save_dir / "latest.pt"
        save_checkpoint(
            save_path=latest_path,
            model=model,
            optimizer=optimizer,
            epoch=min(epoch + 1, config.num_epochs + 1),
            global_step=global_step,
            config=config,
            act_dim=act_dim,
            next_file_index=0,
            best_val_loss=best_val_loss,
        )
        append_jsonl(
            log_path,
            {
                "event": "epoch_complete",
                "epoch": epoch,
                "latest_path": str(latest_path),
                "global_step": global_step,
            },
        )


if __name__ == "__main__":
    main()
