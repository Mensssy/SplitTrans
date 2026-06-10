from __future__ import annotations

import json
import math
import random
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from config import TrainingConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch_to_device(
    batch: tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor | list[int]],
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str], torch.Tensor | list[int]]:
    x, y, sample_ids, start_indices = batch
    x = x.to(device, non_blocking=True)
    y = y.to(device, non_blocking=True)
    if dtype is not None:
        x = x.to(dtype=dtype)
        y = y.to(dtype=dtype)
    return x, y, sample_ids, start_indices


def tensor_debug_stats(name: str, tensor: torch.Tensor) -> dict[str, float | str | int]:
    finite_mask = torch.isfinite(tensor)
    finite_values = tensor[finite_mask]
    stats: dict[str, float | str | int] = {
        "name": name,
        "shape": tuple(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "numel": int(tensor.numel()),
        "nan_count": int(torch.isnan(tensor).sum().item()),
        "inf_count": int(torch.isinf(tensor).sum().item()),
    }
    if finite_values.numel() > 0:
        stats["min"] = float(finite_values.min().item())
        stats["max"] = float(finite_values.max().item())
        stats["mean"] = float(finite_values.mean().item())
        stats["std"] = float(finite_values.std().item()) if finite_values.numel() > 1 else 0.0
    else:
        stats["min"] = float("nan")
        stats["max"] = float("nan")
        stats["mean"] = float("nan")
        stats["std"] = float("nan")
    return stats


def raise_on_non_finite(
    *,
    tensor: torch.Tensor,
    tensor_name: str,
    stage: str,
    epoch: int,
    file_name: str,
    step: int,
    extra_tensors: list[tuple[str, torch.Tensor]] | None = None,
) -> None:
    if torch.isfinite(tensor).all():
        return

    details = [
        {
            "stage": stage,
            "epoch": epoch,
            "file_name": file_name,
            "step": step,
        },
        tensor_debug_stats(tensor_name, tensor),
    ]
    if extra_tensors is not None:
        for name, extra_tensor in extra_tensors:
            details.append(tensor_debug_stats(name, extra_tensor))

    message = "Non-finite tensor detected:\n" + json.dumps(details, ensure_ascii=True, indent=2)
    raise RuntimeError(message)


def train_one_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    file_name: str,
    log_interval: int,
    grad_clip: float,
    global_step: int,
    log_path: str | Path | None = None,
) -> tuple[float, int]:
    model.train()
    running_loss = 0.0
    total_steps = len(loader)
    model_dtype = next(model.parameters()).dtype

    for step, batch in enumerate(loader, start=1):
        x, y, _, _ = move_batch_to_device(batch, device, dtype=model_dtype)
        raise_on_non_finite(
            tensor=x,
            tensor_name="train_input",
            stage="train_before_forward",
            epoch=epoch,
            file_name=file_name,
            step=step,
            extra_tensors=[("train_target", y)],
        )

        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        raise_on_non_finite(
            tensor=pred,
            tensor_name="train_pred",
            stage="train_after_forward",
            epoch=epoch,
            file_name=file_name,
            step=step,
            extra_tensors=[("train_input", x), ("train_target", y)],
        )
        loss = criterion(pred, y)
        raise_on_non_finite(
            tensor=loss.reshape(1),
            tensor_name="train_loss",
            stage="train_after_loss",
            epoch=epoch,
            file_name=file_name,
            step=step,
            extra_tensors=[("train_pred", pred), ("train_input", x), ("train_target", y)],
        )
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()

        loss_value = float(loss.item())
        running_loss += loss_value
        global_step += 1

        if step % log_interval == 0 or step == total_steps:
            avg_loss = running_loss / step
            print(
                f"[Epoch {epoch}] [File {file_name}] "
                f"[Step {step}/{total_steps}] "
                f"loss={loss_value:.6f} avg_loss={avg_loss:.6f} global_step={global_step}"
            )
            if log_path is not None:
                append_jsonl(
                    log_path,
                    {
                        "event": "batch_log",
                        "epoch": epoch,
                        "file_name": file_name,
                        "step": step,
                        "total_steps": total_steps,
                        "loss": loss_value,
                        "avg_loss": avg_loss,
                        "global_step": global_step,
                    },
                )

    avg_loss = running_loss / max(total_steps, 1)
    return avg_loss, global_step


def train_one_streaming_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    file_name: str,
    warmup_len: int,
    prediction_target: str,
    log_interval: int,
    grad_clip: float,
    global_step: int,
    log_path: str | Path | None = None,
) -> tuple[float, int]:
    if not hasattr(model, "encode") or not hasattr(model, "predict_from_hidden"):
        raise TypeError("Streaming training requires a model with encode() and predict_from_hidden().")

    model.train()
    running_loss = 0.0
    total_steps = len(loader)
    model_dtype = next(model.parameters()).dtype

    for step, batch in enumerate(loader, start=1):
        seq, _, lengths = batch
        seq = seq.to(device, non_blocking=True, dtype=model_dtype)
        lengths = lengths.to(device, non_blocking=True)
        raise_on_non_finite(
            tensor=seq,
            tensor_name="train_stream_sequence",
            stage="train_stream_before_forward",
            epoch=epoch,
            file_name=file_name,
            step=step,
        )

        optimizer.zero_grad(set_to_none=True)
        _, hidden = model.encode(seq[:, :warmup_len, :])
        max_len = int(lengths.max().item())
        loss_sum = seq.new_zeros(())
        loss_count = 0

        for pos in range(warmup_len, max_len):
            active = lengths > pos
            if not bool(active.any().item()):
                continue

            pred = model.predict_from_hidden(hidden)
            true_current = seq[:, pos, :]
            if prediction_target == "delta":
                target = true_current - seq[:, pos - 1, :]
            elif prediction_target == "next_activation":
                target = true_current
            else:
                raise ValueError(f"Unsupported prediction_target: {prediction_target}")

            step_loss = F.mse_loss(pred[active], target[active], reduction="mean")
            loss_sum = loss_sum + step_loss
            loss_count += 1

            _, next_hidden = model.encode(seq[:, pos : pos + 1, :], hidden)
            active_hidden = active.view(1, -1, 1)
            hidden = torch.where(active_hidden, next_hidden, hidden)

        if loss_count == 0:
            continue

        loss = loss_sum / loss_count
        raise_on_non_finite(
            tensor=loss.reshape(1),
            tensor_name="train_stream_loss",
            stage="train_stream_after_loss",
            epoch=epoch,
            file_name=file_name,
            step=step,
            extra_tensors=[("train_stream_sequence", seq)],
        )
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

        optimizer.step()

        loss_value = float(loss.item())
        running_loss += loss_value
        global_step += 1

        if step % log_interval == 0 or step == total_steps:
            avg_loss = running_loss / step
            print(
                f"[Epoch {epoch}] [File {file_name}] "
                f"[Stream Step {step}/{total_steps}] "
                f"loss={loss_value:.6f} avg_loss={avg_loss:.6f} global_step={global_step}"
            )
            if log_path is not None:
                append_jsonl(
                    log_path,
                    {
                        "event": "stream_batch_log",
                        "epoch": epoch,
                        "file_name": file_name,
                        "step": step,
                        "total_steps": total_steps,
                        "loss": loss_value,
                        "avg_loss": avg_loss,
                        "global_step": global_step,
                    },
                )

    avg_loss = running_loss / max(total_steps, 1)
    return avg_loss, global_step


def eval_one_file_streaming(
    model: nn.Module,
    data: dict[str, torch.Tensor],
    sample_ids: list[str],
    input_len: int,
    prediction_target: str,
    batch_size: int,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    file_name: str,
    log_interval: int,
    global_step: int,
    quantization_bits: int,
    compression_level: int,
    near_zero_thresholds: list[float],
    enabled_metrics: set[str],
    log_path: str | Path | None = None,
) -> dict[str, float]:
    model.eval()
    model_dtype = next(model.parameters()).dtype
    use_stateful_gru = hasattr(model, "encode") and hasattr(model, "predict_from_hidden")

    need_delta = "delta_mse" in enabled_metrics
    need_cosine = "cosine_similarity" in enabled_metrics
    need_energy = "residual_energy_ratio" in enabled_metrics
    need_l1 = "residual_l1_ratio" in enabled_metrics
    need_zero = "near_zero_fraction" in enabled_metrics
    need_entropy = "quantized_entropy" in enabled_metrics
    need_bpe = "bits_per_element" in enabled_metrics
    need_recon = "reconstruction_mse" in enabled_metrics
    need_quant = need_entropy or need_bpe or need_recon

    running_loss = 0.0
    total_steps = 0
    total_samples = 0
    total_numel = 0
    raw_energy_sum = 0.0
    raw_l1_sum = 0.0

    object_energy_sum = {"raw": 0.0, "zero": 0.0, "predictor": 0.0}
    object_l1_sum = {"raw": 0.0, "zero": 0.0, "predictor": 0.0}
    object_recon_sse = {"raw": 0.0, "zero": 0.0, "predictor": 0.0}
    object_compressed_bytes = {"raw": 0, "zero": 0, "predictor": 0}
    object_near_zero_counts = {
        name: {tau: 0 for tau in near_zero_thresholds} for name in ("raw", "zero", "predictor")
    }
    hist_size = 1 << quantization_bits
    object_quant_hist = {
        name: np.zeros(hist_size, dtype=np.int64) for name in ("raw", "zero", "predictor")
    }

    predictor_delta_mse_sum = 0.0
    zero_delta_mse_sum = 0.0
    predictor_cosine_sum = 0.0
    zero_cosine_sum = 0.0
    for sample_id in sample_ids:
        tensor = data.get(sample_id)
        if tensor is None or tensor.ndim != 2:
            continue
        seq_len = int(tensor.shape[0])
        if seq_len <= input_len:
            continue

        context_predictor = tensor[:input_len].float().to(device)
        context_zero = tensor[:input_len].float().to(device)
        hidden = None
        if use_stateful_gru:
            with torch.no_grad():
                _, hidden = model.encode(context_predictor.unsqueeze(0).to(dtype=model_dtype))

        for pos in range(input_len, seq_len):
            x = context_predictor[-input_len:].unsqueeze(0).to(dtype=model_dtype)
            true_next = tensor[pos].to(device=device, dtype=model_dtype).float().unsqueeze(0)
            if prediction_target == "delta":
                target = true_next - context_predictor[-1:].float()
            elif prediction_target == "next_activation":
                target = true_next
            else:
                raise ValueError(f"Unsupported prediction_target: {prediction_target}")
            raise_on_non_finite(
                tensor=x,
                tensor_name="val_input",
                stage="val_before_forward",
                epoch=epoch,
                file_name=file_name,
                step=total_steps + 1,
                extra_tensors=[("val_target", target), ("val_true_next", true_next)],
            )

            with torch.no_grad():
                if use_stateful_gru:
                    pred = model.predict_from_hidden(hidden)
                else:
                    pred = model(x)
                raise_on_non_finite(
                    tensor=pred,
                    tensor_name="val_pred",
                    stage="val_after_forward",
                    epoch=epoch,
                    file_name=file_name,
                    step=total_steps + 1,
                    extra_tensors=[("val_input", x), ("val_target", target), ("val_true_next", true_next)],
                )
                loss = criterion(pred, target.to(dtype=pred.dtype))
            raise_on_non_finite(
                tensor=loss.reshape(1),
                tensor_name="val_loss",
                stage="val_after_loss",
                epoch=epoch,
                file_name=file_name,
                step=total_steps + 1,
                extra_tensors=[("val_pred", pred), ("val_input", x), ("val_target", target), ("val_true_next", true_next)],
            )

            total_steps += 1
            loss_value = float(loss.item())
            running_loss += loss_value
            total_samples += 1

            if prediction_target == "delta":
                predictor_pred_next = context_predictor[-1:].float() + pred.float()
            else:
                predictor_pred_next = pred.float()
            zero_pred_next = context_zero[-1:].float()
            zero_residual = true_next - zero_pred_next
            predictor_residual = true_next - predictor_pred_next
            total_numel += int(true_next.numel())

            if need_delta:
                zero_delta_mse_sum += float((zero_residual.pow(2).sum(dim=-1).mean()).item())
                predictor_delta_mse_sum += float((predictor_residual.pow(2).sum(dim=-1).mean()).item())

            if need_cosine:
                zero_cosine_sum += float(cosine_similarity_mean(zero_pred_next, true_next).item())
                predictor_cosine_sum += float(cosine_similarity_mean(predictor_pred_next, true_next).item())

            object_tensors = {
                "raw": true_next,
                "zero": zero_residual,
                "predictor": predictor_residual,
            }

            if need_energy:
                raw_energy_sum += float(true_next.pow(2).sum().item())
                object_energy_sum["raw"] += float(true_next.pow(2).sum().item())
                object_energy_sum["zero"] += float(zero_residual.pow(2).sum().item())
                object_energy_sum["predictor"] += float(predictor_residual.pow(2).sum().item())

            if need_l1:
                raw_l1_sum += float(true_next.abs().sum().item())
                object_l1_sum["raw"] += float(true_next.abs().sum().item())
                object_l1_sum["zero"] += float(zero_residual.abs().sum().item())
                object_l1_sum["predictor"] += float(predictor_residual.abs().sum().item())

            if need_zero:
                for name, obj_tensor in object_tensors.items():
                    abs_tensor = obj_tensor.abs()
                    for tau in near_zero_thresholds:
                        object_near_zero_counts[name][tau] += int((abs_tensor < tau).sum().item())

            if need_quant:
                for name, obj_tensor in object_tensors.items():
                    quantized, scale = quantize_tensor(obj_tensor, quantization_bits)
                    if need_entropy:
                        object_quant_hist[name] += quantized_histogram(quantized, quantization_bits)
                    packed = pack_quantized(quantized, quantization_bits)
                    compressed = zlib.compress(packed, level=compression_level)
                    if need_bpe:
                        object_compressed_bytes[name] += len(compressed)
                    if need_recon:
                        dequantized = dequantize_tensor(quantized, scale).to(true_next.device)
                        if name == "raw":
                            recon = dequantized
                        elif name == "zero":
                            recon = zero_pred_next + dequantized
                        else:
                            recon = predictor_pred_next + dequantized
                        object_recon_sse[name] += float(((recon - true_next) ** 2).sum().item())

            # Validation uses a growing teacher-forced prefix: append the true activation
            # after each step instead of feeding back the predictor output.
            if use_stateful_gru:
                with torch.no_grad():
                    _, hidden = model.encode(true_next.unsqueeze(1).to(dtype=model_dtype), hidden)
            context_predictor = torch.cat([context_predictor, true_next], dim=0)
            context_zero = torch.cat([context_zero, true_next], dim=0)

            if total_steps == 1 or total_steps % log_interval == 0:
                message = (
                    f"[Val][Epoch {epoch}] [File {file_name}] [Step {total_steps}] "
                    f"loss={loss_value:.6f} avg_loss={running_loss / total_steps:.6f} global_step={global_step}"
                )
                print(message)
                if log_path is not None:
                    append_jsonl(
                        log_path,
                        {
                            "event": "val_batch_log",
                            "epoch": epoch,
                            "file_name": file_name,
                            "step": total_steps,
                            "loss": loss_value,
                            "avg_loss": running_loss / total_steps,
                            "global_step": global_step,
                        },
                    )

    metrics: dict[str, float] = {
        "loss": running_loss / max(total_steps, 1),
        "sample_count": float(total_samples),
        "numel": float(total_numel),
    }
    if need_delta:
        metrics["predictor_delta_mse"] = predictor_delta_mse_sum / max(total_samples, 1)
        metrics["zero_delta_mse"] = zero_delta_mse_sum / max(total_samples, 1)
    if need_cosine:
        metrics["predictor_cosine_similarity"] = predictor_cosine_sum / max(total_samples, 1)
        metrics["zero_cosine_similarity"] = zero_cosine_sum / max(total_samples, 1)
    if need_energy:
        metrics["raw_residual_energy_ratio"] = 1.0
        metrics["zero_residual_energy_ratio"] = object_energy_sum["zero"] / max(raw_energy_sum, 1e-12)
        metrics["predictor_residual_energy_ratio"] = object_energy_sum["predictor"] / max(raw_energy_sum, 1e-12)
    if need_l1:
        metrics["raw_residual_l1_ratio"] = 1.0
        metrics["zero_residual_l1_ratio"] = object_l1_sum["zero"] / max(raw_l1_sum, 1e-12)
        metrics["predictor_residual_l1_ratio"] = object_l1_sum["predictor"] / max(raw_l1_sum, 1e-12)
    if need_zero:
        for tau in near_zero_thresholds:
            suffix = format_threshold_suffix(tau)
            metrics[f"raw_near_zero_fraction_{suffix}"] = object_near_zero_counts["raw"][tau] / max(total_numel, 1)
            metrics[f"zero_near_zero_fraction_{suffix}"] = object_near_zero_counts["zero"][tau] / max(total_numel, 1)
            metrics[f"predictor_near_zero_fraction_{suffix}"] = (
                object_near_zero_counts["predictor"][tau] / max(total_numel, 1)
            )
    if need_entropy:
        metrics["raw_quantized_entropy"] = entropy_from_histogram(object_quant_hist["raw"])
        metrics["zero_quantized_entropy"] = entropy_from_histogram(object_quant_hist["zero"])
        metrics["predictor_quantized_entropy"] = entropy_from_histogram(object_quant_hist["predictor"])
    if need_bpe:
        metrics["raw_bits_per_element"] = (8.0 * object_compressed_bytes["raw"]) / max(total_numel, 1)
        metrics["zero_bits_per_element"] = (8.0 * object_compressed_bytes["zero"]) / max(total_numel, 1)
        metrics["predictor_bits_per_element"] = (8.0 * object_compressed_bytes["predictor"]) / max(total_numel, 1)
    if need_recon:
        metrics["raw_reconstruction_mse"] = object_recon_sse["raw"] / max(total_numel, 1)
        metrics["zero_reconstruction_mse"] = object_recon_sse["zero"] / max(total_numel, 1)
        metrics["predictor_reconstruction_mse"] = object_recon_sse["predictor"] / max(total_numel, 1)
    return metrics


def cosine_similarity_mean(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    dot = (x * y).sum(dim=-1)
    x_norm = torch.linalg.vector_norm(x, dim=-1)
    y_norm = torch.linalg.vector_norm(y, dim=-1)
    return (dot / (x_norm * y_norm + eps)).mean()


def quantize_tensor(tensor: torch.Tensor, bits: int) -> tuple[torch.Tensor, float]:
    if bits < 2 or bits > 8:
        raise ValueError("quantization_bits must be between 2 and 8.")
    qmax = (1 << (bits - 1)) - 1
    max_abs = float(tensor.abs().max().item())
    scale = max_abs / qmax if max_abs > 0 else 1.0
    quantized = torch.round(tensor / scale).clamp(-qmax, qmax).to(torch.int16).cpu()
    return quantized, scale


def dequantize_tensor(quantized: torch.Tensor, scale: float) -> torch.Tensor:
    return quantized.to(torch.float32) * scale


def pack_quantized(quantized: torch.Tensor, bits: int) -> bytes:
    flat = quantized.reshape(-1).to(torch.int32).cpu().numpy()
    qmax = (1 << (bits - 1)) - 1
    unsigned = [int(v + qmax) for v in flat]
    if bits == 8:
        return bytes(unsigned)

    buffer = 0
    buffer_bits = 0
    packed = bytearray()
    mask = (1 << bits) - 1
    for value in unsigned:
        buffer |= (value & mask) << buffer_bits
        buffer_bits += bits
        while buffer_bits >= 8:
            packed.append(buffer & 0xFF)
            buffer >>= 8
            buffer_bits -= 8
    if buffer_bits > 0:
        packed.append(buffer & 0xFF)
    return bytes(packed)


def quantized_histogram(quantized: torch.Tensor, bits: int) -> np.ndarray:
    qmax = (1 << (bits - 1)) - 1
    unsigned = quantized.to(torch.int32) + qmax
    hist = torch.bincount(unsigned.reshape(-1), minlength=(1 << bits))
    return hist.cpu().numpy().astype(np.int64, copy=False)


def entropy_from_histogram(histogram: np.ndarray) -> float:
    total = int(histogram.sum())
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in histogram.tolist():
        if count == 0:
            continue
        p = count / total
        entropy -= p * math.log2(p)
    return entropy


def format_threshold_suffix(value: float) -> str:
    text = f"{value:.0e}".replace("-", "m").replace("+", "")
    return text.replace(".", "_")


def append_jsonl(log_path: str | Path, payload: dict[str, Any]) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(payload, ensure_ascii=True) + "\n")


def save_checkpoint(
    save_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    config: TrainingConfig,
    act_dim: int,
    next_file_index: int = 0,
    best_val_loss: float | None = None,
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "act_dim": act_dim,
        "next_file_index": next_file_index,
        "best_val_loss": best_val_loss,
        "config": config.to_dict(),
    }
    torch.save(checkpoint, save_path)
