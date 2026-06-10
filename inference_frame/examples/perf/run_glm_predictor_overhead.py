import argparse
import json
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from split_infer import (
    InferenceEngine,
    StatefulGRUActivationPredictor,
    StatefulTransformerActivationPredictor,
    configure_logging,
    make_grouped_int4_dequantize_recv_fn,
    make_grouped_int4_quantize_send_fn,
    make_grouped_int8_dequantize_recv_fn,
    make_grouped_int8_quantize_send_fn,
    make_mixed_precision_int4_dequantize_recv_fn,
    make_mixed_precision_int4_quantize_send_fn,
    per_token_int4_dequantize_recv_fn,
    per_token_int4_quantize_send_fn,
    per_token_int8_dequantize_recv_fn,
    per_token_int8_quantize_send_fn,
)


DEFAULT_MODEL_PATH = "/home/share/models/GLM-4-9B-0414/"
DEFAULT_FIRST_SPLIT_LAYER = 5
DEFAULT_SECOND_SPLIT_LAYER = 33
DEFAULT_GRU_PREDICTOR = "/home/zmx/dev/split_trans/predictor_trainer/checkpoints/glm/gru/layer5/best.pt"
DEFAULT_TRANSFORMER_PREDICTOR = "/home/zmx/dev/split_trans/predictor_trainer/checkpoints/glm/transformer/layer33/best.pt"
DEFAULT_DEVICE = "cuda"
DEFAULT_DTYPE = "float16"
DEFAULT_PREDICTOR_DEVICE = "cuda"
DEFAULT_PREDICTOR_DTYPE = "bfloat16"
DEFAULT_INPUT_LENGTH = 1024
DEFAULT_DECODE_BATCH_SIZES = "1,2,4,8,16,32"
DEFAULT_QUANT_GROUP_SIZES = "-1,512,256,128,32"
DEFAULT_MIXED_KEEP_PERCENTS = "0,1,15"
DEFAULT_PREDICTOR_WARMUP_TOKENS = 24
DEFAULT_WARMUP_ITERS = 5
DEFAULT_BENCH_ITERS = 50
DEFAULT_REPEAT_ITERS = 3


def dtype_nbytes(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    aliases = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in aliases:
        raise ValueError(f"unsupported dtype: {dtype}")
    return aliases[dtype]


def bytes_to_mib(num_bytes: int) -> float:
    return num_bytes / (1024.0**2)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    return torch.load(Path(path).expanduser(), map_location="cpu")


def transformer_memory_report(checkpoint_path: str | Path, *, batch_size: int, dtype: str) -> dict[str, Any]:
    checkpoint = load_checkpoint(checkpoint_path)
    config = checkpoint["config"]
    if config.get("model_type") != "cacheable_transformer":
        raise ValueError(f"expected cacheable_transformer checkpoint, got {config.get('model_type')!r}")

    predictor_dtype = resolve_dtype(dtype)
    bytes_per_elem = dtype_nbytes(predictor_dtype)
    input_len = int(config["input_len"])
    model_dim = int(config["transformer_model_dim"])
    num_layers = int(config["transformer_num_layers"])
    num_heads = int(config["transformer_num_heads"])
    head_dim = model_dim // num_heads
    if model_dim % num_heads != 0:
        raise ValueError(f"model_dim must be divisible by num_heads: {model_dim} % {num_heads}")

    param_numel = sum(tensor.numel() for tensor in checkpoint["model_state_dict"].values())
    param_bytes = param_numel * bytes_per_elem
    kv_cache_numel = num_layers * 2 * batch_size * num_heads * input_len * head_dim
    last_hidden_numel = batch_size * model_dim
    cache_bytes = (kv_cache_numel + last_hidden_numel) * bytes_per_elem
    return {
        "checkpoint": str(checkpoint_path),
        "model_type": config["model_type"],
        "batch_size": batch_size,
        "dtype": str(predictor_dtype).replace("torch.", ""),
        "bytes_per_element": bytes_per_elem,
        "input_len": input_len,
        "model_dim": model_dim,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "num_layers": num_layers,
        "parameter_numel": param_numel,
        "parameter_memory_mib": bytes_to_mib(param_bytes),
        "max_cache_numel": kv_cache_numel + last_hidden_numel,
        "max_cache_memory_mib": bytes_to_mib(cache_bytes),
        "parameter_plus_max_cache_mib": bytes_to_mib(param_bytes + cache_bytes),
    }


def make_input_ids(tokenizer: Any, *, input_length: int, device: torch.device) -> torch.Tensor:
    prompt = "The quick brown fox jumps over the lazy dog. " * max(8, input_length // 8)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    input_ids = encoded["input_ids"]
    if input_ids.shape[-1] < input_length:
        repeats = (input_length + input_ids.shape[-1] - 1) // input_ids.shape[-1]
        input_ids = input_ids.repeat(1, repeats)
    return input_ids[:, :input_length].to(device)


def parse_int_list(value: str) -> list[int]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected a comma-separated integer list")
    return [int(item) for item in items]


def parse_float_list(value: str) -> list[float]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise argparse.ArgumentTypeError("expected a comma-separated float list")
    return [float(item) for item in items]


def get_hidden_size(engine: InferenceEngine) -> int:
    config = engine.model.config
    for name in ("hidden_size", "n_embd", "d_model"):
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    raise ValueError("could not infer model hidden size from config")


@contextmanager
def segment_timer(layers: list, *, first_split_layer: int, second_split_layer: int):
    events = {
        "start": torch.cuda.Event(enable_timing=True),
        "first": torch.cuda.Event(enable_timing=True),
        "second": torch.cuda.Event(enable_timing=True),
        "end": torch.cuda.Event(enable_timing=True),
    }
    handles = [
        layers[first_split_layer].register_forward_hook(lambda *_args: events["first"].record()),
        layers[second_split_layer].register_forward_hook(lambda *_args: events["second"].record()),
    ]
    try:
        yield events
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def timed_forward(
    engine: InferenceEngine,
    *,
    first_split_layer: int,
    second_split_layer: int,
    model_inputs: dict[str, Any],
) -> tuple[Any, dict[str, float]]:
    with segment_timer(
        engine.wrapper.layers,
        first_split_layer=first_split_layer,
        second_split_layer=second_split_layer,
    ) as events:
        events["start"].record()
        outputs = engine.model(**model_inputs)
        events["end"].record()
    torch.cuda.synchronize()
    return outputs, {
        "first_segment_ms": events["start"].elapsed_time(events["first"]),
        "middle_segment_ms": events["first"].elapsed_time(events["second"]),
        "tail_segment_ms": events["second"].elapsed_time(events["end"]),
        "full_forward_ms": events["start"].elapsed_time(events["end"]),
    }


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def summarize_timings(samples: list[dict[str, float]]) -> dict[str, float]:
    keys = samples[0].keys()
    return {key: mean([sample[key] for sample in samples]) for key in keys}


def average_repeated(records: list[Any]) -> Any:
    if not records:
        raise ValueError("cannot average an empty list")
    first = records[0]
    if isinstance(first, dict):
        return {key: average_repeated([record[key] for record in records]) for key in first}
    if all(record == first for record in records):
        return first
    if isinstance(first, (int, float)):
        return mean([float(record) for record in records])
    return first


@torch.no_grad()
def benchmark_model_segments(
    engine: InferenceEngine,
    input_ids: torch.Tensor,
    *,
    first_split_layer: int,
    second_split_layer: int,
    decode_batch_sizes: list[int],
    warmup_iters: int,
    bench_iters: int,
) -> dict[str, Any]:
    attention_mask = torch.ones_like(input_ids)

    for _ in range(warmup_iters):
        _ = engine.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
    torch.cuda.synchronize()

    prefill_samples = []
    for _ in range(bench_iters):
        _, timing = timed_forward(
            engine,
            first_split_layer=first_split_layer,
            second_split_layer=second_split_layer,
            model_inputs={"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": True},
        )
        prefill_samples.append(timing)

    decode_timing = {}
    for batch_size in decode_batch_sizes:
        batch_input_ids = input_ids.repeat(batch_size, 1)
        batch_attention_mask = torch.ones_like(batch_input_ids)
        prefill_outputs = engine.model(
            input_ids=batch_input_ids,
            attention_mask=batch_attention_mask,
            use_cache=True,
        )
        past_key_values = getattr(prefill_outputs, "past_key_values", None)
        if past_key_values is None:
            raise RuntimeError("model did not return past_key_values")
        next_token = prefill_outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        decode_attention_mask = torch.cat([batch_attention_mask, torch.ones_like(next_token)], dim=-1)

        for _ in range(warmup_iters):
            outputs = engine.model(
                input_ids=next_token,
                attention_mask=decode_attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = getattr(outputs, "past_key_values", None)
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            decode_attention_mask = torch.cat([decode_attention_mask, torch.ones_like(next_token)], dim=-1)
        torch.cuda.synchronize()

        decode_samples = []
        for _ in range(bench_iters):
            outputs, timing = timed_forward(
                engine,
                first_split_layer=first_split_layer,
                second_split_layer=second_split_layer,
                model_inputs={
                    "input_ids": next_token,
                    "attention_mask": decode_attention_mask,
                    "past_key_values": past_key_values,
                    "use_cache": True,
                },
            )
            decode_samples.append(timing)
            past_key_values = getattr(outputs, "past_key_values", None)
            next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            decode_attention_mask = torch.cat([decode_attention_mask, torch.ones_like(next_token)], dim=-1)
        decode_timing[str(batch_size)] = summarize_timings(decode_samples)

    return {
        "prefill_timing_ms": summarize_timings(prefill_samples),
        "decode_batch_timing_ms": decode_timing,
    }


def build_int4_qdq_fns(group_size: int, keep_percent: float):
    if keep_percent == 0.0:
        if group_size == -1:
            return per_token_int4_quantize_send_fn, per_token_int4_dequantize_recv_fn
        return make_grouped_int4_quantize_send_fn(group_size), make_grouped_int4_dequantize_recv_fn(group_size)
    return (
        make_mixed_precision_int4_quantize_send_fn(keep_percent, group_size=group_size),
        make_mixed_precision_int4_dequantize_recv_fn(keep_percent, group_size=group_size),
    )


def build_int8_qdq_fns(group_size: int):
    if group_size == -1:
        return per_token_int8_quantize_send_fn, per_token_int8_dequantize_recv_fn
    return make_grouped_int8_quantize_send_fn(group_size), make_grouped_int8_dequantize_recv_fn(group_size)


@torch.no_grad()
def benchmark_qdq(
    *,
    hidden_size: int,
    group_sizes: list[int],
    keep_percents: list[float],
    token_vectors: int,
    warmup_iters: int,
    bench_iters: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    if token_vectors <= 0:
        raise ValueError("token_vectors must be positive")

    activation = torch.randn(1, token_vectors, hidden_size, device=device, dtype=dtype)
    results = {}
    for group_size in group_sizes:
        if group_size != -1 and hidden_size % group_size != 0:
            raise ValueError(f"hidden size {hidden_size} must be divisible by group_size={group_size}")
        quantize_fn, dequantize_fn = build_int8_qdq_fns(group_size)

        for _ in range(warmup_iters):
            quantized, quant_kwargs = quantize_fn(activation)
            _ = dequantize_fn(quantized, **quant_kwargs)
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(bench_iters):
            quantized, quant_kwargs = quantize_fn(activation)
        end.record()
        torch.cuda.synchronize()
        quantize_ms = start.elapsed_time(end) / bench_iters

        quantized, quant_kwargs = quantize_fn(activation)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(bench_iters):
            _ = dequantize_fn(quantized, **quant_kwargs)
        end.record()
        torch.cuda.synchronize()
        dequantize_ms = start.elapsed_time(end) / bench_iters

        int8_key = f"int8_g{group_size}_keep0"
        results[int8_key] = {
            "transfer_dtype": "int8",
            "group_size": group_size,
            "mixed_keep_percent": 0.0,
            "token_vectors": token_vectors,
            "quantize_ms": quantize_ms,
            "dequantize_ms": dequantize_ms,
            "qdq_ms": quantize_ms + dequantize_ms,
            "quantize_ms_per_token_vector": quantize_ms / token_vectors,
            "dequantize_ms_per_token_vector": dequantize_ms / token_vectors,
            "qdq_ms_per_token_vector": (quantize_ms + dequantize_ms) / token_vectors,
        }

        for keep_percent in keep_percents:
            quantize_fn, dequantize_fn = build_int4_qdq_fns(group_size, keep_percent)

            for _ in range(warmup_iters):
                quantized, quant_kwargs = quantize_fn(activation)
                _ = dequantize_fn(quantized, **quant_kwargs)
            torch.cuda.synchronize()

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(bench_iters):
                quantized, quant_kwargs = quantize_fn(activation)
            end.record()
            torch.cuda.synchronize()
            quantize_ms = start.elapsed_time(end) / bench_iters

            quantized, quant_kwargs = quantize_fn(activation)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(bench_iters):
                _ = dequantize_fn(quantized, **quant_kwargs)
            end.record()
            torch.cuda.synchronize()
            dequantize_ms = start.elapsed_time(end) / bench_iters

            key = f"int4_g{group_size}_keep{keep_percent:g}"
            results[key] = {
                "transfer_dtype": "int4",
                "group_size": group_size,
                "mixed_keep_percent": keep_percent,
                "token_vectors": token_vectors,
                "quantize_ms": quantize_ms,
                "dequantize_ms": dequantize_ms,
                "qdq_ms": quantize_ms + dequantize_ms,
                "quantize_ms_per_token_vector": quantize_ms / token_vectors,
                "dequantize_ms_per_token_vector": dequantize_ms / token_vectors,
                "qdq_ms_per_token_vector": (quantize_ms + dequantize_ms) / token_vectors,
            }
    return results


@torch.no_grad()
def benchmark_predictor_predict(
    predictor: Any,
    *,
    act_dim: int,
    warmup_tokens: int,
    warmup_iters: int,
    bench_iters: int,
    device: torch.device,
    dtype: torch.dtype,
) -> float:
    history = torch.randn(1, warmup_tokens, act_dim, device=device, dtype=dtype)
    reference = torch.randn(1, 1, act_dim, device=device, dtype=dtype)
    predictor.reset()
    predictor.warmup(history)

    for _ in range(warmup_iters):
        _ = predictor.predict_like(reference)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(bench_iters):
        _ = predictor.predict_like(reference)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / bench_iters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark GLM segment and predictor overhead with CUDA events.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--first-split-layer", type=int, default=DEFAULT_FIRST_SPLIT_LAYER)
    parser.add_argument("--second-split-layer", type=int, default=DEFAULT_SECOND_SPLIT_LAYER)
    parser.add_argument("--gru-predictor", default=DEFAULT_GRU_PREDICTOR)
    parser.add_argument("--transformer-predictor", default=DEFAULT_TRANSFORMER_PREDICTOR)
    parser.add_argument("--include-predictor-benchmark", action="store_true")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--predictor-device", default=DEFAULT_PREDICTOR_DEVICE)
    parser.add_argument("--predictor-dtype", default=DEFAULT_PREDICTOR_DTYPE)
    parser.add_argument("--input-length", type=int, default=DEFAULT_INPUT_LENGTH)
    parser.add_argument("--decode-batch-sizes", type=parse_int_list, default=parse_int_list(DEFAULT_DECODE_BATCH_SIZES))
    parser.add_argument("--quant-group-sizes", type=parse_int_list, default=parse_int_list(DEFAULT_QUANT_GROUP_SIZES))
    parser.add_argument("--mixed-keep-percents", type=parse_float_list, default=parse_float_list(DEFAULT_MIXED_KEEP_PERCENTS))
    parser.add_argument("--quant-token-vectors", type=int, default=None)
    parser.add_argument("--predictor-warmup-tokens", type=int, default=DEFAULT_PREDICTOR_WARMUP_TOKENS)
    parser.add_argument("--warmup-iters", type=int, default=DEFAULT_WARMUP_ITERS)
    parser.add_argument("--bench-iters", type=int, default=DEFAULT_BENCH_ITERS)
    parser.add_argument("--repeat-iters", type=int, default=DEFAULT_REPEAT_ITERS)
    parser.add_argument("--output-file", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.first_split_layer >= args.second_split_layer:
        raise ValueError("--first-split-layer must be smaller than --second-split-layer")
    if args.input_length <= 1:
        raise ValueError("--input-length must be greater than 1")
    if args.predictor_warmup_tokens <= 0:
        raise ValueError("--predictor-warmup-tokens must be positive")
    if any(batch_size <= 0 for batch_size in args.decode_batch_sizes):
        raise ValueError("--decode-batch-sizes must contain positive integers")
    if any(group_size != -1 and group_size <= 0 for group_size in args.quant_group_sizes):
        raise ValueError("--quant-group-sizes must contain -1 or positive integers")
    if any(keep_percent < 0.0 or keep_percent > 100.0 for keep_percent in args.mixed_keep_percents):
        raise ValueError("--mixed-keep-percents must be between 0 and 100")
    if args.warmup_iters < 0 or args.bench_iters <= 0 or args.repeat_iters <= 0:
        raise ValueError("--warmup-iters must be non-negative; --bench-iters and --repeat-iters must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CUDA event timing")

    configure_logging(logging.INFO)
    engine = InferenceEngine(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        run_load_test=False,
    )
    input_ids = make_input_ids(engine.tokenizer, input_length=args.input_length, device=engine.device)
    hidden_size = get_hidden_size(engine)
    model_dtype = resolve_dtype(args.dtype)

    predictor_timings = {}
    transformer_memory = None
    if args.include_predictor_benchmark:
        predictor_device = torch.device(args.predictor_device)
        predictor_dtype = resolve_dtype(args.predictor_dtype)
        gru_predictor = StatefulGRUActivationPredictor.from_checkpoint(
            args.gru_predictor,
            device=predictor_device,
            dtype=predictor_dtype,
        )
        transformer_predictor = StatefulTransformerActivationPredictor.from_checkpoint(
            args.transformer_predictor,
            device=predictor_device,
            dtype=predictor_dtype,
        )

        predictor_timings = {
            "gru_predict_ms": mean(
                [
                    benchmark_predictor_predict(
                        gru_predictor,
                        act_dim=gru_predictor.act_dim,
                        warmup_tokens=args.predictor_warmup_tokens,
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        device=predictor_device,
                        dtype=predictor_dtype,
                    )
                    for _ in range(args.repeat_iters)
                ]
            ),
            "transformer_predict_ms": mean(
                [
                    benchmark_predictor_predict(
                        transformer_predictor,
                        act_dim=transformer_predictor.act_dim,
                        warmup_tokens=args.predictor_warmup_tokens,
                        warmup_iters=args.warmup_iters,
                        bench_iters=args.bench_iters,
                        device=predictor_device,
                        dtype=predictor_dtype,
                    )
                    for _ in range(args.repeat_iters)
                ]
            ),
        }
        transformer_memory = transformer_memory_report(
            args.transformer_predictor,
            batch_size=1,
            dtype=args.predictor_dtype,
        )
    model_timings = average_repeated(
        [
            benchmark_model_segments(
                engine,
                input_ids,
                first_split_layer=args.first_split_layer,
                second_split_layer=args.second_split_layer,
                decode_batch_sizes=args.decode_batch_sizes,
                warmup_iters=args.warmup_iters,
                bench_iters=args.bench_iters,
            )
            for _ in range(args.repeat_iters)
        ]
    )
    quant_timings = average_repeated(
        [
            benchmark_qdq(
                hidden_size=hidden_size,
                group_sizes=args.quant_group_sizes,
                keep_percents=args.mixed_keep_percents,
                token_vectors=args.quant_token_vectors or args.input_length,
                warmup_iters=args.warmup_iters,
                bench_iters=args.bench_iters,
                device=engine.device,
                dtype=model_dtype,
            )
            for _ in range(args.repeat_iters)
        ]
    )
    results = {
        "config": {
            "model": args.model,
            "first_split_layer": args.first_split_layer,
            "second_split_layer": args.second_split_layer,
            "input_length": args.input_length,
            "decode_batch_sizes": args.decode_batch_sizes,
            "quant_group_sizes": args.quant_group_sizes,
            "mixed_keep_percents": args.mixed_keep_percents,
            "quant_token_vectors": args.quant_token_vectors or args.input_length,
            "warmup_iters": args.warmup_iters,
            "bench_iters": args.bench_iters,
            "repeat_iters": args.repeat_iters,
            "device": args.device,
            "dtype": args.dtype,
            "predictor_device": args.predictor_device,
            "predictor_dtype": args.predictor_dtype,
            "predictor_warmup_tokens": args.predictor_warmup_tokens,
            "include_predictor_benchmark": args.include_predictor_benchmark,
            "gru_predictor": args.gru_predictor,
            "transformer_predictor": args.transformer_predictor,
        },
        "model_info": {
            "model": args.model,
            "hidden_size": hidden_size,
            "dtype": args.dtype,
            "input_length": args.input_length,
            "split_layers": [args.first_split_layer, args.second_split_layer],
        },
        "prefill_timing_ms": model_timings["prefill_timing_ms"],
        "decode_batch_timing_ms": model_timings["decode_batch_timing_ms"],
        "quant_timing_ms": quant_timings,
        "predictor_overhead_ms": predictor_timings,
        "model_segment_overhead_ms": {
            "prefill_mean_ms": model_timings["prefill_timing_ms"],
            "decode_batch_mean_ms": model_timings["decode_batch_timing_ms"],
        },
        "transformer_predictor_theoretical_memory": transformer_memory,
    }

    text = json.dumps(results, indent=2)
    print(text)
    if args.output_file is not None:
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
        print(f"Saved benchmark results to {output_path}")


if __name__ == "__main__":
    main()
