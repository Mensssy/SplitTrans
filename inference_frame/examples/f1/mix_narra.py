import argparse
import ast
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from split_infer import InferenceEngine, SplitPoint, configure_logging
from split_infer import (
    make_prefill_delta_decode_mixed_int4_first_dequantize_recv_fn,
    make_prefill_delta_decode_mixed_int4_first_quantize_send_fn,
    make_prefill_delta_decode_mixed_int4_second_dequantize_recv_fn,
    make_prefill_delta_decode_mixed_int4_second_quantize_send_fn,
)
from split_infer.datasets import NarrativeQAPromptDataset


DEFAULT_MODEL_PATH = "/home/share/models/Qwen3-32B/"
DEFAULT_DATA_PATH = "/home/share/dataset/narrative_qa/"
DEFAULT_OUTPUT_FILE = "qwen_mix1_pertoken_narra.jsonl"
DEFAULT_LAYER_PAIR = (5, 57)
DEFAULT_INT8_GROUP_SIZE = 128
DEFAULT_PREFILL_INT4_GROUP_SIZE = 128
DEFAULT_DECODE_INT4_GROUP_SIZE = -1
DEFAULT_DECODE_KEEP_PERCENT = 1.0
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_MAX_NEW_TOKENS = 16
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"


def parse_layer_pair(value: str) -> tuple[int, int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, tuple) or len(parsed) != 2:
        raise argparse.ArgumentTypeError("layer pair must be a tuple, for example: '(5, 33)'")
    first_layer, second_layer = parsed
    if not isinstance(first_layer, int) or not isinstance(second_layer, int):
        raise argparse.ArgumentTypeError("layer pair must contain integers")
    if first_layer >= second_layer:
        raise argparse.ArgumentTypeError("first layer index must be smaller than second layer index")
    return first_layer, second_layer


def parse_keep_percent(value: str) -> float:
    keep_percent = float(value)
    if keep_percent < 0.0 or keep_percent > 100.0:
        raise argparse.ArgumentTypeError("keep percent must be between 0 and 100")
    return keep_percent


def build_split_points(
    layer_pair: tuple[int, int],
    *,
    int8_group_size: int,
    prefill_int4_group_size: int,
    decode_int4_group_size: int,
    decode_keep_percent: float,
) -> list[SplitPoint]:
    first_layer, second_layer = layer_pair
    return [
        SplitPoint(
            layer_idx=first_layer,
            send_fn=make_prefill_delta_decode_mixed_int4_first_quantize_send_fn(
                prefill_group_size=int8_group_size,
                decode_group_size=decode_int4_group_size,
                keep_percent=decode_keep_percent,
            ),
            recv_fn=make_prefill_delta_decode_mixed_int4_first_dequantize_recv_fn(
                prefill_group_size=int8_group_size,
                decode_group_size=decode_int4_group_size,
                keep_percent=decode_keep_percent,
            ),
        ),
        SplitPoint(
            layer_idx=second_layer,
            send_fn=make_prefill_delta_decode_mixed_int4_second_quantize_send_fn(
                prefill_group_size=prefill_int4_group_size,
                decode_group_size=decode_int4_group_size,
                keep_percent=decode_keep_percent,
            ),
            recv_fn=make_prefill_delta_decode_mixed_int4_second_dequantize_recv_fn(
                prefill_group_size=prefill_int4_group_size,
                decode_group_size=decode_int4_group_size,
                keep_percent=decode_keep_percent,
            ),
        ),
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate NarrativeQA predictions with prefill affine-delta quantization and "
            "decode grouped mixed-precision int4 quantization. Prefill uses first-layer "
            "grouped int8 and second-layer affine delta grouped int4. Decode directly "
            "quantizes both split point activations with grouped mixed int4."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH, help="NarrativeQA parquet file or directory.")
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE, help="Output JSONL path.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--layer-pair", type=parse_layer_pair, default=DEFAULT_LAYER_PAIR)
    parser.add_argument("--int8-group-size", type=int, default=DEFAULT_INT8_GROUP_SIZE)
    parser.add_argument("--prefill-int4-group-size", type=int, default=DEFAULT_PREFILL_INT4_GROUP_SIZE)
    parser.add_argument(
        "--decode-int4-group-size",
        "--decode-mixed-group-size",
        dest="decode_int4_group_size",
        type=int,
        default=DEFAULT_DECODE_INT4_GROUP_SIZE,
    )
    parser.add_argument("--decode-keep-percent", type=parse_keep_percent, default=DEFAULT_DECODE_KEEP_PERCENT)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--max-context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(logging.INFO)

    engine = InferenceEngine(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        run_load_test=False,
        split_points=build_split_points(
            args.layer_pair,
            int8_group_size=args.int8_group_size,
            prefill_int4_group_size=args.prefill_int4_group_size,
            decode_int4_group_size=args.decode_int4_group_size,
            decode_keep_percent=args.decode_keep_percent,
        ),
    )
    dataset = NarrativeQAPromptDataset(
        split=args.split,
        data_file=args.data_path,
        max_context_length=args.max_context_length,
    )
    count = engine.write_narrativeqa_predictions(
        dataset,
        args.output_file,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        max_input_tokens=args.max_input_tokens,
        max_total_tokens=args.max_total_tokens,
        use_cache=True,
    )
    print(f"wrote {count} predictions to {args.output_file}")


if __name__ == "__main__":
    main()
