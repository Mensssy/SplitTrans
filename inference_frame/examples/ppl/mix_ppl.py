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
    make_grouped_int8_dequantize_recv_fn,
    make_grouped_int8_quantize_send_fn,
    make_mixed_precision_int4_dequantize_recv_fn,
    make_mixed_precision_int4_quantize_send_fn,
)
from split_infer.datasets import WikiText2PromptDataset


DEFAULT_MODEL_PATH = "/home/share/models/Qwen3-32B/"
DEFAULT_DATA_FILE = "/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet"
DEFAULT_LAYER_PAIRS = [(5, 57)]
DEFAULT_KEEP_PERCENTS = [1.0, 2.0, 3.0, 4.0, 5.0]

DEFAULT_WINDOW_LENGTH = 1024
DEFAULT_PREFIX_LENGTH = 512
DEFAULT_TARGET_LENGTH = 512
DEFAULT_STRIDE = 512
DEFAULT_MAX_DATA_LENGTH = None
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"
DEFAULT_GROUP_SIZE = 128 # 第一个split point的INT8分组量化size
DEFAULT_MIXED_GROUP_SIZE = 512


def parse_layer_pairs(value: str) -> list[tuple[int, int]]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("layer pairs must be a list, for example: '[(1, 61), (2, 60)]'")

    layer_pairs = []
    for item in parsed:
        if not isinstance(item, tuple) or len(item) != 2:
            raise argparse.ArgumentTypeError("each layer pair must be a tuple of two integers")
        left, right = item
        if not isinstance(left, int) or not isinstance(right, int):
            raise argparse.ArgumentTypeError("each layer pair must contain integers")
        layer_pairs.append((left, right))
    return layer_pairs


def parse_keep_percents(value: str) -> list[float]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("keep percents must be a list, for example: '[0, 0.1, 1, 5]'")

    keep_percents = []
    for item in parsed:
        if not isinstance(item, (int, float)):
            raise argparse.ArgumentTypeError("keep percents must be numbers")
        keep_percent = float(item)
        if keep_percent < 0.0 or keep_percent > 100.0:
            raise argparse.ArgumentTypeError("keep percents must be between 0 and 100")
        keep_percents.append(keep_percent)
    return keep_percents


def build_split_points(
    layer_pair: tuple[int, int],
    *,
    group_size: int,
    mixed_group_size: int,
    keep_percent: float,
) -> list[SplitPoint]:
    first_layer, second_layer = layer_pair
    return [
        SplitPoint(
            layer_idx=first_layer,
            send_fn=make_grouped_int8_quantize_send_fn(group_size),
            recv_fn=make_grouped_int8_dequantize_recv_fn(group_size),
        ),
        SplitPoint(
            layer_idx=second_layer,
            send_fn=make_mixed_precision_int4_quantize_send_fn(keep_percent, group_size=mixed_group_size),
            recv_fn=make_mixed_precision_int4_dequantize_recv_fn(keep_percent, group_size=mixed_group_size),
        ),
    ]


def evaluate_one_setting(
    *,
    model_path: str,
    data_file: str,
    device: str,
    dtype: str,
    layer_pair: tuple[int, int],
    group_size: int,
    mixed_group_size: int,
    keep_percent: float,
    window_length: int,
    prefix_length: int,
    target_length: int,
    stride: int,
    max_data_length: int | None,
    chat_template_kwargs: dict | None,
):
    engine = InferenceEngine(
        model_name_or_path=model_path,
        device=device,
        dtype=dtype,
        run_load_test=False,
        split_points=build_split_points(
            layer_pair,
            group_size=group_size,
            mixed_group_size=mixed_group_size,
            keep_percent=keep_percent,
        ),
    )
    dataset = WikiText2PromptDataset(split="test", data_file=data_file)

    result = engine.evaluate_chat_template_ppl(
        dataset,
        window_length=window_length,
        prefix_length=prefix_length,
        target_length=target_length,
        stride=stride,
        max_data_length=max_data_length,
        chat_template_kwargs=chat_template_kwargs,
    )
    return {
        "layer_pair": layer_pair,
        "first_layer_quant": f"grouped_int8_g{group_size}",
        "second_layer_quant": f"mixed_int4_g{mixed_group_size}_keep{keep_percent:g}pct",
        "mixed_group_size": mixed_group_size,
        "keep_percent": keep_percent,
        "loss": result.loss,
        "ppl": result.ppl,
        "num_tokens": result.num_tokens,
        "num_windows": result.num_windows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run chat-template PPL for mixed precision quantization. For each layer pair, "
            "the first layer uses grouped int8 with group_size=128 by default; the second "
            "layer uses mixed int4. Use mixed_group_size=-1 for one scale per token, or a "
            "positive group size for one scale per token group."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE, help="Local WikiText parquet file.")
    parser.add_argument("--layer-pairs", type=parse_layer_pairs, default=DEFAULT_LAYER_PAIRS)
    parser.add_argument("--keep-percents", type=parse_keep_percents, default=DEFAULT_KEEP_PERCENTS)
    parser.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument("--mixed-group-size", type=int, default=DEFAULT_MIXED_GROUP_SIZE)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--window-length", type=int, default=DEFAULT_WINDOW_LENGTH)
    parser.add_argument("--prefix-length", type=int, default=DEFAULT_PREFIX_LENGTH)
    parser.add_argument("--target-length", type=int, default=DEFAULT_TARGET_LENGTH)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--max-data-length", type=int, default=DEFAULT_MAX_DATA_LENGTH)
    parser.add_argument("--enable-thinking", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(logging.INFO)
    chat_template_kwargs = {"enable_thinking": args.enable_thinking} if args.enable_thinking else None

    rows = []
    for layer_pair in args.layer_pairs:
        for keep_percent in args.keep_percents:
            row = evaluate_one_setting(
                model_path=args.model,
                data_file=args.data_file,
                device=args.device,
                dtype=args.dtype,
                layer_pair=layer_pair,
                group_size=args.group_size,
                mixed_group_size=args.mixed_group_size,
                keep_percent=keep_percent,
                window_length=args.window_length,
                prefix_length=args.prefix_length,
                target_length=args.target_length,
                stride=args.stride,
                max_data_length=args.max_data_length,
                chat_template_kwargs=chat_template_kwargs,
            )
            rows.append(row)
            print(
                f"layers={row['layer_pair']} first={row['first_layer_quant']} "
                f"second={row['second_layer_quant']} loss={row['loss']:.6f} "
                f"ppl={row['ppl']:.6f} tokens={row['num_tokens']} "
                f"windows={row['num_windows']}",
                flush=True,
            )

    print("\nSummary")
    print(
        "layer_pair,first_layer_quant,second_layer_quant,mixed_group_size,"
        "keep_percent,loss,ppl,num_tokens,num_windows"
    )
    for row in rows:
        print(
            f"{row['layer_pair']},{row['first_layer_quant']},{row['second_layer_quant']},"
            f"{row['mixed_group_size']},{row['keep_percent']:g},{row['loss']:.6f},{row['ppl']:.6f},"
            f"{row['num_tokens']},{row['num_windows']}"
        )


if __name__ == "__main__":
    main()
