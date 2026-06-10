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
    make_delta_first_grouped_int8_dequantize_recv_fn,
    make_delta_first_grouped_int8_quantize_send_fn,
    make_delta_second_grouped_int4_dequantize_recv_fn,
    make_delta_second_grouped_int4_quantize_send_fn,
)
from split_infer.datasets import WikiText2PromptDataset


DEFAULT_MODEL_PATH = "/home/share/models/Qwen3-32B/"
DEFAULT_DATA_FILE = "/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet"
DEFAULT_LAYER_PAIRS = [(5, 57)]
DEFAULT_INT8_GROUP_SIZE = 128
DEFAULT_INT4_GROUP_SIZES = [32, 64, 128, 256, 512]

DEFAULT_WINDOW_LENGTH = 1024
DEFAULT_PREFIX_LENGTH = 512
DEFAULT_TARGET_LENGTH = 512
DEFAULT_STRIDE = 512
DEFAULT_MAX_DATA_LENGTH = None
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"


def parse_layer_pairs(value: str) -> list[tuple[int, int]]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("layer pairs must be a list, for example: '[(5, 57), (6, 56)]'")

    layer_pairs = []
    for item in parsed:
        if not isinstance(item, tuple) or len(item) != 2:
            raise argparse.ArgumentTypeError("each layer pair must be a tuple of two integers")
        first_layer, second_layer = item
        if not isinstance(first_layer, int) or not isinstance(second_layer, int):
            raise argparse.ArgumentTypeError("each layer pair must contain integers")
        if first_layer >= second_layer:
            raise argparse.ArgumentTypeError("delta PPL requires first layer index to be smaller than second layer index")
        layer_pairs.append((first_layer, second_layer))
    return layer_pairs


def parse_group_sizes(value: str) -> list[int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("group sizes must be a list, for example: '[32, 64, 128]'")

    group_sizes = []
    for item in parsed:
        if not isinstance(item, int):
            raise argparse.ArgumentTypeError("group sizes must be integers")
        if item <= 0:
            raise argparse.ArgumentTypeError("group sizes must be positive")
        group_sizes.append(item)
    return group_sizes


def build_split_points(
    layer_pair: tuple[int, int],
    *,
    int8_group_size: int,
    int4_group_size: int,
) -> list[SplitPoint]:
    first_layer, second_layer = layer_pair
    if first_layer >= second_layer:
        raise ValueError("delta PPL requires first layer index to be smaller than second layer index")

    return [
        SplitPoint(
            layer_idx=first_layer,
            send_fn=make_delta_first_grouped_int8_quantize_send_fn(int8_group_size),
            recv_fn=make_delta_first_grouped_int8_dequantize_recv_fn(int8_group_size),
        ),
        SplitPoint(
            layer_idx=second_layer,
            send_fn=make_delta_second_grouped_int4_quantize_send_fn(int4_group_size),
            recv_fn=make_delta_second_grouped_int4_dequantize_recv_fn(int4_group_size),
        ),
    ]


def evaluate_one_setting(
    *,
    model_path: str,
    data_file: str,
    device: str,
    dtype: str,
    layer_pair: tuple[int, int],
    int8_group_size: int,
    int4_group_size: int,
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
            int8_group_size=int8_group_size,
            int4_group_size=int4_group_size,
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
        "first_layer_quant": f"delta_first_int8_g{int8_group_size}",
        "second_layer_quant": f"affine_delta_second_int4_g{int4_group_size}",
        "loss": result.loss,
        "ppl": result.ppl,
        "num_tokens": result.num_tokens,
        "num_windows": result.num_windows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run chat-template PPL for delta quantization. The first layer in each pair uses "
            "grouped int8 with group_size=128 by default. The second layer affine-aligns "
            "the first layer's dequantized activation by hidden dimension, subtracts it "
            "before grouped int4 quantization, then adds the affine-aligned first layer "
            "original activation after dequantization."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE, help="Local WikiText parquet file.")
    parser.add_argument("--layer-pairs", type=parse_layer_pairs, default=DEFAULT_LAYER_PAIRS)
    parser.add_argument("--int8-group-size", type=int, default=DEFAULT_INT8_GROUP_SIZE)
    parser.add_argument("--int4-group-sizes", type=parse_group_sizes, default=DEFAULT_INT4_GROUP_SIZES)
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
        for int4_group_size in args.int4_group_sizes:
            row = evaluate_one_setting(
                model_path=args.model,
                data_file=args.data_file,
                device=args.device,
                dtype=args.dtype,
                layer_pair=layer_pair,
                int8_group_size=args.int8_group_size,
                int4_group_size=int4_group_size,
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
    print("layer_pair,first_layer_quant,second_layer_quant,loss,ppl,num_tokens,num_windows")
    for row in rows:
        print(
            f"{row['layer_pair']},{row['first_layer_quant']},{row['second_layer_quant']},"
            f"{row['loss']:.6f},{row['ppl']:.6f},{row['num_tokens']},{row['num_windows']}"
        )


if __name__ == "__main__":
    main()
