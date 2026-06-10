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
    per_token_int4_dequantize_recv_fn,
    per_token_int4_quantize_send_fn,
    per_token_int8_dequantize_recv_fn,
    per_token_int8_quantize_send_fn,
)
from split_infer.datasets import WikiText2PromptDataset


DEFAULT_MODEL_PATH = "/home/share/models/Qwen3-32B/"
DEFAULT_DATA_FILE = "/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet"
DEFAULT_LAYER_PAIRS = [(5, 57)]

DEFAULT_WINDOW_LENGTH = 1024
DEFAULT_PREFIX_LENGTH = 512
DEFAULT_TARGET_LENGTH = 512
DEFAULT_STRIDE = 512
DEFAULT_MAX_DATA_LENGTH = None
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"
DEFAULT_GROUP_SIZE = 128


def parse_layer_pairs(value: str) -> list[tuple[int, int]]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("layer pairs must be a list, for example: '[(1, 37), (2, 36)]'")

    layer_pairs = []
    for item in parsed:
        if not isinstance(item, tuple) or len(item) != 2:
            raise argparse.ArgumentTypeError("each layer pair must be a tuple of two integers")
        left, right = item
        if not isinstance(left, int) or not isinstance(right, int):
            raise argparse.ArgumentTypeError("each layer pair must contain integers")
        layer_pairs.append((left, right))
    return layer_pairs


def build_split_points(
    layer_pair: tuple[int, int],
    *,
    group_size: int,
    second_layer_send_fn,
    second_layer_recv_fn,
) -> list[SplitPoint]:
    left, right = layer_pair
    return [
        SplitPoint(
            layer_idx=left,
            send_fn=make_grouped_int8_quantize_send_fn(group_size),
            recv_fn=make_grouped_int8_dequantize_recv_fn(group_size),
        ),
        SplitPoint(
            layer_idx=right,
            send_fn=second_layer_send_fn,
            recv_fn=second_layer_recv_fn,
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
    second_layer_quant: str,
    second_layer_send_fn,
    second_layer_recv_fn,
    window_length: int,
    prefix_length: int,
    target_length: int,
    stride: int,
    max_data_length: int,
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
            second_layer_send_fn=second_layer_send_fn,
            second_layer_recv_fn=second_layer_recv_fn,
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
        "second_layer_quant": second_layer_quant,
        "loss": result.loss,
        "ppl": result.ppl,
        "num_tokens": result.num_tokens,
        "num_windows": result.num_windows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run chat-template PPL for split layer pairs. The first layer in each pair uses "
            "grouped int8 with group_size=128 by default; the second layer is tested with "
            "per-token int8 and per-token int4."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE, help="Local WikiText parquet file.")
    parser.add_argument("--layer-pairs", type=parse_layer_pairs, default=DEFAULT_LAYER_PAIRS)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--window-length", type=int, default=DEFAULT_WINDOW_LENGTH)
    parser.add_argument("--prefix-length", type=int, default=DEFAULT_PREFIX_LENGTH)
    parser.add_argument("--target-length", type=int, default=DEFAULT_TARGET_LENGTH)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--max-data-length", type=int, default=DEFAULT_MAX_DATA_LENGTH)
    parser.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument("--enable-thinking", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(logging.INFO)
    chat_template_kwargs = {"enable_thinking": args.enable_thinking} if args.enable_thinking else None

    rows = []
    second_layer_settings = [
        ("pertoken_int8", per_token_int8_quantize_send_fn, per_token_int8_dequantize_recv_fn),
        ("pertoken_int4", per_token_int4_quantize_send_fn, per_token_int4_dequantize_recv_fn),
    ]
    for layer_pair in args.layer_pairs:
        for second_layer_quant, send_fn, recv_fn in second_layer_settings:
            row = evaluate_one_setting(
                model_path=args.model,
                data_file=args.data_file,
                device=args.device,
                dtype=args.dtype,
                layer_pair=layer_pair,
                group_size=args.group_size,
                second_layer_quant=second_layer_quant,
                second_layer_send_fn=send_fn,
                second_layer_recv_fn=recv_fn,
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
                f"second={row['second_layer_quant']} "
                f"loss={row['loss']:.6f} ppl={row['ppl']:.6f} "
                f"tokens={row['num_tokens']} windows={row['num_windows']}",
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
