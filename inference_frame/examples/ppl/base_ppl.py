import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from split_infer import InferenceEngine, configure_logging
from split_infer.datasets import WikiText2PromptDataset


DEFAULT_MODEL_PATH = "/home/share/models/Qwen3-32B/"
DEFAULT_DATA_FILE = "/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet"

DEFAULT_WINDOW_LENGTH = 1024
DEFAULT_PREFIX_LENGTH = 512
DEFAULT_TARGET_LENGTH = 512
DEFAULT_STRIDE = 512
DEFAULT_MAX_DATA_LENGTH = None
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run baseline chat-template PPL without split quantization.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE, help="Local WikiText parquet file.")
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

    engine = InferenceEngine(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        run_load_test=False,
    )
    dataset = WikiText2PromptDataset(split="test", data_file=args.data_file)

    result = engine.evaluate_chat_template_ppl(
        dataset,
        window_length=args.window_length,
        prefix_length=args.prefix_length,
        target_length=args.target_length,
        stride=args.stride,
        max_data_length=args.max_data_length,
        chat_template_kwargs=chat_template_kwargs,
    )

    print(
        f"baseline loss={result.loss:.6f} ppl={result.ppl:.6f} "
        f"tokens={result.num_tokens} windows={result.num_windows}"
    )
    print("\nSummary")
    print("setting,loss,ppl,num_tokens,num_windows")
    print(f"baseline,{result.loss:.6f},{result.ppl:.6f},{result.num_tokens},{result.num_windows}")


if __name__ == "__main__":
    main()
