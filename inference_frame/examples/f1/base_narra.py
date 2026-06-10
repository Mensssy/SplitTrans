import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from split_infer import InferenceEngine, configure_logging
from split_infer.datasets import NarrativeQAPromptDataset


DEFAULT_MODEL_PATH = "/home/share/models/Qwen3-32B"
DEFAULT_DATA_PATH = "/home/share/dataset/narrative_qa/"
DEFAULT_OUTPUT_FILE = "qwen_base_narra.jsonl"
DEFAULT_CONTEXT_LENGTH = 4096
DEFAULT_MAX_NEW_TOKENS = 16
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate NarrativeQA predictions for later F1/EM evaluation. The input data path "
            "may be a parquet file or a directory containing multiple parquet files."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-path", default=DEFAULT_DATA_PATH, help="NarrativeQA parquet file or directory.")
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE, help="Output JSONL path.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--max-context-length", type=int, default=DEFAULT_CONTEXT_LENGTH)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true", help="Disable KV cache during generation.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    configure_logging(logging.INFO)

    engine = InferenceEngine(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        run_load_test=False,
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
        use_cache=not args.no_cache,
    )
    print(f"wrote {count} predictions to {args.output_file}")


if __name__ == "__main__":
    main()
