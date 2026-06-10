import argparse
import ast
import json
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from split_infer import InferenceEngine, configure_logging
from split_infer.datasets import WikiText2PromptDataset
from split_infer.model_wrapper import SplitModelWrapper


DEFAULT_MODEL_PATH = "/home/share/models/Qwen3-32B/"
DEFAULT_DATA_FILE = "/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet"
# DEFAULT_LAYER_PAIRS = [(1, 37), (2, 36), (3, 35), (4, 34), (5, 33), (6, 32), (7, 31), (8, 30), (9, 29), (10, 28), (11, 27), (12, 26), (13, 25), (14, 24)]
DEFAULT_LAYER_PAIRS = [(1, 61), (3, 59), (5, 57), (7, 55), (9, 53), (11, 51), (13, 49), (15, 47), (17, 45), (19, 43), (21, 41), (23, 39), (25, 37), (28, 34)]
# DEFAULT_DECODE_LAYERS = [1,3,5,7,10,13,16,19,22,25,28,31,33,35,37,39]
DEFAULT_DECODE_LAYERS = [1,5,9,13,17,21,25,29,33,37,41,45,49,53,57,61]
DEFAULT_NUM_INPUTS = 10
DEFAULT_INPUT_LENGTH = 64
DEFAULT_DECODE_STEPS = 10
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"
DEFAULT_OUTPUT_FILE = "qwen_activation_cosine_results.json"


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


def parse_layer_idxs(value: str) -> list[int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("layers must be a list, for example: '[1, 3, 5]'")

    layer_idxs = []
    for item in parsed:
        if not isinstance(item, int):
            raise argparse.ArgumentTypeError("layers must be integers")
        layer_idxs.append(item)
    return layer_idxs


def collect_corpus(dataset: WikiText2PromptDataset) -> str:
    return "\n\n".join(text for text in dataset if text and text.strip())


def build_input_windows(
    tokenizer: Any,
    corpus: str,
    *,
    num_inputs: int,
    input_length: int,
) -> list[torch.Tensor]:
    encoded = tokenizer(corpus, return_tensors="pt", add_special_tokens=False)
    token_ids = encoded["input_ids"][0]
    required_tokens = num_inputs * input_length
    if token_ids.shape[-1] < required_tokens:
        raise ValueError(
            f"dataset only has {token_ids.shape[-1]} tokens after tokenization, "
            f"but {required_tokens} are required"
        )

    windows = []
    for input_idx in range(num_inputs):
        begin = input_idx * input_length
        end = begin + input_length
        windows.append(token_ids[begin:end].unsqueeze(0))
    return windows


def cosine_similarity(left: torch.Tensor, right: torch.Tensor) -> float:
    left_flat = left.float().reshape(-1)
    right_flat = right.float().reshape(-1)
    return float(F.cosine_similarity(left_flat, right_flat, dim=0).item())


@contextmanager
def capture_layer_outputs(layers: list, layer_idxs: set[int]):
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            hidden_states = SplitModelWrapper._extract_hidden_states(output)
            captured[layer_idx] = hidden_states.detach()

        return hook

    for layer_idx in sorted(layer_idxs):
        handles.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def validate_layer_idxs(layer_idxs: set[int], layer_count: int, *, label: str) -> None:
    for layer_idx in layer_idxs:
        if layer_idx < 0:
            raise ValueError(f"{label} layer indices must be non-negative")
        if layer_idx >= layer_count:
            raise ValueError(f"{label} layer_idx={layer_idx} is out of range for model with {layer_count} layers")


def validate_layers(layer_pairs: list[tuple[int, int]], decode_layers: set[int], layer_count: int) -> None:
    for left, right in layer_pairs:
        if left < 0 or right < 0:
            raise ValueError("layer indices must be non-negative")
        if left >= layer_count or right >= layer_count:
            raise ValueError(f"layer pair {(left, right)} is out of range for model with {layer_count} layers")
    validate_layer_idxs(decode_layers, layer_count, label="decode")


@torch.no_grad()
def analyze_one_input(
    engine: InferenceEngine,
    input_ids: torch.Tensor,
    *,
    layer_pairs: list[tuple[int, int]],
    prefill_layers: set[int],
    decode_layers: set[int],
    decode_steps: int,
) -> tuple[dict[str, float], dict[str, float]]:
    input_ids = input_ids.to(engine.device)
    attention_mask = torch.ones_like(input_ids)

    with capture_layer_outputs(engine.wrapper.layers, prefill_layers) as captured:
        outputs = engine.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        prefill_activations = {layer_idx: value for layer_idx, value in captured.items()}

    prefill_pair_cosine = {}
    for left, right in layer_pairs:
        prefill_pair_cosine[f"{left},{right}"] = cosine_similarity(
            prefill_activations[left],
            prefill_activations[right],
        )

    past_key_values = getattr(outputs, "past_key_values", None)
    if past_key_values is None:
        raise RuntimeError("model did not return past_key_values during prefill")

    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    decode_activations: dict[int, list[torch.Tensor]] = {layer_idx: [] for layer_idx in decode_layers}

    for _step_idx in range(decode_steps):
        attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)
        with capture_layer_outputs(engine.wrapper.layers, decode_layers) as captured:
            outputs = engine.model(
                input_ids=next_token,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            for layer_idx in decode_layers:
                decode_activations[layer_idx].append(captured[layer_idx])

        past_key_values = getattr(outputs, "past_key_values", None)
        if past_key_values is None:
            raise RuntimeError("model did not return past_key_values during decode")
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    decode_adjacent_cosine = {}
    for layer_idx, activations in decode_activations.items():
        similarities = [
            cosine_similarity(previous, current)
            for previous, current in zip(activations, activations[1:])
        ]
        decode_adjacent_cosine[str(layer_idx)] = sum(similarities) / len(similarities)

    return prefill_pair_cosine, decode_adjacent_cosine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure activation cosine similarity during prefill and decode.")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE, help="Local WikiText parquet file.")
    parser.add_argument("--layer-pairs", type=parse_layer_pairs, default=DEFAULT_LAYER_PAIRS)
    parser.add_argument(
        "--decode-layers",
        type=parse_layer_idxs,
        default=DEFAULT_DECODE_LAYERS,
        help="Layers to capture during decode, for example: '[1, 3, 5]'. Defaults to all layers in --layer-pairs.",
    )
    parser.add_argument("--num-inputs", type=int, default=DEFAULT_NUM_INPUTS)
    parser.add_argument("--input-length", type=int, default=DEFAULT_INPUT_LENGTH)
    parser.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.num_inputs <= 0:
        raise ValueError("--num-inputs must be positive")
    if args.input_length <= 0:
        raise ValueError("--input-length must be positive")
    if args.decode_steps < 2:
        raise ValueError("--decode-steps must be at least 2 to compute adjacent-step cosine similarity")

    configure_logging(logging.INFO)
    engine = InferenceEngine(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        run_load_test=False,
    )
    prefill_layers = {layer_idx for pair in args.layer_pairs for layer_idx in pair}
    decode_layers = set(args.decode_layers) if args.decode_layers is not None else set(prefill_layers)
    validate_layers(args.layer_pairs, decode_layers, len(engine.wrapper.layers))

    dataset = WikiText2PromptDataset(split="test", data_file=args.data_file)
    corpus = collect_corpus(dataset)
    input_windows = build_input_windows(
        engine.tokenizer,
        corpus,
        num_inputs=args.num_inputs,
        input_length=args.input_length,
    )

    prefill_pair_cosine: dict[str, list[float]] = {f"{left},{right}": [] for left, right in args.layer_pairs}
    decode_adjacent_cosine: dict[str, list[float]] = {str(layer_idx): [] for layer_idx in sorted(decode_layers)}

    for input_ids in tqdm(input_windows, desc="Activation cosine inputs"):
        prefill_values, decode_values = analyze_one_input(
            engine,
            input_ids,
            layer_pairs=args.layer_pairs,
            prefill_layers=prefill_layers,
            decode_layers=decode_layers,
            decode_steps=args.decode_steps,
        )
        for key, value in prefill_values.items():
            prefill_pair_cosine[key].append(value)
        for key, value in decode_values.items():
            decode_adjacent_cosine[key].append(value)

    results = {
        "config": {
            "model": args.model,
            "data_file": args.data_file,
            "layer_pairs": args.layer_pairs,
            "decode_layers": sorted(decode_layers),
            "num_inputs": args.num_inputs,
            "input_length": args.input_length,
            "decode_steps": args.decode_steps,
            "dtype": args.dtype,
            "device": args.device,
        },
        "prefill_pair_cosine": prefill_pair_cosine,
        "decode_adjacent_cosine": decode_adjacent_cosine,
    }

    output_path = Path(args.output_file)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved activation cosine results to {output_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
