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

from split_infer import (
    InferenceEngine,
    StatefulGRUActivationPredictor,
    StatefulTransformerActivationPredictor,
    configure_logging,
)
from split_infer.datasets import WikiText2PromptDataset
from split_infer.model_wrapper import SplitModelWrapper


DEFAULT_MODEL_PATH = "/home/share/models/GLM-4-9B-0414/"
DEFAULT_DATA_FILE = "/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet"
DEFAULT_DECODE_LAYERS = [5, 33]
DEFAULT_PREDICTOR_TYPES = ["gru", "transformer"]
DEFAULT_PREDICTOR_PATHS = [
    "/home/zmx/dev/split_trans/predictor_trainer/checkpoints/glm/gru/layer5/best.pt",
    "/home/zmx/dev/split_trans/predictor_trainer/checkpoints/glm/transformer/layer33/best.pt",
]
DEFAULT_NUM_INPUTS = 10
DEFAULT_INPUT_LENGTH = 64
DEFAULT_DECODE_STEPS = 10
DEFAULT_PREDICTOR_WARMUP_TOKENS = 24
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"
DEFAULT_PREDICTOR_DEVICE = "cuda"
DEFAULT_PREDICTOR_DTYPE = "bfloat16"
DEFAULT_OUTPUT_FILE = "glm_decode_predictor_cosine_results.json"


def parse_layer_idxs(value: str) -> list[int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("layers must be a list, for example: '[5, 33]'")
    layer_idxs = []
    for item in parsed:
        if not isinstance(item, int):
            raise argparse.ArgumentTypeError("layers must be integers")
        layer_idxs.append(item)
    return layer_idxs


def parse_string_list(value: str) -> list[str]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError("value must be a list, for example: \"['gru', 'transformer']\"")
    values = []
    for item in parsed:
        if not isinstance(item, str):
            raise argparse.ArgumentTypeError("list items must be strings")
        values.append(item)
    return values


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


def last_tokens(hidden_states: torch.Tensor, count: int) -> torch.Tensor:
    if hidden_states.ndim != 3:
        raise ValueError(f"expected activation shape [batch, seq, hidden], got {tuple(hidden_states.shape)}")
    return hidden_states[:, -min(count, hidden_states.shape[1]) :, :]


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


def validate_layers(layer_idxs: set[int], layer_count: int) -> None:
    for layer_idx in layer_idxs:
        if layer_idx < 0:
            raise ValueError("layer indices must be non-negative")
        if layer_idx >= layer_count:
            raise ValueError(f"layer_idx={layer_idx} is out of range for model with {layer_count} layers")


def build_predictors(
    *,
    layer_idxs: list[int],
    predictor_types: list[str],
    predictor_paths: list[str],
    device: str,
    dtype: str,
) -> dict[int, StatefulGRUActivationPredictor | StatefulTransformerActivationPredictor]:
    if len(layer_idxs) != 2:
        raise ValueError("--decode-layers must contain exactly two layers")
    if len(predictor_types) != len(layer_idxs):
        raise ValueError("--predictor-types must have the same length as --decode-layers")
    if len(predictor_paths) != len(layer_idxs):
        raise ValueError("--predictor-paths must have the same length as --decode-layers")

    predictors = {}
    for layer_idx, predictor_type, predictor_path in zip(layer_idxs, predictor_types, predictor_paths):
        normalized_type = predictor_type.lower()
        if normalized_type == "gru":
            predictors[layer_idx] = StatefulGRUActivationPredictor.from_checkpoint(
                predictor_path,
                device=device,
                dtype=dtype,
            )
        elif normalized_type in {"transformer", "cacheable_transformer"}:
            predictors[layer_idx] = StatefulTransformerActivationPredictor.from_checkpoint(
                predictor_path,
                device=device,
                dtype=dtype,
            )
        else:
            raise ValueError(f"unsupported predictor type {predictor_type!r}; expected 'gru' or 'transformer'")
    return predictors


@torch.no_grad()
def analyze_one_input(
    engine: InferenceEngine,
    input_ids: torch.Tensor,
    *,
    decode_layers: set[int],
    predictors: dict[int, StatefulGRUActivationPredictor | StatefulTransformerActivationPredictor],
    decode_steps: int,
    predictor_warmup_tokens: int,
) -> dict[str, dict[str, list[float]]]:
    input_ids = input_ids.to(engine.device)
    attention_mask = torch.ones_like(input_ids)

    with capture_layer_outputs(engine.wrapper.layers, decode_layers) as captured:
        outputs = engine.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        prefill_activations = {layer_idx: value for layer_idx, value in captured.items()}

    for layer_idx in decode_layers:
        predictors[layer_idx].reset()
        predictors[layer_idx].warmup(last_tokens(prefill_activations[layer_idx], predictor_warmup_tokens))

    past_key_values = getattr(outputs, "past_key_values", None)
    if past_key_values is None:
        raise RuntimeError("model did not return past_key_values during prefill")

    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    previous_decode: dict[int, torch.Tensor] = {}
    layer_results = {
        str(layer_idx): {
            "adjacent_decode_cosine": [],
            "predictor_cosine": [],
        }
        for layer_idx in sorted(decode_layers)
    }

    for _step_idx in range(decode_steps):
        attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)
        with capture_layer_outputs(engine.wrapper.layers, decode_layers) as captured:
            outputs = engine.model(
                input_ids=next_token,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )

        for layer_idx in sorted(decode_layers):
            current = captured[layer_idx]
            predicted = predictors[layer_idx].predict_like(current)
            key = str(layer_idx)
            layer_results[key]["predictor_cosine"].append(cosine_similarity(current, predicted))
            if layer_idx in previous_decode:
                layer_results[key]["adjacent_decode_cosine"].append(
                    cosine_similarity(previous_decode[layer_idx], current)
                )
            predictors[layer_idx].update(current)
            previous_decode[layer_idx] = current

        past_key_values = getattr(outputs, "past_key_values", None)
        if past_key_values is None:
            raise RuntimeError("model did not return past_key_values during decode")
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    return layer_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure decode activation cosine similarity against the previous decode step "
            "and against predictor outputs. Predictor type is configured per decode layer."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE, help="Local WikiText parquet file.")
    parser.add_argument("--decode-layers", type=parse_layer_idxs, default=DEFAULT_DECODE_LAYERS)
    parser.add_argument("--predictor-types", type=parse_string_list, default=DEFAULT_PREDICTOR_TYPES)
    parser.add_argument("--predictor-paths", type=parse_string_list, default=DEFAULT_PREDICTOR_PATHS)
    parser.add_argument("--num-inputs", type=int, default=DEFAULT_NUM_INPUTS)
    parser.add_argument("--input-length", type=int, default=DEFAULT_INPUT_LENGTH)
    parser.add_argument("--decode-steps", type=int, default=DEFAULT_DECODE_STEPS)
    parser.add_argument("--predictor-warmup-tokens", type=int, default=DEFAULT_PREDICTOR_WARMUP_TOKENS)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--predictor-device", default=DEFAULT_PREDICTOR_DEVICE)
    parser.add_argument("--predictor-dtype", default=DEFAULT_PREDICTOR_DTYPE)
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
    if args.predictor_warmup_tokens <= 0:
        raise ValueError("--predictor-warmup-tokens must be positive")

    configure_logging(logging.INFO)
    engine = InferenceEngine(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        run_load_test=False,
    )
    if len(args.decode_layers) != 2:
        raise ValueError("--decode-layers must contain exactly two layers")
    decode_layers = set(args.decode_layers)
    validate_layers(decode_layers, len(engine.wrapper.layers))
    predictors = build_predictors(
        layer_idxs=args.decode_layers,
        predictor_types=args.predictor_types,
        predictor_paths=args.predictor_paths,
        device=args.predictor_device,
        dtype=args.predictor_dtype,
    )

    dataset = WikiText2PromptDataset(split="test", data_file=args.data_file)
    corpus = collect_corpus(dataset)
    input_windows = build_input_windows(
        engine.tokenizer,
        corpus,
        num_inputs=args.num_inputs,
        input_length=args.input_length,
    )

    flattened_results = {
        str(layer_idx): {
            "adjacent_decode_cosine": [],
            "predictor_cosine": [],
        }
        for layer_idx in sorted(decode_layers)
    }
    per_input_results = []

    for input_idx, input_ids in enumerate(tqdm(input_windows, desc="Decode predictor cosine inputs")):
        input_result = analyze_one_input(
            engine,
            input_ids,
            decode_layers=decode_layers,
            predictors=predictors,
            decode_steps=args.decode_steps,
            predictor_warmup_tokens=args.predictor_warmup_tokens,
        )
        per_input_results.append({"input_idx": input_idx, "layers": input_result})
        for layer_key, metrics in input_result.items():
            flattened_results[layer_key]["adjacent_decode_cosine"].extend(metrics["adjacent_decode_cosine"])
            flattened_results[layer_key]["predictor_cosine"].extend(metrics["predictor_cosine"])

    results = {
        "config": {
            "model": args.model,
            "data_file": args.data_file,
            "decode_layers": args.decode_layers,
            "predictor_paths": {
                str(layer_idx): path for layer_idx, path in zip(args.decode_layers, args.predictor_paths)
            },
            "predictor_types": {
                str(layer_idx): predictor_type
                for layer_idx, predictor_type in zip(args.decode_layers, args.predictor_types)
            },
            "num_inputs": args.num_inputs,
            "input_length": args.input_length,
            "decode_steps": args.decode_steps,
            "predictor_warmup_tokens": args.predictor_warmup_tokens,
            "dtype": args.dtype,
            "device": args.device,
            "predictor_dtype": args.predictor_dtype,
            "predictor_device": args.predictor_device,
        },
        "decode_cosine": flattened_results,
        "per_input": per_input_results,
    }

    output_path = Path(args.output_file)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved decode predictor cosine results to {output_path}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
