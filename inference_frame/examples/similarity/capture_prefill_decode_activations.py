import argparse
import ast
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from split_infer import InferenceEngine, configure_logging
from split_infer.datasets import WikiText2PromptDataset
from split_infer.generation import _prepare_encoded_inputs, _step_extra_inputs
from split_infer.inputs import build_chat_inputs, to_device
from split_infer.model_wrapper import SplitModelWrapper


DEFAULT_MODEL_PATH = "/home/share/models/GLM-4-9B-0414/"
DEFAULT_DATA_FILE = "/home/share/dataset/wikitext-2-raw-v1/test-00000-of-00001.parquet"
DEFAULT_OUTPUT_FILE = "prefill_decode_activations.safetensors"
DEFAULT_DTYPE = "float16"
DEFAULT_DEVICE = "cuda"


def parse_layers(value: str) -> tuple[int, int]:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, (list, tuple)) or len(parsed) != 2:
        raise argparse.ArgumentTypeError("layers must contain exactly two integers, for example: '[1, 2]'")
    layer1, layer2 = parsed
    if not isinstance(layer1, int) or not isinstance(layer2, int):
        raise argparse.ArgumentTypeError("layers must contain exactly two integers")
    return layer1, layer2


@contextmanager
def capture_layer_outputs(layers: list, layer_idxs: set[int]):
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer_idx: int):
        def hook(_module, _inputs, output):
            hidden_states = SplitModelWrapper._extract_hidden_states(output)
            captured[layer_idx] = hidden_states.detach().cpu().contiguous()

        return hook

    for layer_idx in sorted(layer_idxs):
        handles.append(layers[layer_idx].register_forward_hook(make_hook(layer_idx)))
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def validate_layers(layer_idxs: tuple[int, int], layer_count: int) -> None:
    for layer_idx in layer_idxs:
        if layer_idx < 0:
            raise ValueError("layer indices must be non-negative")
        if layer_idx >= layer_count:
            raise ValueError(f"layer_idx={layer_idx} is out of range for model with {layer_count} layers")


def load_first_wikitext_prompt(args: argparse.Namespace) -> str:
    dataset = WikiText2PromptDataset(
        split=args.split,
        data_file=args.data_file,
        cache_dir=args.cache_dir,
    )
    for text in dataset:
        return text
    raise ValueError("WikiText2 dataset did not contain any non-empty text rows")


def encode_prompt(engine: InferenceEngine, prompt: str, args: argparse.Namespace) -> dict[str, Any]:
    if args.apply_chat_template:
        messages = []
        if args.system_prompt is not None:
            messages.append({"role": "system", "content": args.system_prompt})
        messages.append({"role": "user", "content": prompt})
        encoded = build_chat_inputs(
            engine.tokenizer,
            messages,
            processor=engine.processor,
            add_generation_prompt=True,
            chat_template_kwargs={"enable_thinking": False},
        )
        encoded = to_device(encoded, engine.device)
    else:
        encoded = engine.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=args.max_input_tokens is not None,
            max_length=args.max_input_tokens,
            add_special_tokens=True,
        )
        encoded = to_device(encoded, engine.device)

    if args.max_input_tokens is not None:
        encoded = _prepare_encoded_inputs(
            encoded,
            device=engine.device,
            max_input_tokens=args.max_input_tokens,
            truncation_side=args.truncation_side,
        )
    return encoded


@torch.no_grad()
def run_once(
    engine: InferenceEngine,
    encoded: dict[str, Any],
    *,
    layer1: int,
    layer2: int,
    decode_warmup_steps: int,
) -> dict[str, torch.Tensor]:
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    original_seq_len = input_ids.shape[-1]
    layer_idxs = {layer1, layer2}
    tensors: dict[str, torch.Tensor] = {}

    engine.wrapper.reset_split_kwargs()

    prefill_inputs = {
        "input_ids": input_ids,
        "use_cache": True,
        **_step_extra_inputs(encoded, key_input_ids=input_ids, original_seq_len=original_seq_len),
    }
    if attention_mask is not None:
        prefill_inputs["attention_mask"] = attention_mask

    with capture_layer_outputs(engine.wrapper.layers, layer_idxs) as captured:
        outputs = engine.wrapper.forward(**prefill_inputs)

    tensors["prefill_layer1"] = captured[layer1]
    tensors["prefill_layer2"] = captured[layer2]

    past_key_values = getattr(outputs, "past_key_values", None)
    if past_key_values is None:
        raise RuntimeError("model did not return past_key_values during prefill")

    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    total_decode_steps = decode_warmup_steps + 2
    for decode_step_idx in range(total_decode_steps):
        if attention_mask is not None:
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)

        decode_inputs = {
            "input_ids": next_token,
            "past_key_values": past_key_values,
            "use_cache": True,
            **_step_extra_inputs(encoded, key_input_ids=next_token, original_seq_len=original_seq_len),
        }
        if attention_mask is not None:
            decode_inputs["attention_mask"] = attention_mask

        should_capture = decode_step_idx >= decode_warmup_steps
        if should_capture:
            with capture_layer_outputs(engine.wrapper.layers, layer_idxs) as captured:
                outputs = engine.wrapper.forward(**decode_inputs)
            capture_idx = decode_step_idx - decode_warmup_steps
            tensors[f"decode_layer1_{capture_idx}"] = captured[layer1]
            tensors[f"decode_layer2_{capture_idx}"] = captured[layer2]
        else:
            outputs = engine.wrapper.forward(**decode_inputs)

        past_key_values = getattr(outputs, "past_key_values", None)
        if past_key_values is None:
            raise RuntimeError(f"model did not return past_key_values during decode step {decode_step_idx}")
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    return tensors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one prefill plus two decode steps and save selected layer activations as safetensors."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local model path.")
    parser.add_argument("--data-file", default=DEFAULT_DATA_FILE, help="Local WikiText parquet file.")
    parser.add_argument("--split", default="test", help="WikiText split to read from.")
    parser.add_argument("--cache-dir", default=None, help="Optional datasets cache directory.")
    parser.add_argument(
        "--layers",
        type=parse_layers,
        required=True,
        help="Exactly two decoder layer indices to capture, for example: '[1, 37]'.",
    )
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--dtype", default=DEFAULT_DTYPE)
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument(
        "--decode-warmup-steps",
        type=int,
        default=0,
        help=(
            "Number of decode steps to run before recording decode_layer1/2_0/1. "
            "For example, 3 records the 4th and 5th decode steps."
        ),
    )
    parser.add_argument("--truncation-side", choices=("left", "right"), default="left")
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--system-prompt", default=None)
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.max_input_tokens is not None and args.max_input_tokens <= 0:
        raise ValueError("--max-input-tokens must be positive when provided")
    if args.decode_warmup_steps < 0:
        raise ValueError("--decode-warmup-steps must be non-negative")

    configure_logging(getattr(logging, args.log_level))
    engine = InferenceEngine(
        model_name_or_path=args.model,
        device=args.device,
        dtype=args.dtype,
        use_cache=True,
        run_load_test=False,
    )
    layer1, layer2 = args.layers
    if layer1 == layer2:
        raise ValueError("--layers must contain two different layer indices")
    validate_layers((layer1, layer2), len(engine.wrapper.layers))

    prompt = load_first_wikitext_prompt(args)
    encoded = encode_prompt(engine, prompt, args)
    tensors = run_once(
        engine,
        encoded,
        layer1=layer1,
        layer2=layer2,
        decode_warmup_steps=args.decode_warmup_steps,
    )

    output_path = Path(args.output_file).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(output_path),
        metadata={
            "model": args.model,
            "prompt": prompt,
            "data_file": args.data_file,
            "split": args.split,
            "layer1": str(layer1),
            "layer2": str(layer2),
            "decode_warmup_steps": str(args.decode_warmup_steps),
            "steps": "prefill+2_decode",
        },
    )
    print(f"Saved 6 activation tensors to {output_path}")
    for key, value in tensors.items():
        print(f"{key}: shape={tuple(value.shape)} dtype={value.dtype}")


if __name__ == "__main__":
    main()
