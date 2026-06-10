import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from accelerate import infer_auto_device_map
from accelerate.big_modeling import init_empty_weights
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


VERBOSE_ENV_VAR = "ACT_CAPTURE_VERBOSE"


DEFAULT_CONFIG: Dict[str, Any] = {
    "model_path": None,
    "input_path": None,
    "output_dir": "outputs",
    "layer": 0,
    "max_samples": None,
    "max_seq_len": 128,
    "prompt_tail_len": 32,
    "buffer_max_bytes": 3 * 1024 * 1024 * 1024,
    "trust_remote_code": True,
    "startup_test_prompt": "你是谁？",
    "startup_test_max_new_tokens": 32,
    "gpu_memory_margin_gib": 1,
    "torch_dtype": "float16",
    "attn_implementation": "sdpa",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture intermediate activations from a local causal LM."
    )
    parser.add_argument("--config", type=str, help="Path to a JSON config file.")
    parser.add_argument("--model_path", type=str, help="Local model directory.")
    parser.add_argument("--input_path", type=str, help="Path to the input jsonl file.")
    parser.add_argument("--output_dir", type=str, help="Directory for saved outputs.")
    parser.add_argument("--layer", type=int, help="0-based transformer layer index.")
    parser.add_argument(
        "--max_samples",
        type=int,
        help="Number of valid jsonl samples to read. Defaults to all valid samples.",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        help="Maximum activation sequence length to save per sample.",
    )
    parser.add_argument(
        "--prompt_tail_len",
        type=int,
        help="If prompt is longer than this, keep only the last prompt activations.",
    )
    parser.add_argument(
        "--buffer_max_bytes",
        type=int,
        help="Flush activations when in-memory buffer exceeds this many bytes.",
    )
    parser.add_argument(
        "--trust_remote_code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Pass through to from_pretrained. Defaults to true.",
    )
    parser.add_argument(
        "--startup_test_prompt",
        type=str,
        help="Prompt used for the startup self-test generation.",
    )
    parser.add_argument(
        "--startup_test_max_new_tokens",
        type=int,
        help="Maximum new tokens for the startup self-test generation.",
    )
    parser.add_argument(
        "--gpu_memory_margin_gib",
        type=int,
        help="Reserved memory per visible GPU in GiB when building the device map.",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        help="Torch dtype for model loading, e.g. float16 or bfloat16.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        help="Attention backend for model loading, e.g. sdpa or flash_attention_2.",
    )
    return parser.parse_args()


def load_json_config(config_path: Optional[str]) -> Dict[str, Any]:
    if not config_path:
        return {}

    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("Config file must contain a JSON object.")
    return data


def is_verbose_logging_enabled() -> bool:
    value = os.getenv(VERBOSE_ENV_VAR, "")
    return value.lower() in {"1", "true", "yes", "on"}


def log_info(message: str) -> None:
    print(message)


def log_verbose(message: str) -> None:
    if is_verbose_logging_enabled():
        print(message)


def merge_config(args: argparse.Namespace) -> Dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    config.update(load_json_config(args.config))

    for key, value in vars(args).items():
        if key == "config":
            continue
        if value is not None:
            config[key] = value

    for required_key in ("model_path", "input_path"):
        if not config.get(required_key):
            raise ValueError(f"Missing required configuration: {required_key}")

    if config["layer"] < 0:
        raise ValueError("--layer must be >= 0")
    if config["max_samples"] is not None and config["max_samples"] <= 0:
        raise ValueError("--max_samples must be > 0")
    if config["max_seq_len"] <= 0:
        raise ValueError("--max_seq_len must be > 0")
    if config["prompt_tail_len"] <= 0:
        raise ValueError("--prompt_tail_len must be > 0")
    if config["buffer_max_bytes"] <= 0:
        raise ValueError("--buffer_max_bytes must be > 0")
    if config["startup_test_max_new_tokens"] <= 0:
        raise ValueError("--startup_test_max_new_tokens must be > 0")
    if config["gpu_memory_margin_gib"] < 0:
        raise ValueError("--gpu_memory_margin_gib must be >= 0")
    if config["torch_dtype"] not in {"float16", "bfloat16", "float32"}:
        raise ValueError("--torch_dtype must be one of: float16, bfloat16, float32")

    return config


def load_valid_samples(input_path: str, max_samples: Optional[int]) -> List[Dict[str, str]]:
    samples: List[Dict[str, str]] = []
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input jsonl not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if max_samples is not None and len(samples) >= max_samples:
                break

            line = line.strip()
            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not isinstance(item, dict):
                continue

            sample_id = item.get("sample_id")
            text = item.get("text")
            if not isinstance(sample_id, str) or not isinstance(text, str) or not text:
                continue

            samples.append({"sample_id": sample_id, "text": text})

    log_info(f"Loaded {len(samples)} valid samples from {path}")
    return samples


def load_local_model_and_tokenizer(config: Dict[str, Any]):
    model_path = Path(config["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")
    if not model_path.is_dir():
        raise ValueError(f"Model path must be a directory: {model_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Refusing to load the model on CPU.")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path),
        trust_remote_code=config["trust_remote_code"],
        local_files_only=True,
    )
    max_memory = build_gpu_max_memory(config)
    load_kwargs = {
        "trust_remote_code": config["trust_remote_code"],
        "device_map": "auto",
        "max_memory": max_memory,
        "low_cpu_mem_usage": True,
        "local_files_only": True,
        "torch_dtype": resolve_torch_dtype(config["torch_dtype"]),
    }
    if config.get("attn_implementation"):
        load_kwargs["attn_implementation"] = config["attn_implementation"]

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        **load_kwargs,
    )

    if not model_uses_cuda(model):
        if torch.cuda.device_count() == 1:
            log_info("`device_map=auto` did not place the model on CUDA. Falling back to `cuda:0`.")
            model = model.to("cuda:0")
        else:
            raise RuntimeError(
                "Transformers loaded the model on CPU instead of CUDA with "
                "`device_map='auto'`. This is usually an environment or backend issue. "
                "Try `torch_dtype=float16`, `attn_implementation=sdpa`, and ACT_CAPTURE_VERBOSE=1."
            )

    if not model_uses_cuda(model):
        raise RuntimeError("Model failed to load onto GPU. Refusing to continue on CPU.")

    model.eval()
    return model, tokenizer


def run_startup_self_test(model, tokenizer, prompt: str, max_new_tokens: int) -> None:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    input_device = get_model_input_device(model)
    input_ids = encoded["input_ids"].to(input_device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(input_device)

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = eos_token_id

    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )

    prompt_len = input_ids.shape[1]
    new_token_ids = generated[0, prompt_len:]
    generated_text = tokenizer.decode(new_token_ids, skip_special_tokens=False).strip()
    log_info(f"Startup self-test completed. Response: {generated_text}")
    log_verbose("=== Startup self-test ===")
    log_verbose("Input format: apply_chat_template_no_thinking")
    log_verbose(f"Prompt: {prompt}")
    log_verbose("Response:")
    log_verbose(generated_text)
    log_verbose("=========================")


def print_model_diagnostics(model) -> None:
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        log_info(f"Model placement: sharded across devices -> {hf_device_map}")
    else:
        log_info(f"Model placement: single device -> {get_model_input_device(model)}")

    if torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(device_index) / (1024 ** 3)
            reserved = torch.cuda.memory_reserved(device_index) / (1024 ** 3)
            total = torch.cuda.get_device_properties(device_index).total_memory / (1024 ** 3)
            log_verbose(
                f"cuda:{device_index} allocated={allocated:.2f}GB "
                f"reserved={reserved:.2f}GB total={total:.2f}GB"
            )


def print_sharding_diagnostics(config: Dict[str, Any]) -> None:
    if not is_verbose_logging_enabled():
        return

    print("=== Sharding diagnostics ===")
    if not torch.cuda.is_available():
        print("CUDA is not available, so multi-GPU sharding cannot be used.")
        print("===========================")
        return

    inferred_device_map, gpu_max_memory, no_split_module_classes = build_device_map_plan(config)
    print(f"no_split_module_classes: {no_split_module_classes}")
    print(f"max_memory used for inference: {gpu_max_memory}")
    print(f"infer_auto_device_map result: {inferred_device_map}")
    if inferred_device_map == {"": 0}:
        print(
            "Reason: accelerate thinks the full model fits on cuda:0, "
            "so auto-sharding does not split it across multiple GPUs."
        )
    elif len(inferred_device_map) == 1:
        print(
            "Reason: accelerate produced a single-device placement, "
            "so no model sharding is needed under the current memory limits."
        )
    else:
        print(
            "accelerate can infer a multi-device map. If runtime loading still stays on one device, "
            "the issue is in the actual from_pretrained dispatch path rather than the sharding planner."
        )
    print("===========================")


def build_gpu_max_memory(config: Dict[str, Any]) -> Dict[Any, str]:
    max_memory: Dict[Any, str] = {}
    margin_gib = config["gpu_memory_margin_gib"]
    for device_index in range(torch.cuda.device_count()):
        total_gib = int(torch.cuda.get_device_properties(device_index).total_memory // (1024 ** 3))
        usable_gib = max(1, total_gib - margin_gib)
        max_memory[device_index] = f"{usable_gib}GiB"
    return max_memory


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[dtype_name]


def infer_no_split_module_classes(model) -> List[str]:
    candidates: List[str] = []
    for name, module in model.named_modules():
        parts = name.split(".")
        if not parts:
            continue
        if not parts[-1].isdigit():
            continue
        class_name = type(module).__name__
        if "DecoderLayer" in class_name or class_name.endswith("Block"):
            if class_name not in candidates:
                candidates.append(class_name)
    return candidates


def build_device_map_plan(config: Dict[str, Any]) -> Tuple[Dict[Any, Any], Dict[Any, str], List[str]]:
    model_config = AutoConfig.from_pretrained(
        str(config["model_path"]),
        trust_remote_code=config["trust_remote_code"],
        local_files_only=True,
    )
    with init_empty_weights():
        empty_model = AutoModelForCausalLM.from_config(
            model_config,
            trust_remote_code=config["trust_remote_code"],
        )

    no_split_module_classes = infer_no_split_module_classes(empty_model)
    if not no_split_module_classes:
        raise RuntimeError(
            "Could not infer the transformer block class for sharding. "
            "Set ACT_CAPTURE_VERBOSE=1 and inspect the model structure."
        )

    max_memory = build_gpu_max_memory(config)
    inferred_device_map = infer_auto_device_map(
        empty_model,
        max_memory=max_memory,
        no_split_module_classes=no_split_module_classes,
    )
    return inferred_device_map, max_memory, no_split_module_classes


def model_uses_cuda(model) -> bool:
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        for device in hf_device_map.values():
            if isinstance(device, str) and device.startswith("cuda"):
                return True
            if isinstance(device, int):
                return True

    try:
        first_param = next(model.parameters())
    except StopIteration:
        return False
    return first_param.device.type == "cuda"


def get_model_input_device(model) -> torch.device:
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        for device in hf_device_map.values():
            if isinstance(device, int):
                return torch.device(f"cuda:{device}")
            if isinstance(device, str) and device.startswith("cuda"):
                return torch.device(device)

    try:
        first_param = next(model.parameters())
    except StopIteration as exc:
        raise RuntimeError("Model has no parameters to infer device from.") from exc
    return first_param.device


def select_layer_hidden(hidden_states: Tuple[torch.Tensor, ...], layer_index: int) -> torch.Tensor:
    model_layer_count = len(hidden_states) - 1
    # print(model_layer_count)
    if layer_index >= model_layer_count:
        raise ValueError(
            f"Requested layer {layer_index}, but model returned {model_layer_count} layers."
        )
    return hidden_states[layer_index + 1]


def greedy_next_token(logits: torch.Tensor) -> torch.Tensor:
    return torch.argmax(logits[:, -1, :], dim=-1)


def capture_sample_activation(
    model,
    tokenizer,
    text: str,
    layer_index: int,
    max_seq_len: int,
    prompt_tail_len: int,
) -> Tuple[torch.Tensor, str]:
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    input_device = get_model_input_device(model)
    input_ids = encoded["input_ids"].to(input_device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(input_device)

    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None and getattr(model.config, "eos_token_id", None) is not None:
        eos_token_id = model.config.eos_token_id

    with torch.no_grad():
        prompt_outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

        prompt_hidden = select_layer_hidden(prompt_outputs.hidden_states, layer_index)[0]
        prompt_len = prompt_hidden.shape[0]

        if prompt_len > prompt_tail_len:
            kept_prompt_hidden = prompt_hidden[-prompt_tail_len:]
        else:
            kept_prompt_hidden = prompt_hidden

        decode_limit = (
            max_seq_len - prompt_tail_len
            if prompt_len > prompt_tail_len
            else max_seq_len - prompt_len
        )
        decode_limit = max(0, decode_limit)

        pieces = [kept_prompt_hidden.detach().to("cpu", dtype=torch.bfloat16)]
        past_key_values = prompt_outputs.past_key_values
        generated_token_ids: List[int] = []

        if decode_limit == 0:
            return torch.cat(pieces, dim=0), ""

        next_token = greedy_next_token(prompt_outputs.logits)
        current_attention_mask = attention_mask

        for _ in range(decode_limit):
            step_attention_mask = None
            if current_attention_mask is not None:
                current_attention_mask = torch.cat(
                    [
                        current_attention_mask,
                        torch.ones(
                            (current_attention_mask.shape[0], 1),
                            dtype=current_attention_mask.dtype,
                            device=current_attention_mask.device,
                        ),
                    ],
                    dim=1,
                )
                step_attention_mask = current_attention_mask

            step_outputs = model(
                input_ids=next_token.unsqueeze(-1),
                attention_mask=step_attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )

            token_hidden = select_layer_hidden(step_outputs.hidden_states, layer_index)[0, -1:]
            pieces.append(token_hidden.detach().to("cpu", dtype=torch.bfloat16))

            generated_token_id = int(next_token.item())
            generated_token_ids.append(generated_token_id)
            past_key_values = step_outputs.past_key_values
            if eos_token_id is not None and generated_token_id == eos_token_id:
                break

            next_token = greedy_next_token(step_outputs.logits)

        generated_text = tokenizer.decode(generated_token_ids, skip_special_tokens=True).strip()
        return torch.cat(pieces, dim=0), generated_text


def flush_buffer(
    buffer: Dict[str, torch.Tensor],
    metadata: Dict[str, Dict[str, Any]],
    output_dir: Path,
    shard_index: int,
) -> int:
    if not buffer:
        return shard_index

    filename = f"activations_{shard_index:05d}.safetensors"
    save_path = output_dir / filename
    log_info(f"Flushing {len(buffer)} samples to {save_path}")
    save_file(buffer, str(save_path))

    for sample_key in buffer:
        metadata[sample_key]["file"] = filename

    buffer.clear()
    return shard_index + 1


def save_metadata(metadata: Dict[str, Dict[str, Any]], output_dir: Path) -> None:
    metadata_path = output_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def main() -> None:
    config = merge_config(parse_args())
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_info(f"Output directory: {output_dir.resolve()}")
    log_info(f"Verbose logging: {is_verbose_logging_enabled()} ({VERBOSE_ENV_VAR})")

    log_info(f"[1/4] Loading model from: {config['model_path']}")
    print_sharding_diagnostics(config)
    model, tokenizer = load_local_model_and_tokenizer(config)
    print_model_diagnostics(model)
    log_info("[2/4] Running startup self-test")
    run_startup_self_test(
        model,
        tokenizer,
        prompt=config["startup_test_prompt"],
        max_new_tokens=config["startup_test_max_new_tokens"],
    )
    log_info(f"[3/4] Reading dataset from: {config['input_path']}")
    samples = load_valid_samples(config["input_path"], config["max_samples"])
    if not samples:
        log_info("No valid samples found. Exiting without writing activation files.")
        save_metadata({}, output_dir)
        return

    log_info(f"[4/4] Capturing activations for {len(samples)} samples")

    metadata: Dict[str, Dict[str, Any]] = {}
    buffer: Dict[str, torch.Tensor] = {}
    buffer_bytes = 0
    shard_index = 0

    for sample_index, sample in enumerate(samples):
        sample_key = f"sample_{sample_index}"
        log_info(
            f"[{sample_index + 1}/{len(samples)}] Processing {sample_key} "
            f"(original_sample_id={sample['sample_id']})"
        )
        activation, generated_text = capture_sample_activation(
            model=model,
            tokenizer=tokenizer,
            text=sample["text"],
            layer_index=config["layer"],
            max_seq_len=config["max_seq_len"],
            prompt_tail_len=config["prompt_tail_len"],
        )
        if is_verbose_logging_enabled():
            log_verbose(f"[{sample_index + 1}/{len(samples)}] Generated text:")
            log_verbose(generated_text)

        buffer[sample_key] = activation.contiguous()
        tensor_bytes = activation.numel() * activation.element_size()
        buffer_bytes += tensor_bytes

        metadata[sample_key] = {
            "length": int(activation.shape[0]),
            "file": None,
            "original_sample_id": sample["sample_id"],
        }
        log_info(
            f"[{sample_index + 1}/{len(samples)}] Captured shape={tuple(activation.shape)} "
            f"bytes={tensor_bytes} buffer_bytes={buffer_bytes}"
        )

        if buffer_bytes > config["buffer_max_bytes"]:
            shard_index = flush_buffer(buffer, metadata, output_dir, shard_index)
            buffer_bytes = 0
            save_metadata(metadata, output_dir)

    if buffer:
        shard_index = flush_buffer(buffer, metadata, output_dir, shard_index)
        buffer_bytes = 0

    save_metadata(metadata, output_dir)
    log_info(f"Finished. Wrote metadata to {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
