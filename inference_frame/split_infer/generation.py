from __future__ import annotations

from typing import Any

import torch

from .logging import get_logger
from .model_wrapper import SplitModelWrapper
from .inputs import to_device


logger = get_logger(__name__)


def _encode_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    max_input_tokens: int | None,
    truncation_side: str,
    add_special_tokens: bool = True,
) -> Any:
    old_truncation_side = getattr(tokenizer, "truncation_side", None)
    if max_input_tokens is not None:
        tokenizer.truncation_side = truncation_side
    try:
        return tokenizer(
            prompt,
            return_tensors="pt",
            truncation=max_input_tokens is not None,
            max_length=max_input_tokens,
            add_special_tokens=add_special_tokens,
        )
    finally:
        if old_truncation_side is not None:
            tokenizer.truncation_side = old_truncation_side


def _is_eos_token(next_token: torch.Tensor, eos_token_id: Any) -> bool:
    if eos_token_id is None:
        return False
    if isinstance(eos_token_id, (list, tuple, set)):
        eos_values = torch.tensor(list(eos_token_id), device=next_token.device, dtype=next_token.dtype)
        return bool(torch.isin(next_token, eos_values).all())
    return bool((next_token == eos_token_id).all())


def _step_extra_inputs(
    encoded: dict[str, Any],
    *,
    key_input_ids: torch.Tensor,
    original_seq_len: int,
) -> dict[str, Any]:
    extras = {}
    for key, value in encoded.items():
        if key in {"input_ids", "attention_mask"}:
            continue
        if torch.is_tensor(value) and value.ndim >= 2 and value.shape[-1] == original_seq_len:
            if key == "mm_token_type_ids":
                extras[key] = torch.zeros_like(key_input_ids)
            elif value.shape[-1] == key_input_ids.shape[-1]:
                extras[key] = value
            else:
                extras[key] = value[:, -key_input_ids.shape[-1] :]
        else:
            extras[key] = value
    return extras


def _prepare_encoded_inputs(
    encoded_inputs: dict[str, Any],
    *,
    device: torch.device,
    max_input_tokens: int | None,
    truncation_side: str,
) -> dict[str, Any]:
    encoded_inputs = to_device(encoded_inputs, device)
    if max_input_tokens is None:
        return encoded_inputs
    if truncation_side == "left":
        slc = slice(-max_input_tokens, None)
    else:
        slc = slice(0, max_input_tokens)
    truncated = {}
    for key, value in encoded_inputs.items():
        if torch.is_tensor(value) and value.ndim >= 2 and value.shape[-1] == encoded_inputs["input_ids"].shape[-1]:
            truncated[key] = value[..., slc]
        else:
            truncated[key] = value
    return truncated


@torch.no_grad()
def greedy_generate(
    wrapper: SplitModelWrapper,
    tokenizer: Any,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int = 64,
    max_input_tokens: int | None = None,
    max_total_tokens: int | None = None,
    use_cache: bool = True,
    truncation_side: str = "left",
    add_special_tokens: bool = True,
    encoded_inputs: dict[str, Any] | None = None,
    eos_token_id: Any = None,
    return_full_text: bool = True,
) -> str:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if max_input_tokens is not None and max_input_tokens <= 0:
        raise ValueError("max_input_tokens must be positive when provided")
    if max_total_tokens is not None and max_total_tokens <= 0:
        raise ValueError("max_total_tokens must be positive when provided")
    if truncation_side not in {"left", "right"}:
        raise ValueError("truncation_side must be 'left' or 'right'")

    if encoded_inputs is None:
        encoded = _encode_prompt(
            tokenizer,
            prompt,
            max_input_tokens=max_input_tokens,
            truncation_side=truncation_side,
            add_special_tokens=add_special_tokens,
        )
        encoded = to_device(encoded, device)
    else:
        encoded = _prepare_encoded_inputs(
            encoded_inputs,
            device=device,
            max_input_tokens=max_input_tokens,
            truncation_side=truncation_side,
        )
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")

    input_token_count = input_ids.shape[-1]
    if max_total_tokens is not None:
        max_new_tokens = min(max_new_tokens, max(0, max_total_tokens - input_token_count))
    logger.debug(
        "Encoded prompt with input_tokens=%d max_new_tokens=%d use_cache=%s",
        input_token_count,
        max_new_tokens,
        use_cache,
    )

    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id
    generated_ids = input_ids
    model_input_ids = input_ids
    past_key_values = None
    original_seq_len = input_ids.shape[-1]
    wrapper.reset_split_kwargs()

    for step_idx in range(max_new_tokens):
        model_inputs = {
            "input_ids": model_input_ids,
            "use_cache": use_cache,
            **_step_extra_inputs(encoded, key_input_ids=model_input_ids, original_seq_len=original_seq_len),
        }
        if attention_mask is not None:
            model_inputs["attention_mask"] = attention_mask
        if use_cache and past_key_values is not None:
            model_inputs["past_key_values"] = past_key_values

        outputs = wrapper.forward(**model_inputs)
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated_ids = torch.cat([generated_ids, next_token], dim=-1)
        logger.debug(
            "Generated step=%d next_token=%s total_tokens=%d",
            step_idx,
            next_token.flatten().tolist(),
            generated_ids.shape[-1],
        )

        if use_cache:
            past_key_values = getattr(outputs, "past_key_values", None)
            if past_key_values is None:
                raise RuntimeError("Model did not return past_key_values while use_cache=True")
            model_input_ids = next_token
        else:
            model_input_ids = generated_ids

        if attention_mask is not None:
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_token)], dim=-1)

        if _is_eos_token(next_token, eos_token_id):
            logger.debug("Stopping generation at step=%d because eos_token_id was produced", step_idx)
            break

    logger.info("Generation finished with total_tokens=%d", generated_ids.shape[-1])
    decoded_ids = generated_ids[0] if return_full_text else generated_ids[0, input_token_count:]
    return tokenizer.decode(decoded_ids, skip_special_tokens=True)
