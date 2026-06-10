from __future__ import annotations

from typing import Any, Sequence

import torch


def should_use_processor(config: Any) -> bool:
    return getattr(config, "model_type", None) == "gemma4" or bool(getattr(config, "processor_class", None))


def to_device(inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}


def normalize_text_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        normalized.append({"role": message["role"], "content": content})
    return normalized


def apply_chat_template(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> str:
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("Tokenizer does not support apply_chat_template")
    return tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **(chat_template_kwargs or {}),
    )


def build_chat_inputs(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    *,
    processor: Any | None,
    add_generation_prompt: bool,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    if processor is not None:
        prompt = processor.apply_chat_template(
            normalize_text_messages(messages),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **(chat_template_kwargs or {}),
        )
        return processor(text=prompt, return_tensors="pt")

    prompt = apply_chat_template(
        tokenizer,
        messages,
        add_generation_prompt=add_generation_prompt,
        chat_template_kwargs=chat_template_kwargs,
    )
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
