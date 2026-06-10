from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F

from .logging import get_logger
from .model_wrapper import SplitModelWrapper
from .inputs import apply_chat_template, to_device


logger = get_logger(__name__)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - fallback for minimal environments
    tqdm = None


@dataclass(frozen=True)
class PerplexityResult:
    loss: float
    ppl: float
    num_tokens: int
    num_windows: int


def _collect_corpus(texts: Iterable[str], *, max_samples: int | None) -> str:
    chunks = []
    for sample_idx, text in enumerate(texts):
        if max_samples is not None and sample_idx >= max_samples:
            break
        if text and text.strip():
            chunks.append(text)
    return "\n\n".join(chunks)


def _tokenize_text(tokenizer: Any, text: str, *, add_special_tokens: bool) -> torch.Tensor:
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=add_special_tokens)
    return encoded["input_ids"]


def _progress(iterable: Iterable[Any], *, total: int | None, desc: str, enabled: bool) -> Iterable[Any]:
    if not enabled or tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, disable=not sys.stderr.isatty())


def _validate_ppl_args(
    *,
    max_length: int,
    stride: int,
    max_samples: int | None,
    max_eval_tokens: int | None,
) -> None:
    if max_length <= 1:
        raise ValueError("max_length must be greater than 1")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if stride > max_length:
        raise ValueError("stride must be less than or equal to max_length")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive when provided")
    if max_eval_tokens is not None and max_eval_tokens <= 1:
        raise ValueError("max_eval_tokens must be greater than 1 when provided")


def _validate_chat_template_ppl_args(
    *,
    window_length: int,
    prefix_length: int,
    target_length: int,
    stride: int,
    max_data_length: int | None,
) -> None:
    if window_length <= 1:
        raise ValueError("window_length must be greater than 1")
    if prefix_length <= 0:
        raise ValueError("prefix_length must be positive")
    if target_length <= 0:
        raise ValueError("target_length must be positive")
    if prefix_length + target_length != window_length:
        raise ValueError("prefix_length + target_length must equal window_length")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if max_data_length is not None and max_data_length <= 1:
        raise ValueError("max_data_length must be greater than 1 when provided")


def _evaluate_labeled_sequence(
    wrapper: SplitModelWrapper,
    model_inputs: dict[str, Any],
    labels: torch.Tensor,
    *,
    device: torch.device,
    max_length: int,
    stride: int,
    start_window_idx: int = 0,
    tokenizer: Any | None = None,
    debug: bool = False,
    debug_tokens: int = 100,
    progress_desc: str | None = None,
    show_progress: bool = True,
) -> tuple[float, int, int]:
    model_inputs = to_device(model_inputs, device)
    input_ids = model_inputs["input_ids"]
    labels = labels.to(device)
    seq_len = input_ids.shape[-1]
    total_nll = 0.0
    total_target_tokens = 0
    num_windows = 0
    prev_end = 0
    debug_logged = False

    begin_iterable = range(0, seq_len, stride)
    progress_total = math.ceil(seq_len / stride)
    for begin in _progress(
        begin_iterable,
        total=progress_total,
        desc=progress_desc or "PPL windows",
        enabled=show_progress and progress_desc is not None,
    ):
        end = min(begin + max_length, seq_len)
        if end - begin <= 1:
            break

        window_input_ids = input_ids[:, begin:end]
        window_labels = labels[:, begin:end].clone()
        window_model_inputs = {}
        for key, value in model_inputs.items():
            if torch.is_tensor(value) and value.ndim >= 2 and value.shape[-1] == seq_len:
                window_model_inputs[key] = value[:, begin:end]
            else:
                window_model_inputs[key] = value
        already_seen = max(0, prev_end - begin)
        if already_seen > 0:
            window_labels[:, :already_seen] = -100

        window_model_inputs.setdefault("attention_mask", torch.ones_like(window_input_ids, device=device))
        outputs = wrapper.forward(
            **window_model_inputs,
            use_cache=False,
            labels=window_labels,
        )
        target_count = int((window_labels[:, 1:] != -100).sum().item())

        if target_count > 0:
            manual_loss_sum = None
            if getattr(outputs, "loss", None) is not None:
                total_nll += float(outputs.loss.item()) * target_count
                if debug:
                    shift_logits = outputs.logits[:, :-1, :].contiguous()
                    shift_labels = window_labels[:, 1:].contiguous()
                    manual_loss_sum = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
            else:
                shift_logits = outputs.logits[:, :-1, :].contiguous()
                shift_labels = window_labels[:, 1:].contiguous()
                manual_loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll += float(manual_loss_sum.item())
            total_target_tokens += target_count

            if debug and not debug_logged:
                _log_ppl_debug_window(
                    tokenizer,
                    window_input_ids,
                    window_labels,
                    outputs,
                    target_count=target_count,
                    manual_loss_sum=manual_loss_sum,
                    debug_tokens=debug_tokens,
                )
                debug_logged = True

        num_windows += 1
        logger.debug(
            "PPL window=%d begin=%d end=%d target_tokens=%d",
            start_window_idx + num_windows,
            begin,
            end,
            target_count,
        )

        prev_end = end
        if end == seq_len:
            break

    return total_nll, total_target_tokens, num_windows


def _safe_decode(
    tokenizer: Any,
    token_ids: torch.Tensor,
    *,
    skip_special_tokens: bool,
) -> str:
    if tokenizer is None or not hasattr(tokenizer, "decode"):
        return "<tokenizer.decode unavailable>"
    try:
        return tokenizer.decode(token_ids.detach().cpu().tolist(), skip_special_tokens=skip_special_tokens)
    except Exception as exc:  # pragma: no cover - diagnostic path
        return f"<decode failed: {exc}>"


def _log_ppl_debug_window(
    tokenizer: Any | None,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    outputs: Any,
    *,
    target_count: int,
    manual_loss_sum: torch.Tensor | None,
    debug_tokens: int,
) -> None:
    first_input = input_ids[0].detach().cpu()
    shifted_labels = labels[0, 1:].detach().cpu()
    target_ids = shifted_labels[shifted_labels != -100]
    model_loss = getattr(outputs, "loss", None)
    manual_loss = None
    if manual_loss_sum is not None:
        manual_loss = float(manual_loss_sum.item()) / target_count
    logger.warning("PPL debug input_ids[:20]=%s", first_input[:20].tolist())
    logger.warning(
        "PPL debug decoded_input[:%d]=%r",
        debug_tokens,
        _safe_decode(tokenizer, first_input[:debug_tokens], skip_special_tokens=False),
    )
    logger.warning("PPL debug target_ids[:20]=%s", target_ids[:20].tolist())
    logger.warning(
        "PPL debug decoded_targets[:%d]=%r",
        debug_tokens,
        _safe_decode(tokenizer, target_ids[:debug_tokens], skip_special_tokens=False),
    )
    logger.warning(
        "PPL debug target_count=%d model_loss=%s manual_loss=%s logits_shape=%s",
        target_count,
        None if model_loss is None else float(model_loss.item()),
        manual_loss,
        tuple(outputs.logits.shape),
    )


def _encode_chat_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    chat_template_kwargs: dict[str, Any] | None,
) -> dict[str, torch.Tensor]:
    prompt = apply_chat_template(
        tokenizer,
        messages,
        add_generation_prompt=add_generation_prompt,
        chat_template_kwargs=chat_template_kwargs,
    )
    return tokenizer(prompt, return_tensors="pt", add_special_tokens=False)


def _build_simple_chat_labeled_sequence(
    tokenizer: Any,
    prefix: str,
    continuation: str,
    *,
    chat_template_kwargs: dict[str, Any] | None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    prefix_messages = [{"role": "user", "content": prefix}]
    full_messages = [*prefix_messages, {"role": "assistant", "content": continuation}]
    empty_assistant_messages = [*prefix_messages, {"role": "assistant", "content": ""}]

    prefix_inputs = _encode_chat_template(
        tokenizer,
        prefix_messages,
        add_generation_prompt=True,
        chat_template_kwargs=chat_template_kwargs,
    )
    full_inputs = _encode_chat_template(
        tokenizer,
        full_messages,
        add_generation_prompt=False,
        chat_template_kwargs=chat_template_kwargs,
    )
    empty_inputs = _encode_chat_template(
        tokenizer,
        empty_assistant_messages,
        add_generation_prompt=False,
        chat_template_kwargs=chat_template_kwargs,
    )

    prefix_len = prefix_inputs["input_ids"].shape[-1]
    full_len = full_inputs["input_ids"].shape[-1]
    empty_len = empty_inputs["input_ids"].shape[-1]
    suffix_len = max(0, empty_len - prefix_len)
    target_start = prefix_len
    target_end = full_len - suffix_len

    labels = torch.full_like(full_inputs["input_ids"], -100)
    if target_end > target_start:
        labels[:, target_start:target_end] = full_inputs["input_ids"][:, target_start:target_end]
    return full_inputs, labels


def _iter_chat_template_text_windows(
    tokenizer: Any,
    corpus: str,
    *,
    window_length: int,
    prefix_length: int,
    target_length: int,
    stride: int,
    max_data_length: int | None,
    show_progress: bool = True,
) -> Iterable[tuple[str, str]]:
    corpus_ids = _tokenize_text(tokenizer, corpus, add_special_tokens=False)[0]
    if max_data_length is not None:
        corpus_ids = corpus_ids[:max_data_length]

    total_tokens = corpus_ids.shape[-1]
    if total_tokens < window_length:
        return

    begin_iterable = range(0, total_tokens - window_length + 1, stride)
    progress_total = math.floor((total_tokens - window_length) / stride) + 1
    for begin in _progress(
        begin_iterable,
        total=progress_total,
        desc="Chat-template PPL windows",
        enabled=show_progress,
    ):
        end = begin + window_length
        window_ids = corpus_ids[begin:end]
        prefix_ids = window_ids[:prefix_length]
        target_ids = window_ids[prefix_length : prefix_length + target_length]
        prefix = tokenizer.decode(prefix_ids, skip_special_tokens=True)
        continuation = tokenizer.decode(target_ids, skip_special_tokens=True)
        if prefix.strip() and continuation.strip():
            yield prefix, continuation


@torch.no_grad()
def evaluate_perplexity(
    wrapper: SplitModelWrapper,
    tokenizer: Any,
    texts: Iterable[str],
    *,
    device: torch.device,
    max_length: int,
    stride: int,
    max_samples: int | None = None,
    max_eval_tokens: int | None = None,
    debug: bool = False,
    debug_tokens: int = 100,
    show_progress: bool = True,
) -> PerplexityResult:
    _validate_ppl_args(
        max_length=max_length,
        stride=stride,
        max_samples=max_samples,
        max_eval_tokens=max_eval_tokens,
    )

    corpus = _collect_corpus(texts, max_samples=max_samples)
    if not corpus:
        raise ValueError("Cannot evaluate perplexity on an empty corpus")

    input_ids = _tokenize_text(tokenizer, corpus, add_special_tokens=True)
    if max_eval_tokens is not None:
        input_ids = input_ids[:, :max_eval_tokens]

    seq_len = input_ids.shape[-1]
    if seq_len <= 1:
        raise ValueError("Need at least two tokens to evaluate perplexity")

    logger.info(
        "Starting perplexity evaluation with tokens=%d max_length=%d stride=%d",
        seq_len,
        max_length,
        stride,
    )
    wrapper.reset_split_kwargs()

    labels = input_ids.clone()
    total_nll, total_target_tokens, num_windows = _evaluate_labeled_sequence(
        wrapper,
        {"input_ids": input_ids},
        labels,
        device=device,
        max_length=max_length,
        stride=stride,
        tokenizer=tokenizer,
        debug=debug,
        debug_tokens=debug_tokens,
        progress_desc="PPL windows",
        show_progress=show_progress,
    )

    if total_target_tokens == 0:
        raise ValueError("No target tokens were available for perplexity evaluation")

    loss = total_nll / total_target_tokens
    ppl = math.exp(loss)
    logger.info(
        "Perplexity evaluation finished loss=%.6f ppl=%.6f tokens=%d windows=%d",
        loss,
        ppl,
        total_target_tokens,
        num_windows,
    )
    return PerplexityResult(loss=loss, ppl=ppl, num_tokens=total_target_tokens, num_windows=num_windows)


@torch.no_grad()
def evaluate_chat_template_perplexity(
    wrapper: SplitModelWrapper,
    tokenizer: Any,
    texts: Iterable[str],
    *,
    device: torch.device,
    window_length: int,
    prefix_length: int,
    target_length: int,
    stride: int,
    max_data_length: int | None = None,
    max_samples: int | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    debug: bool = False,
    debug_tokens: int = 100,
    show_progress: bool = True,
) -> PerplexityResult:
    _validate_chat_template_ppl_args(
        window_length=window_length,
        prefix_length=prefix_length,
        target_length=target_length,
        stride=stride,
        max_data_length=max_data_length,
    )
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive when provided")

    corpus = _collect_corpus(texts, max_samples=max_samples)
    if not corpus:
        raise ValueError("Cannot evaluate chat-template perplexity on an empty corpus")

    logger.info(
        "Starting chat-template perplexity evaluation with window_length=%d prefix_length=%d "
        "target_length=%d stride=%d max_data_length=%s",
        window_length,
        prefix_length,
        target_length,
        stride,
        max_data_length,
    )
    wrapper.reset_split_kwargs()

    total_nll = 0.0
    total_target_tokens = 0
    num_windows = 0
    debug_logged = False

    for prefix, continuation in _iter_chat_template_text_windows(
        tokenizer,
        corpus,
        window_length=window_length,
        prefix_length=prefix_length,
        target_length=target_length,
        stride=stride,
        max_data_length=max_data_length,
        show_progress=show_progress,
    ):
        model_inputs, labels = _build_simple_chat_labeled_sequence(
            tokenizer,
            prefix,
            continuation,
            chat_template_kwargs=chat_template_kwargs,
        )
        seq_len = model_inputs["input_ids"].shape[-1]
        sample_nll, sample_tokens, sample_windows = _evaluate_labeled_sequence(
            wrapper,
            model_inputs,
            labels,
            device=device,
            max_length=seq_len,
            stride=seq_len,
            start_window_idx=num_windows,
            tokenizer=tokenizer,
            debug=debug and not debug_logged,
            debug_tokens=debug_tokens,
            show_progress=False,
        )
        total_nll += sample_nll
        total_target_tokens += sample_tokens
        num_windows += sample_windows
        debug_logged = debug_logged or sample_tokens > 0

    if total_target_tokens == 0:
        raise ValueError("No assistant target tokens were available for chat-template perplexity evaluation")

    loss = total_nll / total_target_tokens
    ppl = math.exp(loss)
    logger.info(
        "Chat-template perplexity evaluation finished loss=%.6f ppl=%.6f tokens=%d windows=%d",
        loss,
        ppl,
        total_target_tokens,
        num_windows,
    )
    return PerplexityResult(loss=loss, ppl=ppl, num_tokens=total_target_tokens, num_windows=num_windows)
