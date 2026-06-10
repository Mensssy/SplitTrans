from __future__ import annotations

import math
from typing import Any, Dict, Protocol, Tuple

import torch


PERTOKEN_INT8_SCALE_KEY = "_pertoken_int8_scale"
PERTOKEN_INT8_DTYPE_KEY = "_pertoken_int8_dtype"
PERTOKEN_INT4_SCALE_KEY = "_pertoken_int4_scale"
PERTOKEN_INT4_DTYPE_KEY = "_pertoken_int4_dtype"
GROUPED_SCALE_KEY = "_grouped_quant_scale"
GROUPED_DTYPE_KEY = "_grouped_quant_dtype"
GROUPED_GROUP_SIZE_KEY = "_grouped_quant_group_size"
MIXED_INT4_SCALE_KEY = "_mixed_int4_scale"
MIXED_INT4_DTYPE_KEY = "_mixed_int4_dtype"
MIXED_INT4_INDICES_KEY = "_mixed_int4_indices"
MIXED_INT4_VALUES_KEY = "_mixed_int4_values"
MIXED_INT4_KEEP_PERCENT_KEY = "_mixed_int4_keep_percent"
MIXED_INT4_GROUP_SIZE_KEY = "_mixed_int4_group_size"
DELTA_FIRST_ORIGINAL_KEY = "_delta_first_original"
DELTA_FIRST_DEQUANTIZED_KEY = "_delta_first_dequantized"
DELTA_AFFINE_SCALE_KEY = "_delta_affine_scale"
DELTA_AFFINE_BIAS_KEY = "_delta_affine_bias"
DELTA_FORWARD_STEP_KEY = "_delta_forward_step"
TEMPORAL_FIRST_PREV_INPUT_KEY = "_temporal_first_prev_input"
TEMPORAL_FIRST_PREV_OUTPUT_KEY = "_temporal_first_prev_output"
TEMPORAL_FIRST_CURRENT_INPUT_KEY = "_temporal_first_current_input"
TEMPORAL_SECOND_PREV_INPUT_KEY = "_temporal_second_prev_input"
TEMPORAL_SECOND_PREV_OUTPUT_KEY = "_temporal_second_prev_output"
TEMPORAL_SECOND_CURRENT_INPUT_KEY = "_temporal_second_current_input"


class ActivationPredictor(Protocol):
    def reset(self) -> None: ...

    def warmup(self, activation_history: torch.Tensor) -> None: ...

    def update(self, activation: torch.Tensor) -> None: ...

    def predict_like(self, reference: torch.Tensor) -> torch.Tensor: ...


def _validate_hidden_states(hidden_states: torch.Tensor) -> None:
    if not torch.is_tensor(hidden_states):
        raise TypeError("hidden_states must be a torch.Tensor")
    if not hidden_states.is_floating_point():
        raise TypeError("hidden_states must be a floating point tensor")


def _validate_group_size(group_size: int) -> None:
    if group_size <= 0:
        raise ValueError("group_size must be positive")


def _validate_keep_percent(keep_percent: float) -> None:
    if keep_percent < 0.0 or keep_percent > 100.0:
        raise ValueError("keep_percent must be between 0 and 100")


def _validate_mixed_group_size(group_size: int) -> None:
    if group_size != -1:
        _validate_group_size(group_size)


def _quantize_grouped(
    hidden_states: torch.Tensor,
    *,
    group_size: int,
    quant_max: int,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    _validate_hidden_states(hidden_states)
    _validate_group_size(group_size)
    hidden_dim = hidden_states.shape[-1]
    if hidden_dim % group_size != 0:
        raise ValueError(f"hidden dim {hidden_dim} must be divisible by group_size={group_size}")

    output_kwargs = dict(kwargs)
    original_dtype = hidden_states.dtype
    hidden_float = hidden_states.float()
    grouped = hidden_float.reshape(*hidden_float.shape[:-1], hidden_dim // group_size, group_size)
    absmax = grouped.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(absmax / float(quant_max), min=torch.finfo(torch.float32).eps)
    quantized = torch.round(grouped / scale).clamp(-quant_max, quant_max).to(torch.int8)

    output_kwargs[GROUPED_SCALE_KEY] = scale
    output_kwargs[GROUPED_DTYPE_KEY] = original_dtype
    output_kwargs[GROUPED_GROUP_SIZE_KEY] = group_size
    return quantized.reshape_as(hidden_states), output_kwargs


def _fit_affine_by_hidden(source: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    source = source.float()
    target = target.float()
    reduce_dims = tuple(range(target.ndim - 1))
    source_mean = source.mean(dim=reduce_dims, keepdim=True)
    target_mean = target.mean(dim=reduce_dims, keepdim=True)
    centered_source = source - source_mean
    centered_target = target - target_mean
    variance = centered_source.square().mean(dim=reduce_dims, keepdim=True)
    covariance = (centered_source * centered_target).mean(dim=reduce_dims, keepdim=True)
    affine_scale = covariance / torch.clamp(variance, min=torch.finfo(torch.float32).eps)
    affine_bias = target_mean - affine_scale * source_mean
    return affine_scale, affine_bias


def _apply_affine(hidden_states: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return hidden_states.float() * scale.to(device=hidden_states.device) + bias.to(device=hidden_states.device)


def _last_token(hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.ndim < 3:
        raise ValueError("expected hidden states with shape [batch, seq, hidden]")
    return hidden_states[:, -1:, :]


def _last_tokens(hidden_states: torch.Tensor, count: int) -> torch.Tensor:
    if hidden_states.ndim < 3:
        raise ValueError("expected hidden states with shape [batch, seq, hidden]")
    if count <= 0:
        raise ValueError("count must be positive")
    return hidden_states[:, -min(count, hidden_states.shape[1]) :, :]


def _dequantize_grouped(
    hidden_states: torch.Tensor,
    *,
    expected_group_size: int,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    if not torch.is_tensor(hidden_states):
        raise TypeError("hidden_states must be a torch.Tensor")
    if hidden_states.dtype != torch.int8:
        raise TypeError("hidden_states must be an int8 tensor")
    if GROUPED_SCALE_KEY not in kwargs:
        raise ValueError(f"missing required split kwarg: {GROUPED_SCALE_KEY}")

    output_kwargs = dict(kwargs)
    scale = output_kwargs.pop(GROUPED_SCALE_KEY)
    original_dtype = output_kwargs.pop(GROUPED_DTYPE_KEY, torch.float32)
    group_size = output_kwargs.pop(GROUPED_GROUP_SIZE_KEY, expected_group_size)
    if group_size != expected_group_size:
        raise ValueError(f"expected group_size={expected_group_size}, got {group_size}")
    hidden_dim = hidden_states.shape[-1]
    if hidden_dim % group_size != 0:
        raise ValueError(f"hidden dim {hidden_dim} must be divisible by group_size={group_size}")

    grouped = hidden_states.float().reshape(*hidden_states.shape[:-1], hidden_dim // group_size, group_size)
    dequantized = (grouped * scale).reshape_as(hidden_states)
    return dequantized.to(original_dtype), output_kwargs


def per_token_int8_quantize_send_fn(
    hidden_states: torch.Tensor,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Quantize hidden states to symmetric int8 per token.

    This function is intended to be used as a SplitPoint send_fn. For a
    `[batch, seq, hidden]` activation, each `[hidden]` vector gets its own scale.
    """
    _validate_hidden_states(hidden_states)

    output_kwargs = dict(kwargs)
    original_dtype = hidden_states.dtype
    hidden_float = hidden_states.float()
    absmax = hidden_float.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(absmax / 127.0, min=torch.finfo(torch.float32).eps)
    quantized = torch.round(hidden_float / scale).clamp(-127, 127).to(torch.int8)

    output_kwargs[PERTOKEN_INT8_SCALE_KEY] = scale
    output_kwargs[PERTOKEN_INT8_DTYPE_KEY] = original_dtype
    return quantized, output_kwargs


def per_token_int8_dequantize_recv_fn(
    hidden_states: torch.Tensor,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Dequantize per-token int8 hidden states produced by send_fn."""
    if not torch.is_tensor(hidden_states):
        raise TypeError("hidden_states must be a torch.Tensor")
    if hidden_states.dtype != torch.int8:
        raise TypeError("hidden_states must be an int8 tensor")
    if PERTOKEN_INT8_SCALE_KEY not in kwargs:
        raise ValueError(f"missing required split kwarg: {PERTOKEN_INT8_SCALE_KEY}")

    output_kwargs = dict(kwargs)
    scale = output_kwargs.pop(PERTOKEN_INT8_SCALE_KEY)
    original_dtype = output_kwargs.pop(PERTOKEN_INT8_DTYPE_KEY, torch.float32)
    dequantized = hidden_states.float() * scale
    return dequantized.to(original_dtype), output_kwargs


def per_token_int4_quantize_send_fn(
    hidden_states: torch.Tensor,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Quantize hidden states to symmetric int4 values per token.

    The quantized values are stored in a torch.int8 tensor with values in
    `[-7, 7]`. This keeps the SplitPoint API simple; it does not bit-pack two
    int4 values into one byte.
    """
    _validate_hidden_states(hidden_states)

    output_kwargs = dict(kwargs)
    original_dtype = hidden_states.dtype
    hidden_float = hidden_states.float()
    absmax = hidden_float.abs().amax(dim=-1, keepdim=True)
    scale = torch.clamp(absmax / 7.0, min=torch.finfo(torch.float32).eps)
    quantized = torch.round(hidden_float / scale).clamp(-7, 7).to(torch.int8)

    output_kwargs[PERTOKEN_INT4_SCALE_KEY] = scale
    output_kwargs[PERTOKEN_INT4_DTYPE_KEY] = original_dtype
    return quantized, output_kwargs


def per_token_int4_dequantize_recv_fn(
    hidden_states: torch.Tensor,
    **kwargs: Any,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Dequantize per-token int4 values produced by send_fn."""
    if not torch.is_tensor(hidden_states):
        raise TypeError("hidden_states must be a torch.Tensor")
    if hidden_states.dtype != torch.int8:
        raise TypeError("hidden_states must be an int8 tensor containing int4 values")
    if PERTOKEN_INT4_SCALE_KEY not in kwargs:
        raise ValueError(f"missing required split kwarg: {PERTOKEN_INT4_SCALE_KEY}")

    output_kwargs = dict(kwargs)
    scale = output_kwargs.pop(PERTOKEN_INT4_SCALE_KEY)
    original_dtype = output_kwargs.pop(PERTOKEN_INT4_DTYPE_KEY, torch.float32)
    dequantized = hidden_states.float() * scale
    return dequantized.to(original_dtype), output_kwargs


def make_grouped_int8_quantize_send_fn(group_size: int):
    """Create a send_fn for per-token grouped symmetric int8 quantization."""
    _validate_group_size(group_size)

    def grouped_int8_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        return _quantize_grouped(hidden_states, group_size=group_size, quant_max=127, **kwargs)

    grouped_int8_quantize_send_fn.__name__ = f"grouped_int8_quantize_send_fn_g{group_size}"
    return grouped_int8_quantize_send_fn


def make_grouped_int8_dequantize_recv_fn(group_size: int):
    """Create a recv_fn for per-token grouped symmetric int8 dequantization."""
    _validate_group_size(group_size)

    def grouped_int8_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        return _dequantize_grouped(hidden_states, expected_group_size=group_size, **kwargs)

    grouped_int8_dequantize_recv_fn.__name__ = f"grouped_int8_dequantize_recv_fn_g{group_size}"
    return grouped_int8_dequantize_recv_fn


def make_grouped_int4_quantize_send_fn(group_size: int):
    """Create a send_fn for per-token grouped symmetric int4 quantization.

    Quantized values are stored in torch.int8 with values in [-7, 7].
    """
    _validate_group_size(group_size)

    def grouped_int4_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        return _quantize_grouped(hidden_states, group_size=group_size, quant_max=7, **kwargs)

    grouped_int4_quantize_send_fn.__name__ = f"grouped_int4_quantize_send_fn_g{group_size}"
    return grouped_int4_quantize_send_fn


def make_grouped_int4_dequantize_recv_fn(group_size: int):
    """Create a recv_fn for per-token grouped symmetric int4 dequantization."""
    _validate_group_size(group_size)

    def grouped_int4_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        return _dequantize_grouped(hidden_states, expected_group_size=group_size, **kwargs)

    grouped_int4_dequantize_recv_fn.__name__ = f"grouped_int4_dequantize_recv_fn_g{group_size}"
    return grouped_int4_dequantize_recv_fn


def make_mixed_precision_int4_quantize_send_fn(keep_percent: float, group_size: int = -1):
    """Create a send_fn for per-token int4 plus original precision outliers.

    For each token vector, the largest `keep_percent` percent of hidden values
    by absolute value are stored in their original dtype and restored after
    dequantization. If `group_size` is -1, the remaining values use one int4
    scale per token; otherwise hidden values are quantized with one scale per
    token group along the hidden dimension.
    """
    _validate_keep_percent(keep_percent)
    _validate_mixed_group_size(group_size)

    def mixed_precision_int4_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        _validate_hidden_states(hidden_states)

        output_kwargs = dict(kwargs)
        original_dtype = hidden_states.dtype
        hidden_float = hidden_states.float()
        hidden_dim = hidden_states.shape[-1]
        if group_size == -1:
            absmax = hidden_float.abs().amax(dim=-1, keepdim=True)
            scale = torch.clamp(absmax / 7.0, min=torch.finfo(torch.float32).eps)
            quantized = torch.round(hidden_float / scale).clamp(-7, 7).to(torch.int8)
        else:
            if hidden_dim % group_size != 0:
                raise ValueError(f"hidden dim {hidden_dim} must be divisible by group_size={group_size}")
            grouped = hidden_float.reshape(*hidden_float.shape[:-1], hidden_dim // group_size, group_size)
            absmax = grouped.abs().amax(dim=-1, keepdim=True)
            scale = torch.clamp(absmax / 7.0, min=torch.finfo(torch.float32).eps)
            quantized = torch.round(grouped / scale).clamp(-7, 7).to(torch.int8).reshape_as(hidden_states)

        keep_count = min(hidden_dim, math.ceil(hidden_dim * keep_percent / 100.0))
        if keep_count > 0:
            indices = torch.topk(hidden_float.abs(), keep_count, dim=-1, largest=True, sorted=False).indices
            values = torch.gather(hidden_states, dim=-1, index=indices)
        else:
            indices = torch.empty(*hidden_states.shape[:-1], 0, dtype=torch.long, device=hidden_states.device)
            values = torch.empty(*hidden_states.shape[:-1], 0, dtype=original_dtype, device=hidden_states.device)

        output_kwargs[MIXED_INT4_SCALE_KEY] = scale
        output_kwargs[MIXED_INT4_DTYPE_KEY] = original_dtype
        output_kwargs[MIXED_INT4_INDICES_KEY] = indices
        output_kwargs[MIXED_INT4_VALUES_KEY] = values
        output_kwargs[MIXED_INT4_KEEP_PERCENT_KEY] = keep_percent
        output_kwargs[MIXED_INT4_GROUP_SIZE_KEY] = group_size
        return quantized, output_kwargs

    mixed_precision_int4_quantize_send_fn.__name__ = (
        f"mixed_precision_int4_quantize_send_fn_keep{keep_percent:g}_g{group_size}"
    )
    return mixed_precision_int4_quantize_send_fn


def make_mixed_precision_int4_dequantize_recv_fn(keep_percent: float, group_size: int = -1):
    """Create a recv_fn for mixed precision int4 activations."""
    _validate_keep_percent(keep_percent)
    _validate_mixed_group_size(group_size)

    def mixed_precision_int4_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        if not torch.is_tensor(hidden_states):
            raise TypeError("hidden_states must be a torch.Tensor")
        if hidden_states.dtype != torch.int8:
            raise TypeError("hidden_states must be an int8 tensor containing int4 values")
        if MIXED_INT4_SCALE_KEY not in kwargs:
            raise ValueError(f"missing required split kwarg: {MIXED_INT4_SCALE_KEY}")

        output_kwargs = dict(kwargs)
        scale = output_kwargs.pop(MIXED_INT4_SCALE_KEY)
        original_dtype = output_kwargs.pop(MIXED_INT4_DTYPE_KEY, torch.float32)
        indices = output_kwargs.pop(MIXED_INT4_INDICES_KEY)
        values = output_kwargs.pop(MIXED_INT4_VALUES_KEY)
        actual_keep_percent = output_kwargs.pop(MIXED_INT4_KEEP_PERCENT_KEY, keep_percent)
        actual_group_size = output_kwargs.pop(MIXED_INT4_GROUP_SIZE_KEY, group_size)
        if actual_keep_percent != keep_percent:
            raise ValueError(f"expected keep_percent={keep_percent}, got {actual_keep_percent}")
        if actual_group_size != group_size:
            raise ValueError(f"expected group_size={group_size}, got {actual_group_size}")

        if group_size == -1:
            dequantized = hidden_states.float() * scale
        else:
            hidden_dim = hidden_states.shape[-1]
            if hidden_dim % group_size != 0:
                raise ValueError(f"hidden dim {hidden_dim} must be divisible by group_size={group_size}")
            grouped = hidden_states.float().reshape(*hidden_states.shape[:-1], hidden_dim // group_size, group_size)
            dequantized = (grouped * scale).reshape_as(hidden_states)
        dequantized = dequantized.to(original_dtype)
        if indices.numel() > 0:
            dequantized.scatter_(dim=-1, index=indices, src=values.to(original_dtype))
        return dequantized, output_kwargs

    mixed_precision_int4_dequantize_recv_fn.__name__ = (
        f"mixed_precision_int4_dequantize_recv_fn_keep{keep_percent:g}_g{group_size}"
    )
    return mixed_precision_int4_dequantize_recv_fn


def make_delta_first_grouped_int8_quantize_send_fn(group_size: int = 128):
    """Create first-layer send_fn for delta experiments.

    It stores the original first-layer activation, then applies grouped int8
    quantization.
    """
    _validate_group_size(group_size)

    def delta_first_grouped_int8_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        output_kwargs = dict(kwargs)
        output_kwargs[DELTA_FIRST_ORIGINAL_KEY] = hidden_states
        return _quantize_grouped(hidden_states, group_size=group_size, quant_max=127, **output_kwargs)

    delta_first_grouped_int8_quantize_send_fn.__name__ = f"delta_first_grouped_int8_quantize_send_fn_g{group_size}"
    return delta_first_grouped_int8_quantize_send_fn


def make_delta_first_grouped_int8_dequantize_recv_fn(group_size: int = 128):
    """Create first-layer recv_fn for delta experiments.

    It dequantizes the first-layer activation and stores that dequantized value
    for the second split point to subtract.
    """
    _validate_group_size(group_size)

    def delta_first_grouped_int8_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        dequantized, output_kwargs = _dequantize_grouped(hidden_states, expected_group_size=group_size, **kwargs)
        output_kwargs[DELTA_FIRST_DEQUANTIZED_KEY] = dequantized
        return dequantized, output_kwargs

    delta_first_grouped_int8_dequantize_recv_fn.__name__ = f"delta_first_grouped_int8_dequantize_recv_fn_g{group_size}"
    return delta_first_grouped_int8_dequantize_recv_fn


def make_delta_second_grouped_int4_quantize_send_fn(group_size: int):
    """Create second-layer send_fn for delta experiments.

    It applies a per-hidden-dimension affine transform to the first split
    point's dequantized activation, subtracts that aligned activation, then
    applies grouped int4 quantization to the delta.
    """
    _validate_group_size(group_size)

    def delta_second_grouped_int4_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        if DELTA_FIRST_DEQUANTIZED_KEY not in kwargs:
            raise ValueError(f"missing required split kwarg: {DELTA_FIRST_DEQUANTIZED_KEY}")
        first_dequantized = kwargs[DELTA_FIRST_DEQUANTIZED_KEY]
        if first_dequantized.shape != hidden_states.shape:
            raise ValueError(
                "first dequantized activation shape must match second activation shape: "
                f"{tuple(first_dequantized.shape)} != {tuple(hidden_states.shape)}"
            )
        output_kwargs = dict(kwargs)
        source = first_dequantized.to(device=hidden_states.device)
        affine_scale, affine_bias = _fit_affine_by_hidden(source, hidden_states)
        aligned_first = _apply_affine(source, affine_scale, affine_bias)
        delta = hidden_states - aligned_first.to(dtype=hidden_states.dtype)
        output_kwargs[DELTA_AFFINE_SCALE_KEY] = affine_scale
        output_kwargs[DELTA_AFFINE_BIAS_KEY] = affine_bias
        return _quantize_grouped(delta, group_size=group_size, quant_max=7, **output_kwargs)

    delta_second_grouped_int4_quantize_send_fn.__name__ = f"delta_second_grouped_int4_quantize_send_fn_g{group_size}"
    return delta_second_grouped_int4_quantize_send_fn


def make_delta_second_grouped_int4_dequantize_recv_fn(group_size: int):
    """Create second-layer recv_fn for delta experiments.

    It dequantizes the delta and adds the affine-transformed first split
    point's original activation, then removes all delta state from shared
    split kwargs.
    """
    _validate_group_size(group_size)

    def delta_second_grouped_int4_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        if DELTA_FIRST_ORIGINAL_KEY not in kwargs:
            raise ValueError(f"missing required split kwarg: {DELTA_FIRST_ORIGINAL_KEY}")
        if DELTA_AFFINE_SCALE_KEY not in kwargs:
            raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_SCALE_KEY}")
        if DELTA_AFFINE_BIAS_KEY not in kwargs:
            raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_BIAS_KEY}")
        dequantized_delta, output_kwargs = _dequantize_grouped(hidden_states, expected_group_size=group_size, **kwargs)
        first_original = output_kwargs.pop(DELTA_FIRST_ORIGINAL_KEY)
        affine_scale = output_kwargs.pop(DELTA_AFFINE_SCALE_KEY)
        affine_bias = output_kwargs.pop(DELTA_AFFINE_BIAS_KEY)
        output_kwargs.pop(DELTA_FIRST_DEQUANTIZED_KEY, None)
        if first_original.shape != dequantized_delta.shape:
            raise ValueError(
                "first original activation shape must match dequantized delta shape: "
                f"{tuple(first_original.shape)} != {tuple(dequantized_delta.shape)}"
            )
        aligned_first_original = _apply_affine(
            first_original.to(device=dequantized_delta.device),
            affine_scale,
            affine_bias,
        )
        restored = dequantized_delta + aligned_first_original.to(dtype=dequantized_delta.dtype)
        return restored, output_kwargs

    delta_second_grouped_int4_dequantize_recv_fn.__name__ = f"delta_second_grouped_int4_dequantize_recv_fn_g{group_size}"
    return delta_second_grouped_int4_dequantize_recv_fn


def make_temporal_delta_first_grouped_int8_quantize_send_fn(
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
):
    """Create first-layer send_fn for F1 generation delta experiments.

    Prefill uses grouped int8 directly. Decode quantizes the temporal delta
    between the current first-layer activation and the previous first-layer
    input activation with grouped int4.
    """
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def temporal_delta_first_grouped_int8_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step == 0:
            output_kwargs = dict(kwargs)
            output_kwargs[DELTA_FIRST_ORIGINAL_KEY] = hidden_states
            return _quantize_grouped(hidden_states, group_size=prefill_group_size, quant_max=127, **output_kwargs)

        if TEMPORAL_FIRST_PREV_INPUT_KEY not in kwargs:
            raise ValueError(f"missing required split kwarg: {TEMPORAL_FIRST_PREV_INPUT_KEY}")
        prev_input = kwargs[TEMPORAL_FIRST_PREV_INPUT_KEY].to(device=hidden_states.device, dtype=hidden_states.dtype)
        if prev_input.shape != hidden_states.shape:
            raise ValueError(
                "previous first split input shape must match current activation shape: "
                f"{tuple(prev_input.shape)} != {tuple(hidden_states.shape)}"
            )
        output_kwargs = dict(kwargs)
        output_kwargs[TEMPORAL_FIRST_CURRENT_INPUT_KEY] = hidden_states
        delta = hidden_states - prev_input
        if decode_group_size == -1:
            return per_token_int4_quantize_send_fn(delta, **output_kwargs)
        return _quantize_grouped(delta, group_size=decode_group_size, quant_max=7, **output_kwargs)

    temporal_delta_first_grouped_int8_quantize_send_fn.__name__ = (
        f"temporal_delta_first_grouped_int8_quantize_send_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return temporal_delta_first_grouped_int8_quantize_send_fn


def make_temporal_delta_first_grouped_int8_dequantize_recv_fn(
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
):
    """Create first-layer recv_fn for F1 generation delta experiments."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def temporal_delta_first_grouped_int8_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step != 0 and decode_group_size == -1:
            dequantized, output_kwargs = per_token_int4_dequantize_recv_fn(hidden_states, **kwargs)
        else:
            expected_group_size = prefill_group_size if step == 0 else decode_group_size
            dequantized, output_kwargs = _dequantize_grouped(
                hidden_states,
                expected_group_size=expected_group_size,
                **kwargs,
            )
        if step == 0:
            output_kwargs[DELTA_FIRST_DEQUANTIZED_KEY] = dequantized
            output_kwargs[TEMPORAL_FIRST_PREV_INPUT_KEY] = _last_token(output_kwargs[DELTA_FIRST_ORIGINAL_KEY])
            output_kwargs[TEMPORAL_FIRST_PREV_OUTPUT_KEY] = _last_token(dequantized)
            return dequantized, output_kwargs

        if TEMPORAL_FIRST_PREV_OUTPUT_KEY not in output_kwargs:
            raise ValueError(f"missing required split kwarg: {TEMPORAL_FIRST_PREV_OUTPUT_KEY}")
        if TEMPORAL_FIRST_CURRENT_INPUT_KEY not in output_kwargs:
            raise ValueError(f"missing required split kwarg: {TEMPORAL_FIRST_CURRENT_INPUT_KEY}")
        prev_output = output_kwargs[TEMPORAL_FIRST_PREV_OUTPUT_KEY].to(
            device=dequantized.device,
            dtype=dequantized.dtype,
        )
        restored = dequantized + prev_output
        current_input = output_kwargs.pop(TEMPORAL_FIRST_CURRENT_INPUT_KEY)
        output_kwargs[TEMPORAL_FIRST_PREV_INPUT_KEY] = current_input
        output_kwargs[TEMPORAL_FIRST_PREV_OUTPUT_KEY] = restored
        return restored, output_kwargs

    temporal_delta_first_grouped_int8_dequantize_recv_fn.__name__ = (
        f"temporal_delta_first_grouped_int8_dequantize_recv_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return temporal_delta_first_grouped_int8_dequantize_recv_fn


def make_temporal_delta_second_grouped_int4_quantize_send_fn(
    prefill_group_size: int,
    decode_group_size: int,
):
    """Create second-layer send_fn for F1 generation delta experiments.

    Prefill uses affine delta against the first split point's dequantized
    activation. Decode quantizes the temporal delta between current and
    previous second-layer input activations.
    """
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def temporal_delta_second_grouped_int4_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        output_kwargs = dict(kwargs)
        if step == 0:
            if DELTA_FIRST_DEQUANTIZED_KEY not in kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_DEQUANTIZED_KEY}")
            first_dequantized = kwargs[DELTA_FIRST_DEQUANTIZED_KEY]
            if first_dequantized.shape != hidden_states.shape:
                raise ValueError(
                    "first dequantized activation shape must match second activation shape: "
                    f"{tuple(first_dequantized.shape)} != {tuple(hidden_states.shape)}"
                )
            affine_scale, affine_bias = _fit_affine_by_hidden(first_dequantized.to(device=hidden_states.device), hidden_states)
            aligned_first = _apply_affine(first_dequantized.to(device=hidden_states.device), affine_scale, affine_bias)
            delta = hidden_states - aligned_first.to(dtype=hidden_states.dtype)
            output_kwargs[DELTA_AFFINE_SCALE_KEY] = affine_scale
            output_kwargs[DELTA_AFFINE_BIAS_KEY] = affine_bias
            output_kwargs[TEMPORAL_SECOND_CURRENT_INPUT_KEY] = _last_token(hidden_states)
            return _quantize_grouped(delta, group_size=prefill_group_size, quant_max=7, **output_kwargs)

        if TEMPORAL_SECOND_PREV_INPUT_KEY not in kwargs:
            raise ValueError(f"missing required split kwarg: {TEMPORAL_SECOND_PREV_INPUT_KEY}")
        prev_input = kwargs[TEMPORAL_SECOND_PREV_INPUT_KEY].to(device=hidden_states.device, dtype=hidden_states.dtype)
        if prev_input.shape != hidden_states.shape:
            raise ValueError(
                "previous second split input shape must match current activation shape: "
                f"{tuple(prev_input.shape)} != {tuple(hidden_states.shape)}"
        )
        output_kwargs[TEMPORAL_SECOND_CURRENT_INPUT_KEY] = hidden_states
        delta = hidden_states - prev_input
        if decode_group_size == -1:
            return per_token_int4_quantize_send_fn(delta, **output_kwargs)
        return _quantize_grouped(delta, group_size=decode_group_size, quant_max=7, **output_kwargs)

    temporal_delta_second_grouped_int4_quantize_send_fn.__name__ = (
        f"temporal_delta_second_grouped_int4_quantize_send_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return temporal_delta_second_grouped_int4_quantize_send_fn


def make_temporal_delta_second_grouped_int4_dequantize_recv_fn(
    prefill_group_size: int,
    decode_group_size: int,
):
    """Create second-layer recv_fn for F1 generation delta experiments."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def temporal_delta_second_grouped_int4_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step != 0 and decode_group_size == -1:
            dequantized_delta, output_kwargs = per_token_int4_dequantize_recv_fn(hidden_states, **kwargs)
        else:
            expected_group_size = prefill_group_size if step == 0 else decode_group_size
            dequantized_delta, output_kwargs = _dequantize_grouped(
                hidden_states,
                expected_group_size=expected_group_size,
                **kwargs,
            )
        if step == 0:
            if DELTA_FIRST_ORIGINAL_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_ORIGINAL_KEY}")
            if DELTA_AFFINE_SCALE_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_SCALE_KEY}")
            if DELTA_AFFINE_BIAS_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_BIAS_KEY}")
            first_original = output_kwargs.pop(DELTA_FIRST_ORIGINAL_KEY)
            affine_scale = output_kwargs.pop(DELTA_AFFINE_SCALE_KEY)
            affine_bias = output_kwargs.pop(DELTA_AFFINE_BIAS_KEY)
            output_kwargs.pop(DELTA_FIRST_DEQUANTIZED_KEY, None)
            aligned_first_original = _apply_affine(
                first_original.to(device=dequantized_delta.device),
                affine_scale,
                affine_bias,
            )
            restored = dequantized_delta + aligned_first_original.to(dtype=dequantized_delta.dtype)
            current_input = output_kwargs.pop(TEMPORAL_SECOND_CURRENT_INPUT_KEY)
            output_kwargs[TEMPORAL_SECOND_PREV_INPUT_KEY] = current_input
            output_kwargs[TEMPORAL_SECOND_PREV_OUTPUT_KEY] = _last_token(restored)
            output_kwargs[DELTA_FORWARD_STEP_KEY] = 1
            return restored, output_kwargs

        if TEMPORAL_SECOND_PREV_OUTPUT_KEY not in output_kwargs:
            raise ValueError(f"missing required split kwarg: {TEMPORAL_SECOND_PREV_OUTPUT_KEY}")
        if TEMPORAL_SECOND_CURRENT_INPUT_KEY not in output_kwargs:
            raise ValueError(f"missing required split kwarg: {TEMPORAL_SECOND_CURRENT_INPUT_KEY}")
        prev_output = output_kwargs[TEMPORAL_SECOND_PREV_OUTPUT_KEY].to(
            device=dequantized_delta.device,
            dtype=dequantized_delta.dtype,
        )
        restored = dequantized_delta + prev_output
        current_input = output_kwargs.pop(TEMPORAL_SECOND_CURRENT_INPUT_KEY)
        output_kwargs[TEMPORAL_SECOND_PREV_INPUT_KEY] = current_input
        output_kwargs[TEMPORAL_SECOND_PREV_OUTPUT_KEY] = restored
        output_kwargs[DELTA_FORWARD_STEP_KEY] = step + 1
        return restored, output_kwargs

    temporal_delta_second_grouped_int4_dequantize_recv_fn.__name__ = (
        f"temporal_delta_second_grouped_int4_dequantize_recv_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return temporal_delta_second_grouped_int4_dequantize_recv_fn


def make_predictor_temporal_delta_first_grouped_int8_quantize_send_fn(
    predictor: ActivationPredictor,
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
    warmup_tokens: int = 24,
):
    """Create first-layer send_fn using a predictor-based decode delta."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)
    if warmup_tokens <= 0:
        raise ValueError("warmup_tokens must be positive")

    def predictor_temporal_delta_first_grouped_int8_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step == 0:
            predictor.reset()
            output_kwargs = dict(kwargs)
            output_kwargs[DELTA_FIRST_ORIGINAL_KEY] = hidden_states
            return _quantize_grouped(hidden_states, group_size=prefill_group_size, quant_max=127, **output_kwargs)

        output_kwargs = dict(kwargs)
        predicted = predictor.predict_like(hidden_states)
        delta = hidden_states - predicted.to(dtype=hidden_states.dtype)
        if decode_group_size == -1:
            return per_token_int4_quantize_send_fn(delta, **output_kwargs)
        return _quantize_grouped(delta, group_size=decode_group_size, quant_max=7, **output_kwargs)

    predictor_temporal_delta_first_grouped_int8_quantize_send_fn.__name__ = (
        "predictor_temporal_delta_first_grouped_int8_quantize_send_fn_"
        f"prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return predictor_temporal_delta_first_grouped_int8_quantize_send_fn


def make_predictor_temporal_delta_first_grouped_int8_dequantize_recv_fn(
    predictor: ActivationPredictor,
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
    warmup_tokens: int = 24,
):
    """Create first-layer recv_fn using a predictor-based decode delta."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)
    if warmup_tokens <= 0:
        raise ValueError("warmup_tokens must be positive")

    def predictor_temporal_delta_first_grouped_int8_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step != 0 and decode_group_size == -1:
            dequantized_delta, output_kwargs = per_token_int4_dequantize_recv_fn(hidden_states, **kwargs)
        else:
            expected_group_size = prefill_group_size if step == 0 else decode_group_size
            dequantized_delta, output_kwargs = _dequantize_grouped(
                hidden_states,
                expected_group_size=expected_group_size,
                **kwargs,
            )

        if step == 0:
            output_kwargs[DELTA_FIRST_DEQUANTIZED_KEY] = dequantized_delta
            predictor.warmup(_last_tokens(dequantized_delta, warmup_tokens))
            output_kwargs[TEMPORAL_FIRST_PREV_OUTPUT_KEY] = _last_token(dequantized_delta)
            return dequantized_delta, output_kwargs

        predicted = predictor.predict_like(dequantized_delta)
        restored = dequantized_delta + predicted.to(dtype=dequantized_delta.dtype)
        predictor.update(restored)
        output_kwargs[TEMPORAL_FIRST_PREV_OUTPUT_KEY] = restored
        return restored, output_kwargs

    predictor_temporal_delta_first_grouped_int8_dequantize_recv_fn.__name__ = (
        "predictor_temporal_delta_first_grouped_int8_dequantize_recv_fn_"
        f"prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return predictor_temporal_delta_first_grouped_int8_dequantize_recv_fn


def make_predictor_temporal_delta_second_grouped_int4_quantize_send_fn(
    predictor: ActivationPredictor,
    prefill_group_size: int,
    decode_group_size: int,
    warmup_tokens: int = 24,
):
    """Create second-layer send_fn using affine prefill delta and predictor decode delta."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)
    if warmup_tokens <= 0:
        raise ValueError("warmup_tokens must be positive")

    def predictor_temporal_delta_second_grouped_int4_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        output_kwargs = dict(kwargs)
        if step == 0:
            predictor.reset()
            if DELTA_FIRST_DEQUANTIZED_KEY not in kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_DEQUANTIZED_KEY}")
            first_dequantized = kwargs[DELTA_FIRST_DEQUANTIZED_KEY]
            if first_dequantized.shape != hidden_states.shape:
                raise ValueError(
                    "first dequantized activation shape must match second activation shape: "
                    f"{tuple(first_dequantized.shape)} != {tuple(hidden_states.shape)}"
                )
            affine_scale, affine_bias = _fit_affine_by_hidden(
                first_dequantized.to(device=hidden_states.device),
                hidden_states,
            )
            aligned_first = _apply_affine(first_dequantized.to(device=hidden_states.device), affine_scale, affine_bias)
            delta = hidden_states - aligned_first.to(dtype=hidden_states.dtype)
            output_kwargs[DELTA_AFFINE_SCALE_KEY] = affine_scale
            output_kwargs[DELTA_AFFINE_BIAS_KEY] = affine_bias
            return _quantize_grouped(delta, group_size=prefill_group_size, quant_max=7, **output_kwargs)

        predicted = predictor.predict_like(hidden_states)
        delta = hidden_states - predicted.to(dtype=hidden_states.dtype)
        if decode_group_size == -1:
            return per_token_int4_quantize_send_fn(delta, **output_kwargs)
        return _quantize_grouped(delta, group_size=decode_group_size, quant_max=7, **output_kwargs)

    predictor_temporal_delta_second_grouped_int4_quantize_send_fn.__name__ = (
        "predictor_temporal_delta_second_grouped_int4_quantize_send_fn_"
        f"prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return predictor_temporal_delta_second_grouped_int4_quantize_send_fn


def make_predictor_temporal_delta_second_grouped_int4_dequantize_recv_fn(
    predictor: ActivationPredictor,
    prefill_group_size: int,
    decode_group_size: int,
    warmup_tokens: int = 24,
):
    """Create second-layer recv_fn using affine prefill delta and predictor decode delta."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)
    if warmup_tokens <= 0:
        raise ValueError("warmup_tokens must be positive")

    def predictor_temporal_delta_second_grouped_int4_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step != 0 and decode_group_size == -1:
            dequantized_delta, output_kwargs = per_token_int4_dequantize_recv_fn(hidden_states, **kwargs)
        else:
            expected_group_size = prefill_group_size if step == 0 else decode_group_size
            dequantized_delta, output_kwargs = _dequantize_grouped(
                hidden_states,
                expected_group_size=expected_group_size,
                **kwargs,
            )

        if step == 0:
            if DELTA_FIRST_ORIGINAL_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_ORIGINAL_KEY}")
            if DELTA_AFFINE_SCALE_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_SCALE_KEY}")
            if DELTA_AFFINE_BIAS_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_BIAS_KEY}")
            first_original = output_kwargs.pop(DELTA_FIRST_ORIGINAL_KEY)
            affine_scale = output_kwargs.pop(DELTA_AFFINE_SCALE_KEY)
            affine_bias = output_kwargs.pop(DELTA_AFFINE_BIAS_KEY)
            output_kwargs.pop(DELTA_FIRST_DEQUANTIZED_KEY, None)
            aligned_first_original = _apply_affine(
                first_original.to(device=dequantized_delta.device),
                affine_scale,
                affine_bias,
            )
            restored = dequantized_delta + aligned_first_original.to(dtype=dequantized_delta.dtype)
            predictor.warmup(_last_tokens(restored, warmup_tokens))
            output_kwargs[TEMPORAL_SECOND_PREV_OUTPUT_KEY] = _last_token(restored)
            output_kwargs[DELTA_FORWARD_STEP_KEY] = 1
            return restored, output_kwargs

        predicted = predictor.predict_like(dequantized_delta)
        restored = dequantized_delta + predicted.to(dtype=dequantized_delta.dtype)
        predictor.update(restored)
        output_kwargs[TEMPORAL_SECOND_PREV_OUTPUT_KEY] = restored
        output_kwargs[DELTA_FORWARD_STEP_KEY] = step + 1
        return restored, output_kwargs

    predictor_temporal_delta_second_grouped_int4_dequantize_recv_fn.__name__ = (
        "predictor_temporal_delta_second_grouped_int4_dequantize_recv_fn_"
        f"prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return predictor_temporal_delta_second_grouped_int4_dequantize_recv_fn


def make_prefill_delta_decode_int4_first_quantize_send_fn(
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
):
    """Create first-layer send_fn for prefill-delta/decode-int4 generation.

    Prefill uses grouped int8 and stores the original first-layer activation
    for the second split point's affine delta. Decode directly applies grouped
    int4 quantization to the current first-layer activation.
    """
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def prefill_delta_decode_int4_first_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        output_kwargs = dict(kwargs)
        if step == 0:
            output_kwargs[DELTA_FIRST_ORIGINAL_KEY] = hidden_states
            return _quantize_grouped(hidden_states, group_size=prefill_group_size, quant_max=127, **output_kwargs)
        if decode_group_size == -1:
            return per_token_int4_quantize_send_fn(hidden_states, **output_kwargs)
        return _quantize_grouped(hidden_states, group_size=decode_group_size, quant_max=7, **output_kwargs)

    prefill_delta_decode_int4_first_quantize_send_fn.__name__ = (
        f"prefill_delta_decode_int4_first_quantize_send_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return prefill_delta_decode_int4_first_quantize_send_fn


def make_prefill_delta_decode_int4_first_dequantize_recv_fn(
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
):
    """Create first-layer recv_fn for prefill-delta/decode-int4 generation."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def prefill_delta_decode_int4_first_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step != 0 and decode_group_size == -1:
            return per_token_int4_dequantize_recv_fn(hidden_states, **kwargs)
        expected_group_size = prefill_group_size if step == 0 else decode_group_size
        dequantized, output_kwargs = _dequantize_grouped(
            hidden_states,
            expected_group_size=expected_group_size,
            **kwargs,
        )
        if step == 0:
            output_kwargs[DELTA_FIRST_DEQUANTIZED_KEY] = dequantized
        return dequantized, output_kwargs

    prefill_delta_decode_int4_first_dequantize_recv_fn.__name__ = (
        f"prefill_delta_decode_int4_first_dequantize_recv_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return prefill_delta_decode_int4_first_dequantize_recv_fn


def make_prefill_delta_decode_int4_second_quantize_send_fn(
    prefill_group_size: int,
    decode_group_size: int,
):
    """Create second-layer send_fn for prefill-delta/decode-int4 generation.

    Prefill uses affine delta against the first split point's dequantized
    activation. Decode directly applies grouped int4 quantization to the
    current second-layer activation.
    """
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def prefill_delta_decode_int4_second_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        output_kwargs = dict(kwargs)
        if step == 0:
            if DELTA_FIRST_DEQUANTIZED_KEY not in kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_DEQUANTIZED_KEY}")
            first_dequantized = kwargs[DELTA_FIRST_DEQUANTIZED_KEY]
            if first_dequantized.shape != hidden_states.shape:
                raise ValueError(
                    "first dequantized activation shape must match second activation shape: "
                    f"{tuple(first_dequantized.shape)} != {tuple(hidden_states.shape)}"
                )
            affine_scale, affine_bias = _fit_affine_by_hidden(
                first_dequantized.to(device=hidden_states.device),
                hidden_states,
            )
            aligned_first = _apply_affine(first_dequantized.to(device=hidden_states.device), affine_scale, affine_bias)
            delta = hidden_states - aligned_first.to(dtype=hidden_states.dtype)
            output_kwargs[DELTA_AFFINE_SCALE_KEY] = affine_scale
            output_kwargs[DELTA_AFFINE_BIAS_KEY] = affine_bias
            return _quantize_grouped(delta, group_size=prefill_group_size, quant_max=7, **output_kwargs)
        if decode_group_size == -1:
            return per_token_int4_quantize_send_fn(hidden_states, **output_kwargs)
        return _quantize_grouped(hidden_states, group_size=decode_group_size, quant_max=7, **output_kwargs)

    prefill_delta_decode_int4_second_quantize_send_fn.__name__ = (
        f"prefill_delta_decode_int4_second_quantize_send_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return prefill_delta_decode_int4_second_quantize_send_fn


def make_prefill_delta_decode_int4_second_dequantize_recv_fn(
    prefill_group_size: int,
    decode_group_size: int,
):
    """Create second-layer recv_fn for prefill-delta/decode-int4 generation."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def prefill_delta_decode_int4_second_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step != 0 and decode_group_size == -1:
            dequantized, output_kwargs = per_token_int4_dequantize_recv_fn(hidden_states, **kwargs)
            output_kwargs[DELTA_FORWARD_STEP_KEY] = step + 1
            return dequantized, output_kwargs
        expected_group_size = prefill_group_size if step == 0 else decode_group_size
        dequantized, output_kwargs = _dequantize_grouped(
            hidden_states,
            expected_group_size=expected_group_size,
            **kwargs,
        )
        if step == 0:
            if DELTA_FIRST_ORIGINAL_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_ORIGINAL_KEY}")
            if DELTA_AFFINE_SCALE_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_SCALE_KEY}")
            if DELTA_AFFINE_BIAS_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_BIAS_KEY}")
            first_original = output_kwargs.pop(DELTA_FIRST_ORIGINAL_KEY)
            affine_scale = output_kwargs.pop(DELTA_AFFINE_SCALE_KEY)
            affine_bias = output_kwargs.pop(DELTA_AFFINE_BIAS_KEY)
            output_kwargs.pop(DELTA_FIRST_DEQUANTIZED_KEY, None)
            aligned_first_original = _apply_affine(
                first_original.to(device=dequantized.device),
                affine_scale,
                affine_bias,
            )
            restored = dequantized + aligned_first_original.to(dtype=dequantized.dtype)
            output_kwargs[DELTA_FORWARD_STEP_KEY] = 1
            return restored, output_kwargs

        output_kwargs[DELTA_FORWARD_STEP_KEY] = step + 1
        return dequantized, output_kwargs

    prefill_delta_decode_int4_second_dequantize_recv_fn.__name__ = (
        f"prefill_delta_decode_int4_second_dequantize_recv_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return prefill_delta_decode_int4_second_dequantize_recv_fn


def make_prefill_delta_decode_int8_first_quantize_send_fn(
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
):
    """Create first-layer send_fn for prefill-delta/decode-int8 generation.

    Prefill uses grouped int8 and stores the original first-layer activation
    for the second split point's affine delta. Decode directly applies int8
    quantization to the current first-layer activation. A decode_group_size of
    -1 means per-token int8 quantization.
    """
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def prefill_delta_decode_int8_first_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        output_kwargs = dict(kwargs)
        if step == 0:
            output_kwargs[DELTA_FIRST_ORIGINAL_KEY] = hidden_states
            return _quantize_grouped(hidden_states, group_size=prefill_group_size, quant_max=127, **output_kwargs)
        if decode_group_size == -1:
            return per_token_int8_quantize_send_fn(hidden_states, **output_kwargs)
        return _quantize_grouped(hidden_states, group_size=decode_group_size, quant_max=127, **output_kwargs)

    prefill_delta_decode_int8_first_quantize_send_fn.__name__ = (
        f"prefill_delta_decode_int8_first_quantize_send_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return prefill_delta_decode_int8_first_quantize_send_fn


def make_prefill_delta_decode_int8_first_dequantize_recv_fn(
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
):
    """Create first-layer recv_fn for prefill-delta/decode-int8 generation."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def prefill_delta_decode_int8_first_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step != 0 and decode_group_size == -1:
            return per_token_int8_dequantize_recv_fn(hidden_states, **kwargs)
        expected_group_size = prefill_group_size if step == 0 else decode_group_size
        dequantized, output_kwargs = _dequantize_grouped(
            hidden_states,
            expected_group_size=expected_group_size,
            **kwargs,
        )
        if step == 0:
            output_kwargs[DELTA_FIRST_DEQUANTIZED_KEY] = dequantized
        return dequantized, output_kwargs

    prefill_delta_decode_int8_first_dequantize_recv_fn.__name__ = (
        f"prefill_delta_decode_int8_first_dequantize_recv_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return prefill_delta_decode_int8_first_dequantize_recv_fn


def make_prefill_delta_decode_int8_second_quantize_send_fn(
    prefill_group_size: int,
    decode_group_size: int,
):
    """Create second-layer send_fn for prefill-delta/decode-int8 generation.

    Prefill uses affine delta grouped int4 against the first split point's
    dequantized activation. Decode directly applies int8 quantization to the
    current second-layer activation. A decode_group_size of -1 means per-token
    int8 quantization.
    """
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def prefill_delta_decode_int8_second_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        output_kwargs = dict(kwargs)
        if step == 0:
            if DELTA_FIRST_DEQUANTIZED_KEY not in kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_DEQUANTIZED_KEY}")
            first_dequantized = kwargs[DELTA_FIRST_DEQUANTIZED_KEY]
            if first_dequantized.shape != hidden_states.shape:
                raise ValueError(
                    "first dequantized activation shape must match second activation shape: "
                    f"{tuple(first_dequantized.shape)} != {tuple(hidden_states.shape)}"
                )
            affine_scale, affine_bias = _fit_affine_by_hidden(
                first_dequantized.to(device=hidden_states.device),
                hidden_states,
            )
            aligned_first = _apply_affine(first_dequantized.to(device=hidden_states.device), affine_scale, affine_bias)
            delta = hidden_states - aligned_first.to(dtype=hidden_states.dtype)
            output_kwargs[DELTA_AFFINE_SCALE_KEY] = affine_scale
            output_kwargs[DELTA_AFFINE_BIAS_KEY] = affine_bias
            return _quantize_grouped(delta, group_size=prefill_group_size, quant_max=7, **output_kwargs)
        if decode_group_size == -1:
            return per_token_int8_quantize_send_fn(hidden_states, **output_kwargs)
        return _quantize_grouped(hidden_states, group_size=decode_group_size, quant_max=127, **output_kwargs)

    prefill_delta_decode_int8_second_quantize_send_fn.__name__ = (
        f"prefill_delta_decode_int8_second_quantize_send_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return prefill_delta_decode_int8_second_quantize_send_fn


def make_prefill_delta_decode_int8_second_dequantize_recv_fn(
    prefill_group_size: int,
    decode_group_size: int,
):
    """Create second-layer recv_fn for prefill-delta/decode-int8 generation."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)

    def prefill_delta_decode_int8_second_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step != 0 and decode_group_size == -1:
            dequantized, output_kwargs = per_token_int8_dequantize_recv_fn(hidden_states, **kwargs)
            output_kwargs[DELTA_FORWARD_STEP_KEY] = step + 1
            return dequantized, output_kwargs
        expected_group_size = prefill_group_size if step == 0 else decode_group_size
        dequantized, output_kwargs = _dequantize_grouped(
            hidden_states,
            expected_group_size=expected_group_size,
            **kwargs,
        )
        if step == 0:
            if DELTA_FIRST_ORIGINAL_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_ORIGINAL_KEY}")
            if DELTA_AFFINE_SCALE_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_SCALE_KEY}")
            if DELTA_AFFINE_BIAS_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_BIAS_KEY}")
            first_original = output_kwargs.pop(DELTA_FIRST_ORIGINAL_KEY)
            affine_scale = output_kwargs.pop(DELTA_AFFINE_SCALE_KEY)
            affine_bias = output_kwargs.pop(DELTA_AFFINE_BIAS_KEY)
            output_kwargs.pop(DELTA_FIRST_DEQUANTIZED_KEY, None)
            aligned_first_original = _apply_affine(
                first_original.to(device=dequantized.device),
                affine_scale,
                affine_bias,
            )
            restored = dequantized + aligned_first_original.to(dtype=dequantized.dtype)
            output_kwargs[DELTA_FORWARD_STEP_KEY] = 1
            return restored, output_kwargs

        output_kwargs[DELTA_FORWARD_STEP_KEY] = step + 1
        return dequantized, output_kwargs

    prefill_delta_decode_int8_second_dequantize_recv_fn.__name__ = (
        f"prefill_delta_decode_int8_second_dequantize_recv_fn_prefill_g{prefill_group_size}_decode_g{decode_group_size}"
    )
    return prefill_delta_decode_int8_second_dequantize_recv_fn


def make_prefill_delta_decode_mixed_int4_first_quantize_send_fn(
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
    keep_percent: float = 1.0,
):
    """Create first-layer send_fn for prefill-delta/decode-mixed-int4 generation.

    Prefill uses grouped int8. Decode directly applies grouped mixed-precision
    int4 quantization to the current first-layer activation.
    """
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)
    _validate_keep_percent(keep_percent)
    mixed_send_fn = make_mixed_precision_int4_quantize_send_fn(keep_percent, group_size=decode_group_size)

    def prefill_delta_decode_mixed_int4_first_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        output_kwargs = dict(kwargs)
        if step == 0:
            output_kwargs[DELTA_FIRST_ORIGINAL_KEY] = hidden_states
            return _quantize_grouped(hidden_states, group_size=prefill_group_size, quant_max=127, **output_kwargs)
        return mixed_send_fn(hidden_states, **output_kwargs)

    prefill_delta_decode_mixed_int4_first_quantize_send_fn.__name__ = (
        "prefill_delta_decode_mixed_int4_first_quantize_send_fn_"
        f"prefill_g{prefill_group_size}_decode_g{decode_group_size}_keep{keep_percent:g}"
    )
    return prefill_delta_decode_mixed_int4_first_quantize_send_fn


def make_prefill_delta_decode_mixed_int4_first_dequantize_recv_fn(
    prefill_group_size: int = 128,
    decode_group_size: int = 128,
    keep_percent: float = 1.0,
):
    """Create first-layer recv_fn for prefill-delta/decode-mixed-int4 generation."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)
    _validate_keep_percent(keep_percent)
    mixed_recv_fn = make_mixed_precision_int4_dequantize_recv_fn(keep_percent, group_size=decode_group_size)

    def prefill_delta_decode_mixed_int4_first_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step == 0:
            dequantized, output_kwargs = _dequantize_grouped(
                hidden_states,
                expected_group_size=prefill_group_size,
                **kwargs,
            )
            output_kwargs[DELTA_FIRST_DEQUANTIZED_KEY] = dequantized
            return dequantized, output_kwargs
        return mixed_recv_fn(hidden_states, **kwargs)

    prefill_delta_decode_mixed_int4_first_dequantize_recv_fn.__name__ = (
        "prefill_delta_decode_mixed_int4_first_dequantize_recv_fn_"
        f"prefill_g{prefill_group_size}_decode_g{decode_group_size}_keep{keep_percent:g}"
    )
    return prefill_delta_decode_mixed_int4_first_dequantize_recv_fn


def make_prefill_delta_decode_mixed_int4_second_quantize_send_fn(
    prefill_group_size: int,
    decode_group_size: int,
    keep_percent: float = 1.0,
):
    """Create second-layer send_fn for prefill-delta/decode-mixed-int4 generation.

    Prefill uses affine delta against the first split point's dequantized
    activation. Decode directly applies grouped mixed-precision int4
    quantization to the current second-layer activation.
    """
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)
    _validate_keep_percent(keep_percent)
    mixed_send_fn = make_mixed_precision_int4_quantize_send_fn(keep_percent, group_size=decode_group_size)

    def prefill_delta_decode_mixed_int4_second_quantize_send_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        output_kwargs = dict(kwargs)
        if step == 0:
            if DELTA_FIRST_DEQUANTIZED_KEY not in kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_DEQUANTIZED_KEY}")
            first_dequantized = kwargs[DELTA_FIRST_DEQUANTIZED_KEY]
            if first_dequantized.shape != hidden_states.shape:
                raise ValueError(
                    "first dequantized activation shape must match second activation shape: "
                    f"{tuple(first_dequantized.shape)} != {tuple(hidden_states.shape)}"
                )
            affine_scale, affine_bias = _fit_affine_by_hidden(
                first_dequantized.to(device=hidden_states.device),
                hidden_states,
            )
            aligned_first = _apply_affine(first_dequantized.to(device=hidden_states.device), affine_scale, affine_bias)
            delta = hidden_states - aligned_first.to(dtype=hidden_states.dtype)
            output_kwargs[DELTA_AFFINE_SCALE_KEY] = affine_scale
            output_kwargs[DELTA_AFFINE_BIAS_KEY] = affine_bias
            return _quantize_grouped(delta, group_size=prefill_group_size, quant_max=7, **output_kwargs)
        return mixed_send_fn(hidden_states, **output_kwargs)

    prefill_delta_decode_mixed_int4_second_quantize_send_fn.__name__ = (
        "prefill_delta_decode_mixed_int4_second_quantize_send_fn_"
        f"prefill_g{prefill_group_size}_decode_g{decode_group_size}_keep{keep_percent:g}"
    )
    return prefill_delta_decode_mixed_int4_second_quantize_send_fn


def make_prefill_delta_decode_mixed_int4_second_dequantize_recv_fn(
    prefill_group_size: int,
    decode_group_size: int,
    keep_percent: float = 1.0,
):
    """Create second-layer recv_fn for prefill-delta/decode-mixed-int4 generation."""
    _validate_group_size(prefill_group_size)
    _validate_mixed_group_size(decode_group_size)
    _validate_keep_percent(keep_percent)
    mixed_recv_fn = make_mixed_precision_int4_dequantize_recv_fn(keep_percent, group_size=decode_group_size)

    def prefill_delta_decode_mixed_int4_second_dequantize_recv_fn(hidden_states: torch.Tensor, **kwargs: Any):
        step = int(kwargs.get(DELTA_FORWARD_STEP_KEY, 0))
        if step == 0:
            dequantized, output_kwargs = _dequantize_grouped(
                hidden_states,
                expected_group_size=prefill_group_size,
                **kwargs,
            )
            if DELTA_FIRST_ORIGINAL_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_FIRST_ORIGINAL_KEY}")
            if DELTA_AFFINE_SCALE_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_SCALE_KEY}")
            if DELTA_AFFINE_BIAS_KEY not in output_kwargs:
                raise ValueError(f"missing required split kwarg: {DELTA_AFFINE_BIAS_KEY}")
            first_original = output_kwargs.pop(DELTA_FIRST_ORIGINAL_KEY)
            affine_scale = output_kwargs.pop(DELTA_AFFINE_SCALE_KEY)
            affine_bias = output_kwargs.pop(DELTA_AFFINE_BIAS_KEY)
            output_kwargs.pop(DELTA_FIRST_DEQUANTIZED_KEY, None)
            aligned_first_original = _apply_affine(
                first_original.to(device=dequantized.device),
                affine_scale,
                affine_bias,
            )
            restored = dequantized + aligned_first_original.to(dtype=dequantized.dtype)
            output_kwargs[DELTA_FORWARD_STEP_KEY] = 1
            return restored, output_kwargs

        dequantized, output_kwargs = mixed_recv_fn(hidden_states, **kwargs)
        output_kwargs[DELTA_FORWARD_STEP_KEY] = step + 1
        return dequantized, output_kwargs

    prefill_delta_decode_mixed_int4_second_dequantize_recv_fn.__name__ = (
        "prefill_delta_decode_mixed_int4_second_dequantize_recv_fn_"
        f"prefill_g{prefill_group_size}_decode_g{decode_group_size}_keep{keep_percent:g}"
    )
    return prefill_delta_decode_mixed_int4_second_dequantize_recv_fn
