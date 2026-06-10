import torch
from torch import nn

from split_infer.activation_ops import (
    GROUPED_DTYPE_KEY,
    GROUPED_GROUP_SIZE_KEY,
    GROUPED_SCALE_KEY,
    DELTA_AFFINE_BIAS_KEY,
    DELTA_AFFINE_SCALE_KEY,
    DELTA_FIRST_DEQUANTIZED_KEY,
    DELTA_FIRST_ORIGINAL_KEY,
    DELTA_FORWARD_STEP_KEY,
    MIXED_INT4_DTYPE_KEY,
    MIXED_INT4_GROUP_SIZE_KEY,
    MIXED_INT4_INDICES_KEY,
    MIXED_INT4_KEEP_PERCENT_KEY,
    MIXED_INT4_SCALE_KEY,
    MIXED_INT4_VALUES_KEY,
    PERTOKEN_INT4_DTYPE_KEY,
    PERTOKEN_INT4_SCALE_KEY,
    PERTOKEN_INT8_DTYPE_KEY,
    PERTOKEN_INT8_SCALE_KEY,
    TEMPORAL_FIRST_CURRENT_INPUT_KEY,
    TEMPORAL_FIRST_PREV_INPUT_KEY,
    TEMPORAL_FIRST_PREV_OUTPUT_KEY,
    TEMPORAL_SECOND_CURRENT_INPUT_KEY,
    TEMPORAL_SECOND_PREV_INPUT_KEY,
    TEMPORAL_SECOND_PREV_OUTPUT_KEY,
    make_delta_first_grouped_int8_dequantize_recv_fn,
    make_delta_first_grouped_int8_quantize_send_fn,
    make_delta_second_grouped_int4_dequantize_recv_fn,
    make_delta_second_grouped_int4_quantize_send_fn,
    make_grouped_int4_dequantize_recv_fn,
    make_grouped_int4_quantize_send_fn,
    make_grouped_int8_dequantize_recv_fn,
    make_grouped_int8_quantize_send_fn,
    make_mixed_precision_int4_dequantize_recv_fn,
    make_mixed_precision_int4_quantize_send_fn,
    make_prefill_delta_decode_int4_first_dequantize_recv_fn,
    make_prefill_delta_decode_int4_first_quantize_send_fn,
    make_prefill_delta_decode_int4_second_dequantize_recv_fn,
    make_prefill_delta_decode_int4_second_quantize_send_fn,
    make_prefill_delta_decode_int8_first_dequantize_recv_fn,
    make_prefill_delta_decode_int8_first_quantize_send_fn,
    make_prefill_delta_decode_int8_second_dequantize_recv_fn,
    make_prefill_delta_decode_int8_second_quantize_send_fn,
    make_prefill_delta_decode_mixed_int4_first_dequantize_recv_fn,
    make_prefill_delta_decode_mixed_int4_first_quantize_send_fn,
    make_prefill_delta_decode_mixed_int4_second_dequantize_recv_fn,
    make_prefill_delta_decode_mixed_int4_second_quantize_send_fn,
    make_predictor_temporal_delta_first_grouped_int8_dequantize_recv_fn,
    make_predictor_temporal_delta_first_grouped_int8_quantize_send_fn,
    make_predictor_temporal_delta_second_grouped_int4_dequantize_recv_fn,
    make_predictor_temporal_delta_second_grouped_int4_quantize_send_fn,
    make_temporal_delta_first_grouped_int8_dequantize_recv_fn,
    make_temporal_delta_first_grouped_int8_quantize_send_fn,
    make_temporal_delta_second_grouped_int4_dequantize_recv_fn,
    make_temporal_delta_second_grouped_int4_quantize_send_fn,
    per_token_int4_dequantize_recv_fn,
    per_token_int4_quantize_send_fn,
    per_token_int8_dequantize_recv_fn,
    per_token_int8_quantize_send_fn,
)
from split_infer.model_wrapper import SplitModelWrapper
from split_infer.split import SplitPoint


class DummyActivationPredictor:
    def __init__(self):
        self.previous = None
        self.warmup_history = None
        self.reset_count = 0
        self.update_count = 0
        self.warmup_count = 0

    def reset(self):
        self.previous = None
        self.warmup_history = None
        self.reset_count += 1

    def warmup(self, activation_history):
        self.warmup_history = activation_history.clone()
        self.previous = activation_history[:, -1:, :].clone()
        self.warmup_count += 1

    def update(self, activation):
        self.previous = activation.clone()
        self.update_count += 1

    def predict_like(self, reference):
        if self.previous is None:
            raise ValueError("predictor was not initialized")
        return (self.previous + 1.0).to(device=reference.device, dtype=reference.dtype)


class TinyCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList([nn.Linear(4, 4, bias=False)])
        self.lm_head = nn.Linear(4, 4, bias=False)
        nn.init.eye_(self.transformer.h[0].weight)
        nn.init.eye_(self.lm_head.weight)

    def forward(self, inputs_embeds=None, **kwargs):
        hidden_states = inputs_embeds
        for layer in self.transformer.h:
            hidden_states = layer(hidden_states)
        return type("Output", (), {"logits": self.lm_head(hidden_states)})()


def test_per_token_int8_quantize_and_dequantize_round_trip():
    hidden_states = torch.tensor(
        [
            [[-1.0, 0.0, 1.0], [0.0, 0.5, 2.0]],
            [[-3.0, 1.5, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=torch.float16,
    )

    quantized, kwargs = per_token_int8_quantize_send_fn(hidden_states, keep="value")
    dequantized, output_kwargs = per_token_int8_dequantize_recv_fn(quantized, **kwargs)

    assert quantized.dtype == torch.int8
    assert kwargs[PERTOKEN_INT8_SCALE_KEY].shape == (2, 2, 1)
    assert kwargs[PERTOKEN_INT8_DTYPE_KEY] == torch.float16
    assert dequantized.dtype == torch.float16
    assert output_kwargs == {"keep": "value"}
    assert torch.allclose(dequantized.float(), hidden_states.float(), atol=3.0 / 127.0)


def test_per_token_int8_split_functions_work_in_hook():
    wrapper = SplitModelWrapper(
        TinyCausalLM(),
        [
            SplitPoint(
                layer_idx=0,
                send_fn=per_token_int8_quantize_send_fn,
                recv_fn=per_token_int8_dequantize_recv_fn,
            )
        ],
    )

    output = wrapper.forward(inputs_embeds=torch.ones(1, 3, 4))

    assert output.logits.shape == (1, 3, 4)
    assert PERTOKEN_INT8_SCALE_KEY not in wrapper.last_split_kwargs
    assert PERTOKEN_INT8_DTYPE_KEY not in wrapper.last_split_kwargs


def test_per_token_int4_quantize_and_dequantize_round_trip():
    hidden_states = torch.tensor(
        [
            [[-1.0, 0.0, 1.0], [0.0, 0.5, 2.0]],
            [[-3.0, 1.5, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=torch.float16,
    )

    quantized, kwargs = per_token_int4_quantize_send_fn(hidden_states, keep="value")
    dequantized, output_kwargs = per_token_int4_dequantize_recv_fn(quantized, **kwargs)

    assert quantized.dtype == torch.int8
    assert int(quantized.min()) >= -7
    assert int(quantized.max()) <= 7
    assert kwargs[PERTOKEN_INT4_SCALE_KEY].shape == (2, 2, 1)
    assert kwargs[PERTOKEN_INT4_DTYPE_KEY] == torch.float16
    assert dequantized.dtype == torch.float16
    assert output_kwargs == {"keep": "value"}
    assert torch.allclose(dequantized.float(), hidden_states.float(), atol=3.0 / 7.0)


def test_per_token_int4_split_functions_work_in_hook():
    wrapper = SplitModelWrapper(
        TinyCausalLM(),
        [
            SplitPoint(
                layer_idx=0,
                send_fn=per_token_int4_quantize_send_fn,
                recv_fn=per_token_int4_dequantize_recv_fn,
            )
        ],
    )

    output = wrapper.forward(inputs_embeds=torch.ones(1, 3, 4))

    assert output.logits.shape == (1, 3, 4)
    assert PERTOKEN_INT4_SCALE_KEY not in wrapper.last_split_kwargs
    assert PERTOKEN_INT4_DTYPE_KEY not in wrapper.last_split_kwargs


def test_grouped_int8_quantize_and_dequantize_round_trip():
    hidden_states = torch.tensor(
        [[[1.0, -1.0, 0.5, -0.5], [2.0, -2.0, 1.0, -1.0]]],
        dtype=torch.float16,
    )

    send_fn = make_grouped_int8_quantize_send_fn(group_size=2)
    recv_fn = make_grouped_int8_dequantize_recv_fn(group_size=2)
    quantized, kwargs = send_fn(hidden_states, keep="value")
    dequantized, output_kwargs = recv_fn(quantized, **kwargs)

    assert quantized.dtype == torch.int8
    assert kwargs[GROUPED_SCALE_KEY].shape == (1, 2, 2, 1)
    assert kwargs[GROUPED_DTYPE_KEY] == torch.float16
    assert kwargs[GROUPED_GROUP_SIZE_KEY] == 2
    assert output_kwargs == {"keep": "value"}
    assert dequantized.dtype == torch.float16
    assert torch.allclose(dequantized.float(), hidden_states.float(), atol=2.0 / 127.0)


def test_grouped_int4_quantize_and_dequantize_round_trip():
    hidden_states = torch.tensor(
        [[[1.0, -1.0, 0.5, -0.5], [2.0, -2.0, 1.0, -1.0]]],
        dtype=torch.float16,
    )

    send_fn = make_grouped_int4_quantize_send_fn(group_size=2)
    recv_fn = make_grouped_int4_dequantize_recv_fn(group_size=2)
    quantized, kwargs = send_fn(hidden_states, keep="value")
    dequantized, output_kwargs = recv_fn(quantized, **kwargs)

    assert quantized.dtype == torch.int8
    assert int(quantized.min()) >= -7
    assert int(quantized.max()) <= 7
    assert kwargs[GROUPED_SCALE_KEY].shape == (1, 2, 2, 1)
    assert kwargs[GROUPED_DTYPE_KEY] == torch.float16
    assert kwargs[GROUPED_GROUP_SIZE_KEY] == 2
    assert output_kwargs == {"keep": "value"}
    assert dequantized.dtype == torch.float16
    assert torch.allclose(dequantized.float(), hidden_states.float(), atol=2.0 / 7.0)


def test_grouped_quantization_rejects_non_divisible_hidden_dim():
    send_fn = make_grouped_int4_quantize_send_fn(group_size=3)

    try:
        send_fn(torch.ones(1, 2, 4))
    except ValueError as exc:
        assert "must be divisible" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_grouped_quant_split_functions_work_in_hook():
    wrapper = SplitModelWrapper(
        TinyCausalLM(),
        [
            SplitPoint(
                layer_idx=0,
                send_fn=make_grouped_int8_quantize_send_fn(group_size=2),
                recv_fn=make_grouped_int8_dequantize_recv_fn(group_size=2),
            )
        ],
    )

    output = wrapper.forward(inputs_embeds=torch.ones(1, 3, 4))

    assert output.logits.shape == (1, 3, 4)
    assert GROUPED_SCALE_KEY not in wrapper.last_split_kwargs
    assert GROUPED_DTYPE_KEY not in wrapper.last_split_kwargs
    assert GROUPED_GROUP_SIZE_KEY not in wrapper.last_split_kwargs


def test_mixed_precision_int4_restores_largest_values_per_token():
    hidden_states = torch.tensor(
        [
            [[0.1, -10.0, 0.3, 5.0], [7.0, -0.2, 0.4, -9.0]],
        ],
        dtype=torch.float16,
    )

    send_fn = make_mixed_precision_int4_quantize_send_fn(keep_percent=25.0)
    recv_fn = make_mixed_precision_int4_dequantize_recv_fn(keep_percent=25.0)
    quantized, kwargs = send_fn(hidden_states, keep="value")
    dequantized, output_kwargs = recv_fn(quantized, **kwargs)

    assert quantized.dtype == torch.int8
    assert int(quantized.min()) >= -7
    assert int(quantized.max()) <= 7
    assert kwargs[MIXED_INT4_SCALE_KEY].shape == (1, 2, 1)
    assert kwargs[MIXED_INT4_DTYPE_KEY] == torch.float16
    assert kwargs[MIXED_INT4_INDICES_KEY].shape == (1, 2, 1)
    assert kwargs[MIXED_INT4_VALUES_KEY].shape == (1, 2, 1)
    assert kwargs[MIXED_INT4_KEEP_PERCENT_KEY] == 25.0
    assert kwargs[MIXED_INT4_GROUP_SIZE_KEY] == -1
    assert output_kwargs == {"keep": "value"}
    assert dequantized.dtype == torch.float16
    assert dequantized[0, 0, 1] == hidden_states[0, 0, 1]
    assert dequantized[0, 1, 3] == hidden_states[0, 1, 3]


def test_mixed_precision_int4_zero_keep_round_trip():
    hidden_states = torch.tensor([[[1.0, -1.0, 0.5, -0.5]]], dtype=torch.float16)

    send_fn = make_mixed_precision_int4_quantize_send_fn(keep_percent=0.0)
    recv_fn = make_mixed_precision_int4_dequantize_recv_fn(keep_percent=0.0)
    quantized, kwargs = send_fn(hidden_states)
    dequantized, _ = recv_fn(quantized, **kwargs)

    assert kwargs[MIXED_INT4_INDICES_KEY].numel() == 0
    assert kwargs[MIXED_INT4_VALUES_KEY].numel() == 0
    assert torch.allclose(dequantized.float(), hidden_states.float(), atol=2.0 / 7.0)


def test_mixed_precision_int4_supports_grouped_scale():
    hidden_states = torch.tensor(
        [
            [[0.1, -10.0, 0.3, 5.0], [7.0, -0.2, 0.4, -9.0]],
        ],
        dtype=torch.float16,
    )

    send_fn = make_mixed_precision_int4_quantize_send_fn(keep_percent=25.0, group_size=2)
    recv_fn = make_mixed_precision_int4_dequantize_recv_fn(keep_percent=25.0, group_size=2)
    quantized, kwargs = send_fn(hidden_states)
    dequantized, _ = recv_fn(quantized, **kwargs)

    assert quantized.dtype == torch.int8
    assert kwargs[MIXED_INT4_SCALE_KEY].shape == (1, 2, 2, 1)
    assert kwargs[MIXED_INT4_GROUP_SIZE_KEY] == 2
    assert dequantized[0, 0, 1] == hidden_states[0, 0, 1]
    assert dequantized[0, 1, 3] == hidden_states[0, 1, 3]


def test_mixed_precision_int4_rejects_invalid_keep_percent():
    try:
        make_mixed_precision_int4_quantize_send_fn(keep_percent=101.0)
    except ValueError as exc:
        assert "between 0 and 100" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_mixed_precision_int4_split_functions_work_in_hook():
    wrapper = SplitModelWrapper(
        TinyCausalLM(),
        [
            SplitPoint(
                layer_idx=0,
                send_fn=make_mixed_precision_int4_quantize_send_fn(keep_percent=25.0),
                recv_fn=make_mixed_precision_int4_dequantize_recv_fn(keep_percent=25.0),
            )
        ],
    )

    output = wrapper.forward(inputs_embeds=torch.ones(1, 3, 4))

    assert output.logits.shape == (1, 3, 4)
    assert MIXED_INT4_SCALE_KEY not in wrapper.last_split_kwargs
    assert MIXED_INT4_DTYPE_KEY not in wrapper.last_split_kwargs
    assert MIXED_INT4_INDICES_KEY not in wrapper.last_split_kwargs
    assert MIXED_INT4_VALUES_KEY not in wrapper.last_split_kwargs
    assert MIXED_INT4_KEEP_PERCENT_KEY not in wrapper.last_split_kwargs
    assert MIXED_INT4_GROUP_SIZE_KEY not in wrapper.last_split_kwargs


def test_delta_grouped_quantization_uses_first_layer_state():
    first_hidden_states = torch.tensor(
        [[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]],
        dtype=torch.float16,
    )
    second_hidden_states = first_hidden_states * 2.0 + 1.0

    first_send_fn = make_delta_first_grouped_int8_quantize_send_fn(group_size=2)
    first_recv_fn = make_delta_first_grouped_int8_dequantize_recv_fn(group_size=2)
    second_send_fn = make_delta_second_grouped_int4_quantize_send_fn(group_size=2)
    second_recv_fn = make_delta_second_grouped_int4_dequantize_recv_fn(group_size=2)

    first_quantized, split_kwargs = first_send_fn(first_hidden_states, keep="value")
    first_dequantized, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_hidden_states, **split_kwargs)
    assert split_kwargs[DELTA_AFFINE_SCALE_KEY].shape == (1, 1, 4)
    assert split_kwargs[DELTA_AFFINE_BIAS_KEY].shape == (1, 1, 4)
    assert torch.allclose(split_kwargs[DELTA_AFFINE_SCALE_KEY].float(), torch.full((1, 1, 4), 2.0), atol=0.02)
    assert torch.allclose(split_kwargs[DELTA_AFFINE_BIAS_KEY].float(), torch.ones(1, 1, 4), atol=0.03)
    restored, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert first_quantized.dtype == torch.int8
    assert second_quantized.dtype == torch.int8
    assert split_kwargs == {"keep": "value"}
    assert DELTA_FIRST_ORIGINAL_KEY not in split_kwargs
    assert DELTA_FIRST_DEQUANTIZED_KEY not in split_kwargs
    assert DELTA_AFFINE_SCALE_KEY not in split_kwargs
    assert DELTA_AFFINE_BIAS_KEY not in split_kwargs
    assert torch.allclose(first_dequantized.float(), first_hidden_states.float(), atol=2.0 / 127.0)
    assert torch.allclose(restored.float(), second_hidden_states.float(), atol=0.08)


def test_temporal_delta_quantization_uses_prefill_last_token_for_decode():
    first_prefill = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]], dtype=torch.float16)
    second_prefill = first_prefill * 2.0 + 1.0
    first_decode = torch.tensor([[[3.0, 6.0, 9.0, 12.0]]], dtype=torch.float16)
    second_decode = first_decode * 2.0 + 1.0

    first_send_fn = make_temporal_delta_first_grouped_int8_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=4,
    )
    first_recv_fn = make_temporal_delta_first_grouped_int8_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=4,
    )
    second_send_fn = make_temporal_delta_second_grouped_int4_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=4,
    )
    second_recv_fn = make_temporal_delta_second_grouped_int4_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=4,
    )

    split_kwargs = {"keep": "value"}
    first_quantized, split_kwargs = first_send_fn(first_prefill, **split_kwargs)
    first_restored_prefill, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_prefill, **split_kwargs)
    second_restored_prefill, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs[DELTA_FORWARD_STEP_KEY] == 1
    assert split_kwargs[TEMPORAL_FIRST_PREV_INPUT_KEY].shape == (1, 1, 4)
    assert split_kwargs[TEMPORAL_FIRST_PREV_OUTPUT_KEY].shape == (1, 1, 4)
    assert split_kwargs[TEMPORAL_SECOND_PREV_INPUT_KEY].shape == (1, 1, 4)
    assert split_kwargs[TEMPORAL_SECOND_PREV_OUTPUT_KEY].shape == (1, 1, 4)
    assert torch.allclose(first_restored_prefill.float(), first_prefill.float(), atol=2.0 / 127.0)
    assert torch.allclose(second_restored_prefill.float(), second_prefill.float(), atol=0.08)

    first_quantized, split_kwargs = first_send_fn(first_decode, **split_kwargs)
    first_restored_decode, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_decode, **split_kwargs)
    second_restored_decode, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs[DELTA_FORWARD_STEP_KEY] == 2
    assert split_kwargs["keep"] == "value"
    assert TEMPORAL_FIRST_CURRENT_INPUT_KEY not in split_kwargs
    assert TEMPORAL_SECOND_CURRENT_INPUT_KEY not in split_kwargs
    assert torch.allclose(first_restored_decode.float(), first_decode.float(), atol=4.0 / 7.0)
    assert torch.allclose(second_restored_decode.float(), second_decode.float(), atol=8.0 / 7.0)


def test_temporal_delta_quantization_supports_per_token_decode_quantization():
    first_prefill = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]], dtype=torch.float16)
    second_prefill = first_prefill * 2.0 + 1.0
    first_decode = torch.tensor([[[3.0, 6.0, 9.0, 12.0]]], dtype=torch.float16)
    second_decode = first_decode * 2.0 + 1.0

    first_send_fn = make_temporal_delta_first_grouped_int8_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    first_recv_fn = make_temporal_delta_first_grouped_int8_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    second_send_fn = make_temporal_delta_second_grouped_int4_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    second_recv_fn = make_temporal_delta_second_grouped_int4_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )

    split_kwargs = {}
    first_quantized, split_kwargs = first_send_fn(first_prefill, **split_kwargs)
    _, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_prefill, **split_kwargs)
    _, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    first_quantized, split_kwargs = first_send_fn(first_decode, **split_kwargs)
    assert split_kwargs[PERTOKEN_INT4_SCALE_KEY].shape == (1, 1, 1)
    first_restored_decode, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_decode, **split_kwargs)
    assert split_kwargs[PERTOKEN_INT4_SCALE_KEY].shape == (1, 1, 1)
    second_restored_decode, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs[DELTA_FORWARD_STEP_KEY] == 2
    assert torch.allclose(first_restored_decode.float(), first_decode.float(), atol=4.0 / 7.0)
    assert torch.allclose(second_restored_decode.float(), second_decode.float(), atol=8.0 / 7.0)


def test_predictor_temporal_delta_uses_restored_activation_for_decode_prediction():
    first_prefill = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]], dtype=torch.float16)
    second_prefill = first_prefill * 2.0 + 1.0
    first_decode = torch.tensor([[[4.0, 7.0, 10.0, 13.0]]], dtype=torch.float16)
    second_decode = first_decode * 2.0 + 1.0
    first_predictor = DummyActivationPredictor()
    second_predictor = DummyActivationPredictor()

    first_send_fn = make_predictor_temporal_delta_first_grouped_int8_quantize_send_fn(
        first_predictor,
        prefill_group_size=2,
        decode_group_size=-1,
        warmup_tokens=3,
    )
    first_recv_fn = make_predictor_temporal_delta_first_grouped_int8_dequantize_recv_fn(
        first_predictor,
        prefill_group_size=2,
        decode_group_size=-1,
        warmup_tokens=3,
    )
    second_send_fn = make_predictor_temporal_delta_second_grouped_int4_quantize_send_fn(
        second_predictor,
        prefill_group_size=2,
        decode_group_size=-1,
        warmup_tokens=3,
    )
    second_recv_fn = make_predictor_temporal_delta_second_grouped_int4_dequantize_recv_fn(
        second_predictor,
        prefill_group_size=2,
        decode_group_size=-1,
        warmup_tokens=3,
    )

    split_kwargs = {}
    first_quantized, split_kwargs = first_send_fn(first_prefill, **split_kwargs)
    first_restored_prefill, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_prefill, **split_kwargs)
    second_restored_prefill, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert first_predictor.reset_count == 1
    assert second_predictor.reset_count == 1
    assert first_predictor.warmup_count == 1
    assert second_predictor.warmup_count == 1
    assert first_predictor.update_count == 0
    assert second_predictor.update_count == 0
    assert first_predictor.warmup_history.shape == (1, 2, 4)
    assert second_predictor.warmup_history.shape == (1, 2, 4)
    assert torch.allclose(first_predictor.previous.float(), first_restored_prefill[:, -1:, :].float())
    assert torch.allclose(second_predictor.previous.float(), second_restored_prefill[:, -1:, :].float())

    first_quantized, split_kwargs = first_send_fn(first_decode, **split_kwargs)
    assert split_kwargs[PERTOKEN_INT4_SCALE_KEY].shape == (1, 1, 1)
    first_restored_decode, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_decode, **split_kwargs)
    assert split_kwargs[PERTOKEN_INT4_SCALE_KEY].shape == (1, 1, 1)
    second_restored_decode, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs[DELTA_FORWARD_STEP_KEY] == 2
    assert first_predictor.update_count == 1
    assert second_predictor.update_count == 1
    assert torch.allclose(first_predictor.previous.float(), first_restored_decode.float())
    assert torch.allclose(second_predictor.previous.float(), second_restored_decode.float())
    assert torch.allclose(first_restored_decode.float(), first_decode.float(), atol=4.0 / 7.0)
    assert torch.allclose(second_restored_decode.float(), second_decode.float(), atol=8.0 / 7.0)


def test_prefill_delta_decode_int4_quantization_switches_modes():
    first_prefill = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]], dtype=torch.float16)
    second_prefill = first_prefill * 2.0 + 1.0
    first_decode = torch.tensor([[[3.0, 6.0, 9.0, 12.0]]], dtype=torch.float16)
    second_decode = first_decode * 2.0 + 1.0

    first_send_fn = make_prefill_delta_decode_int4_first_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=4,
    )
    first_recv_fn = make_prefill_delta_decode_int4_first_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=4,
    )
    second_send_fn = make_prefill_delta_decode_int4_second_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=4,
    )
    second_recv_fn = make_prefill_delta_decode_int4_second_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=4,
    )

    split_kwargs = {"keep": "value"}
    first_quantized, split_kwargs = first_send_fn(first_prefill, **split_kwargs)
    first_restored_prefill, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_prefill, **split_kwargs)
    second_restored_prefill, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs == {"keep": "value", DELTA_FORWARD_STEP_KEY: 1}
    assert torch.allclose(first_restored_prefill.float(), first_prefill.float(), atol=2.0 / 127.0)
    assert torch.allclose(second_restored_prefill.float(), second_prefill.float(), atol=0.08)

    first_quantized, split_kwargs = first_send_fn(first_decode, **split_kwargs)
    assert int(first_quantized.min()) >= -7
    assert int(first_quantized.max()) <= 7
    first_restored_decode, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_decode, **split_kwargs)
    assert int(second_quantized.min()) >= -7
    assert int(second_quantized.max()) <= 7
    second_restored_decode, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs == {"keep": "value", DELTA_FORWARD_STEP_KEY: 2}
    assert torch.allclose(first_restored_decode.float(), first_decode.float(), atol=12.0 / 7.0)
    assert torch.allclose(second_restored_decode.float(), second_decode.float(), atol=25.0 / 7.0)


def test_prefill_delta_decode_int4_supports_per_token_decode_quantization():
    first_prefill = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]], dtype=torch.float16)
    second_prefill = first_prefill * 2.0 + 1.0
    first_decode = torch.tensor([[[3.0, 6.0, 9.0, 12.0]]], dtype=torch.float16)
    second_decode = first_decode * 2.0 + 1.0

    first_send_fn = make_prefill_delta_decode_int4_first_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    first_recv_fn = make_prefill_delta_decode_int4_first_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    second_send_fn = make_prefill_delta_decode_int4_second_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    second_recv_fn = make_prefill_delta_decode_int4_second_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )

    split_kwargs = {}
    first_quantized, split_kwargs = first_send_fn(first_prefill, **split_kwargs)
    _, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_prefill, **split_kwargs)
    _, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    first_quantized, split_kwargs = first_send_fn(first_decode, **split_kwargs)
    assert split_kwargs[PERTOKEN_INT4_SCALE_KEY].shape == (1, 1, 1)
    first_restored_decode, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_decode, **split_kwargs)
    assert split_kwargs[PERTOKEN_INT4_SCALE_KEY].shape == (1, 1, 1)
    second_restored_decode, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs == {DELTA_FORWARD_STEP_KEY: 2}
    assert torch.allclose(first_restored_decode.float(), first_decode.float(), atol=12.0 / 7.0)
    assert torch.allclose(second_restored_decode.float(), second_decode.float(), atol=25.0 / 7.0)


def test_prefill_delta_decode_int8_supports_per_token_decode_quantization():
    first_prefill = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]], dtype=torch.float16)
    second_prefill = first_prefill * 2.0 + 1.0
    first_decode = torch.tensor([[[3.0, 6.0, 9.0, 12.0]]], dtype=torch.float16)
    second_decode = first_decode * 2.0 + 1.0

    first_send_fn = make_prefill_delta_decode_int8_first_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    first_recv_fn = make_prefill_delta_decode_int8_first_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    second_send_fn = make_prefill_delta_decode_int8_second_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )
    second_recv_fn = make_prefill_delta_decode_int8_second_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=-1,
    )

    split_kwargs = {}
    first_quantized, split_kwargs = first_send_fn(first_prefill, **split_kwargs)
    _, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_prefill, **split_kwargs)
    _, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    first_quantized, split_kwargs = first_send_fn(first_decode, **split_kwargs)
    assert split_kwargs[PERTOKEN_INT8_SCALE_KEY].shape == (1, 1, 1)
    first_restored_decode, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_decode, **split_kwargs)
    assert split_kwargs[PERTOKEN_INT8_SCALE_KEY].shape == (1, 1, 1)
    second_restored_decode, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs == {DELTA_FORWARD_STEP_KEY: 2}
    assert torch.allclose(first_restored_decode.float(), first_decode.float(), atol=12.0 / 127.0)
    assert torch.allclose(second_restored_decode.float(), second_decode.float(), atol=25.0 / 127.0)


def test_prefill_delta_decode_mixed_int4_quantization_switches_modes():
    first_prefill = torch.tensor([[[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]]], dtype=torch.float16)
    second_prefill = first_prefill * 2.0 + 1.0
    first_decode = torch.tensor([[[3.0, 6.0, 9.0, 12.0]]], dtype=torch.float16)
    second_decode = first_decode * 2.0 + 1.0

    first_send_fn = make_prefill_delta_decode_mixed_int4_first_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=4,
        keep_percent=25.0,
    )
    first_recv_fn = make_prefill_delta_decode_mixed_int4_first_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=4,
        keep_percent=25.0,
    )
    second_send_fn = make_prefill_delta_decode_mixed_int4_second_quantize_send_fn(
        prefill_group_size=2,
        decode_group_size=4,
        keep_percent=25.0,
    )
    second_recv_fn = make_prefill_delta_decode_mixed_int4_second_dequantize_recv_fn(
        prefill_group_size=2,
        decode_group_size=4,
        keep_percent=25.0,
    )

    split_kwargs = {"keep": "value"}
    first_quantized, split_kwargs = first_send_fn(first_prefill, **split_kwargs)
    first_restored_prefill, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_prefill, **split_kwargs)
    second_restored_prefill, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs == {"keep": "value", DELTA_FORWARD_STEP_KEY: 1}
    assert torch.allclose(first_restored_prefill.float(), first_prefill.float(), atol=2.0 / 127.0)
    assert torch.allclose(second_restored_prefill.float(), second_prefill.float(), atol=0.08)

    first_quantized, split_kwargs = first_send_fn(first_decode, **split_kwargs)
    assert int(first_quantized.min()) >= -7
    assert int(first_quantized.max()) <= 7
    assert split_kwargs[MIXED_INT4_GROUP_SIZE_KEY] == 4
    assert split_kwargs[MIXED_INT4_KEEP_PERCENT_KEY] == 25.0
    first_restored_decode, split_kwargs = first_recv_fn(first_quantized, **split_kwargs)
    second_quantized, split_kwargs = second_send_fn(second_decode, **split_kwargs)
    assert int(second_quantized.min()) >= -7
    assert int(second_quantized.max()) <= 7
    assert split_kwargs[MIXED_INT4_GROUP_SIZE_KEY] == 4
    assert split_kwargs[MIXED_INT4_KEEP_PERCENT_KEY] == 25.0
    second_restored_decode, split_kwargs = second_recv_fn(second_quantized, **split_kwargs)

    assert split_kwargs == {"keep": "value", DELTA_FORWARD_STEP_KEY: 2}
    assert first_restored_decode[0, 0, 3] == first_decode[0, 0, 3]
    assert second_restored_decode[0, 0, 3] == second_decode[0, 0, 3]
