import torch
from torch import nn

from split_infer.model_wrapper import SplitModelWrapper
from split_infer.split import SplitPoint


class TinyCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList(
            [
                nn.Linear(4, 4, bias=False),
                nn.Linear(4, 4, bias=False),
                nn.Linear(4, 4, bias=False),
            ]
        )
        self.lm_head = nn.Linear(4, 4, bias=False)
        for layer in self.transformer.h:
            nn.init.eye_(layer.weight)
        nn.init.eye_(self.lm_head.weight)

    def forward(self, input_ids=None, inputs_embeds=None, **kwargs):
        hidden_states = inputs_embeds
        for layer in self.transformer.h:
            hidden_states = layer(hidden_states)
        return type("Output", (), {"logits": self.lm_head(hidden_states)})()


def test_split_functions_run_in_order_and_share_kwargs():
    calls = []

    def send_fn(hidden_states, **kwargs):
        calls.append(("send", kwargs.get("seen", 0)))
        kwargs["seen"] = kwargs.get("seen", 0) + 1
        return hidden_states, kwargs

    def recv_fn(hidden_states, **kwargs):
        calls.append(("recv", kwargs["seen"]))
        kwargs["seen"] += 1
        return hidden_states, kwargs

    wrapper = SplitModelWrapper(
        TinyCausalLM(),
        [
            SplitPoint(layer_idx=0, send_fn=send_fn, recv_fn=recv_fn),
            SplitPoint(layer_idx=2, send_fn=send_fn, recv_fn=recv_fn),
        ],
    )

    wrapper.forward(inputs_embeds=torch.ones(1, 2, 4))

    assert calls == [("send", 0), ("recv", 1), ("send", 2), ("recv", 3)]
    assert wrapper.last_split_kwargs == {"seen": 4}


def test_split_kwargs_persist_across_forward_calls_until_reset():
    calls = []

    def send_fn(hidden_states, **kwargs):
        calls.append(kwargs.get("seen", 0))
        kwargs["seen"] = kwargs.get("seen", 0) + 1
        return hidden_states, kwargs

    wrapper = SplitModelWrapper(TinyCausalLM(), [SplitPoint(layer_idx=0, send_fn=send_fn)])

    wrapper.forward(inputs_embeds=torch.ones(1, 1, 4))
    wrapper.forward(inputs_embeds=torch.ones(1, 1, 4))

    assert calls == [0, 1]
    assert wrapper.last_split_kwargs == {"seen": 2}

    wrapper.reset_split_kwargs()
    wrapper.forward(inputs_embeds=torch.ones(1, 1, 4))

    assert calls == [0, 1, 0]
    assert wrapper.last_split_kwargs == {"seen": 1}


def test_split_can_modify_hidden_states():
    def send_fn(hidden_states, **kwargs):
        return hidden_states + 3, kwargs

    wrapper = SplitModelWrapper(TinyCausalLM(), [SplitPoint(layer_idx=1, send_fn=send_fn)])
    output = wrapper.forward(inputs_embeds=torch.ones(1, 1, 4))

    assert torch.allclose(output.logits, torch.full((1, 1, 4), 4.0))


def test_identity_when_no_split_points():
    model = TinyCausalLM()
    wrapper = SplitModelWrapper(model)
    output = wrapper.forward(inputs_embeds=torch.ones(1, 1, 4))

    assert torch.allclose(output.logits, torch.ones(1, 1, 4))


def test_rejects_out_of_range_split_layer():
    try:
        SplitModelWrapper(TinyCausalLM(), [SplitPoint(layer_idx=10)])
    except ValueError as exc:
        assert "out of range" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_rejects_duplicate_split_layer():
    try:
        SplitModelWrapper(TinyCausalLM(), [SplitPoint(layer_idx=1), SplitPoint(layer_idx=1)])
    except ValueError as exc:
        assert "duplicate split point" in str(exc)
    else:
        raise AssertionError("expected ValueError")
