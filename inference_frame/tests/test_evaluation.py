import math

import torch

from split_infer.engine import InferenceEngine
from split_infer import evaluation as evaluation_module
from split_infer.evaluation import evaluate_chat_template_perplexity, evaluate_perplexity


class DummyTokenizer:
    def __init__(self):
        self.vocab = {}
        self.reverse_vocab = {}
        self.next_id = 100

    def _token_id(self, token):
        try:
            return int(token)
        except ValueError:
            pass
        if token not in self.vocab:
            self.vocab[token] = self.next_id
            self.reverse_vocab[self.next_id] = token
            self.next_id += 1
        return self.vocab[token]

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        token_ids = [self._token_id(part) for part in text.split()]
        return {"input_ids": torch.tensor([token_ids], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(self.reverse_vocab.get(int(token_id), str(int(token_id))) for token_id in token_ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        parts = ["BOS"]
        if "enable_thinking" in kwargs:
            parts.append(f"THINK={kwargs['enable_thinking']}")
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                content = " ".join(part["text"] for part in content if part.get("type") == "text")
            parts.extend([message["role"].upper(), content, f"END_{message['role'].upper()}"])
        if add_generation_prompt:
            parts.append("ASSISTANT")
        rendered = " ".join(part for part in parts if part)
        if tokenize:
            return self(rendered, return_tensors="pt", add_special_tokens=False)
        return rendered


class UniformLogitWrapper:
    def __init__(self, vocab_size=5):
        self.vocab_size = vocab_size
        self.calls = []
        self.reset_count = 0

    def reset_split_kwargs(self):
        self.reset_count += 1

    def forward(self, **model_inputs):
        input_ids = model_inputs["input_ids"]
        labels = model_inputs.get("labels")
        loss = None
        if labels is not None:
            target_count = int((labels[:, 1:] != -100).sum().item())
            loss = torch.tensor(math.log(self.vocab_size)) if target_count > 0 else None
        self.calls.append(
            {
                "input_ids": input_ids.detach().cpu().tolist()[0],
                "use_cache": model_inputs.get("use_cache"),
                "has_labels": labels is not None,
                "has_mm_token_type_ids": "mm_token_type_ids" in model_inputs,
            }
        )
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], self.vocab_size)
        return type("Output", (), {"logits": logits, "loss": loss})()


def test_evaluate_perplexity_with_overlapping_windows_counts_each_token_once():
    wrapper = UniformLogitWrapper(vocab_size=5)

    result = evaluate_perplexity(
        wrapper,
        DummyTokenizer(),
        ["0 1 2 3 4 0 1"],
        device=torch.device("cpu"),
        max_length=4,
        stride=2,
    )

    assert math.isclose(result.loss, math.log(5), rel_tol=1e-6)
    assert math.isclose(result.ppl, 5.0, rel_tol=1e-6)
    assert result.num_tokens == 6
    assert result.num_windows == 3
    assert wrapper.reset_count == 1
    assert wrapper.calls == [
        {"input_ids": [0, 1, 2, 3], "use_cache": False, "has_labels": True, "has_mm_token_type_ids": False},
        {"input_ids": [2, 3, 4, 0], "use_cache": False, "has_labels": True, "has_mm_token_type_ids": False},
        {"input_ids": [4, 0, 1], "use_cache": False, "has_labels": True, "has_mm_token_type_ids": False},
    ]


def test_evaluate_perplexity_with_disjoint_windows_counts_window_targets():
    result = evaluate_perplexity(
        UniformLogitWrapper(vocab_size=7),
        DummyTokenizer(),
        ["0 1 2 3 4 5 6"],
        device=torch.device("cpu"),
        max_length=4,
        stride=4,
    )

    assert math.isclose(result.loss, math.log(7), rel_tol=1e-6)
    assert math.isclose(result.ppl, 7.0, rel_tol=1e-6)
    assert result.num_tokens == 5
    assert result.num_windows == 2


def test_evaluate_perplexity_respects_max_samples_and_max_eval_tokens():
    result = evaluate_perplexity(
        UniformLogitWrapper(vocab_size=3),
        DummyTokenizer(),
        ["0 1 2", "1 2 0", "2 0 1"],
        device=torch.device("cpu"),
        max_length=8,
        stride=8,
        max_samples=2,
        max_eval_tokens=4,
    )

    assert result.num_tokens == 3
    assert result.num_windows == 1


def test_engine_evaluate_ppl_delegates_to_loaded_components():
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.wrapper = UniformLogitWrapper(vocab_size=5)
    engine.tokenizer = DummyTokenizer()
    engine.device = torch.device("cpu")

    result = engine.evaluate_ppl(["0 1 2"], max_length=3, stride=3)

    assert math.isclose(result.ppl, 5.0, rel_tol=1e-6)
    assert result.num_tokens == 2


def test_evaluate_perplexity_debug_logs_first_window(monkeypatch):
    debug_calls = []

    def fake_log_debug_window(*args, **kwargs):
        debug_calls.append((args, kwargs))

    monkeypatch.setattr(evaluation_module, "_log_ppl_debug_window", fake_log_debug_window)

    result = evaluate_perplexity(
        UniformLogitWrapper(vocab_size=5),
        DummyTokenizer(),
        ["0 1 2 3"],
        device=torch.device("cpu"),
        max_length=4,
        stride=4,
        debug=True,
        debug_tokens=3,
    )

    assert math.isclose(result.ppl, 5.0, rel_tol=1e-6)
    assert len(debug_calls) == 1
    assert debug_calls[0][1]["target_count"] == 3


def test_evaluate_chat_template_perplexity_uses_complete_templated_windows():
    tokenizer = DummyTokenizer()
    wrapper = UniformLogitWrapper(vocab_size=11)

    result = evaluate_chat_template_perplexity(
        wrapper,
        tokenizer,
        ["0 1 2 3 4 5"],
        device=torch.device("cpu"),
        window_length=4,
        prefix_length=2,
        target_length=2,
        stride=2,
        max_data_length=6,
        chat_template_kwargs={"enable_thinking": False},
    )

    assert math.isclose(result.ppl, 11.0, rel_tol=1e-6)
    assert result.num_tokens == 4
    assert result.num_windows == 2
    assert len(wrapper.calls) == 2
    first_input = wrapper.calls[0]["input_ids"]
    first_text = tokenizer.decode(first_input, skip_special_tokens=False)
    assert "USER 0 1 END_USER" in first_text
    assert "ASSISTANT 2 3 END_ASSISTANT" in first_text


def test_evaluate_chat_template_perplexity_requires_lengths_to_match_window():
    try:
        evaluate_chat_template_perplexity(
            UniformLogitWrapper(vocab_size=11),
            DummyTokenizer(),
            ["0 1 2 3"],
            device=torch.device("cpu"),
            window_length=4,
            prefix_length=1,
            target_length=2,
            stride=1,
        )
    except ValueError as exc:
        assert "prefix_length + target_length" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_engine_evaluate_chat_template_ppl_delegates_to_loaded_components():
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.wrapper = UniformLogitWrapper(vocab_size=13)
    engine.tokenizer = DummyTokenizer()
    engine.device = torch.device("cpu")

    result = engine.evaluate_chat_template_ppl(
        ["0 1 2 3"],
        window_length=4,
        prefix_length=2,
        target_length=2,
        stride=4,
    )

    assert math.isclose(result.ppl, 13.0, rel_tol=1e-6)
    assert engine.wrapper.calls[0]["use_cache"] is False
