import torch
import json

from split_infer.engine import InferenceEngine
from split_infer.generation import greedy_generate


class DummyTokenizer:
    eos_token_id = None
    truncation_side = "right"

    def __call__(
        self,
        prompt,
        return_tensors=None,
        truncation=False,
        max_length=None,
        add_special_tokens=True,
    ):
        token_ids = [int(part) for part in prompt.split()]
        if truncation and max_length is not None:
            if self.truncation_side == "left":
                token_ids = token_ids[-max_length:]
            else:
                token_ids = token_ids[:max_length]
        input_ids = torch.tensor([token_ids], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

    def decode(self, token_ids, skip_special_tokens=True):
        return " ".join(str(int(token_id)) for token_id in token_ids)


class DummyWrapper:
    def __init__(self):
        self.calls = []
        self.reset_count = 0

    def reset_split_kwargs(self):
        self.reset_count += 1

    def forward(self, **model_inputs):
        input_ids = model_inputs["input_ids"]
        self.calls.append(
            {
                "input_len": input_ids.shape[-1],
                "attention_len": model_inputs["attention_mask"].shape[-1],
                "has_cache": model_inputs.get("past_key_values") is not None,
                "has_mm_token_type_ids": "mm_token_type_ids" in model_inputs,
                "mm_len": model_inputs.get("mm_token_type_ids").shape[-1]
                if "mm_token_type_ids" in model_inputs
                else None,
            }
        )
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 10)
        logits[:, -1, 9] = 1
        return type("Output", (), {"logits": logits, "past_key_values": (("cache",),)})()


class ChatTokenizer:
    eos_token_id = None
    truncation_side = "right"

    def __init__(self):
        self.calls = []
        self.template_calls = []

    def __call__(
        self,
        prompt,
        return_tensors=None,
        truncation=False,
        max_length=None,
        add_special_tokens=True,
    ):
        self.calls.append({"prompt": prompt, "add_special_tokens": add_special_tokens})
        token_ids = [1, 2, 3]
        return {"input_ids": torch.tensor([token_ids], dtype=torch.long), "attention_mask": torch.ones(1, 3, dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens=True):
        return "decoded"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        self.template_calls.append(
            {
                "messages": messages,
                "tokenize": tokenize,
                "add_generation_prompt": add_generation_prompt,
                "kwargs": kwargs,
            }
        )
        return "CHAT PROMPT"


class ChatProcessor:
    def __call__(self, text, return_tensors=None):
        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "mm_token_type_ids": torch.zeros_like(input_ids),
        }

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        return_dict=False,
        return_tensors=None,
        add_generation_prompt=False,
        **kwargs,
    ):
        return "CHAT PROMPT"


class NarrativeQATokenizer(DummyTokenizer):
    eos_token_id = None

    def __init__(self):
        self.template_calls = []

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=False,
        tokenize=False,
        return_dict=False,
        return_tensors=None,
        **kwargs,
    ):
        self.template_calls.append(
            {
                "messages": messages,
                "add_generation_prompt": add_generation_prompt,
                "tokenize": tokenize,
                "return_dict": return_dict,
                "return_tensors": return_tensors,
                "kwargs": kwargs,
            }
        )
        input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


def test_greedy_generate_uses_cache_after_first_step():
    wrapper = DummyWrapper()

    greedy_generate(
        wrapper,
        DummyTokenizer(),
        "1 2 3",
        device=torch.device("cpu"),
        max_new_tokens=3,
        use_cache=True,
    )

    assert wrapper.calls == [
        {"input_len": 3, "attention_len": 3, "has_cache": False, "has_mm_token_type_ids": False, "mm_len": None},
        {"input_len": 1, "attention_len": 4, "has_cache": True, "has_mm_token_type_ids": False, "mm_len": None},
        {"input_len": 1, "attention_len": 5, "has_cache": True, "has_mm_token_type_ids": False, "mm_len": None},
    ]
    assert wrapper.reset_count == 1


def test_greedy_generate_can_disable_cache():
    wrapper = DummyWrapper()

    greedy_generate(
        wrapper,
        DummyTokenizer(),
        "1 2",
        device=torch.device("cpu"),
        max_new_tokens=2,
        use_cache=False,
    )

    assert wrapper.calls == [
        {"input_len": 2, "attention_len": 2, "has_cache": False, "has_mm_token_type_ids": False, "mm_len": None},
        {"input_len": 3, "attention_len": 3, "has_cache": False, "has_mm_token_type_ids": False, "mm_len": None},
    ]


def test_greedy_generate_limits_input_and_total_tokens():
    output = greedy_generate(
        DummyWrapper(),
        DummyTokenizer(),
        "1 2 3 4",
        device=torch.device("cpu"),
        max_new_tokens=5,
        max_input_tokens=2,
        max_total_tokens=4,
    )

    assert output == "3 4 9 9"


def test_greedy_generate_can_return_only_new_text():
    output = greedy_generate(
        DummyWrapper(),
        DummyTokenizer(),
        "1 2",
        device=torch.device("cpu"),
        max_new_tokens=2,
        return_full_text=False,
    )

    assert output == "9 9"


def test_engine_generate_can_apply_chat_template():
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.wrapper = DummyWrapper()
    engine.tokenizer = ChatTokenizer()
    engine.device = torch.device("cpu")
    engine.max_input_tokens = None
    engine.max_total_tokens = None
    engine.use_cache = True

    output = engine.generate(
        "hello",
        max_output_tokens=1,
        apply_chat_template=True,
        system_prompt="sys",
        chat_template_kwargs={"enable_thinking": False},
    )

    assert output == "decoded"
    assert engine.tokenizer.template_calls == [
        {
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}],
            "tokenize": False,
            "add_generation_prompt": True,
            "kwargs": {"enable_thinking": False},
        }
    ]
    assert engine.tokenizer.calls[0]["add_special_tokens"] is False


def test_engine_generate_chat_template_uses_processor_inputs_when_available():
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.wrapper = DummyWrapper()
    engine.tokenizer = ChatTokenizer()
    engine.processor = ChatProcessor()
    engine.device = torch.device("cpu")
    engine.max_input_tokens = None
    engine.max_total_tokens = None
    engine.use_cache = True

    engine.generate("hello", max_output_tokens=2, apply_chat_template=True)

    assert engine.wrapper.calls[0]["has_mm_token_type_ids"] is True
    assert engine.wrapper.calls[0]["mm_len"] == 3
    assert engine.wrapper.calls[1]["has_mm_token_type_ids"] is True
    assert engine.wrapper.calls[1]["mm_len"] == 1


def test_engine_write_narrativeqa_predictions_uses_chat_template_and_jsonl(tmp_path):
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.wrapper = DummyWrapper()
    engine.tokenizer = NarrativeQATokenizer()
    engine.device = torch.device("cpu")
    engine.max_input_tokens = None
    engine.max_total_tokens = None
    engine.use_cache = True

    output_file = tmp_path / "predictions.jsonl"
    count = engine.write_narrativeqa_predictions(
        [
            {"text": "Who found the key?", "answer": ["Alice", "A. Smith"], "context": "Alice found the key."},
            {"text": "Ignored?", "answer": ["no"], "context": "ignored"},
        ],
        output_file,
        max_samples=1,
        max_new_tokens=2,
    )

    assert count == 1
    record = json.loads(output_file.read_text(encoding="utf-8").strip())
    assert record == {
        "question": "Who found the key?",
        "answer": ["Alice", "A. Smith"],
        "prediction": "9 9",
    }
    template_call = engine.tokenizer.template_calls[0]
    assert template_call["add_generation_prompt"] is True
    assert template_call["tokenize"] is True
    assert template_call["return_dict"] is True
    assert template_call["return_tensors"] == "pt"
    assert template_call["kwargs"] == {"enable_thinking": False}
    prompt = template_call["messages"][0]["content"]
    assert "Read the following context and answer the question." in prompt
    assert "Give only the final answer." in prompt
    assert "Do not include any explanation, background, or additional text." in prompt
    assert "Context: Alice found the key." in prompt
    assert "Question: Who found the key?" in prompt
