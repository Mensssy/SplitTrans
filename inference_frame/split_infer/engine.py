from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from .evaluation import PerplexityResult, evaluate_chat_template_perplexity, evaluate_perplexity
from .generation import greedy_generate
from .inputs import apply_chat_template, build_chat_inputs, should_use_processor
from .logging import get_logger
from .model_wrapper import SplitModelWrapper
from .split import SplitPoint


logger = get_logger(__name__)


NARRATIVEQA_PROMPT_TEMPLATE = (
    "Read the following context and answer the question."
    "Give only the final answer."
    "Do not include any explanation, background, or additional text.\n"
    "Context: {context}\n\n"
    "Question: {question}\n"
)


class InferenceEngine:
    def __init__(
        self,
        model_name_or_path: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype = "auto",
        split_points: Sequence[SplitPoint] | None = None,
        run_load_test: bool = True,
        load_test_prompt: str = "你是谁",
        load_test_max_new_tokens: int = 8,
        use_cache: bool = True,
        max_input_tokens: int | None = None,
        max_total_tokens: int | None = None,
        local_files_only: bool = True,
    ) -> None:
        self.device = self._resolve_device(device)
        self.dtype = self._resolve_dtype(dtype)
        self.use_cache = use_cache
        self.max_input_tokens = max_input_tokens
        self.max_total_tokens = max_total_tokens
        self.local_files_only = local_files_only

        logger.info(
            "Loading tokenizer and model from %s on device=%s dtype=%s local_files_only=%s",
            model_name_or_path,
            self.device,
            self.dtype or "auto",
            self.local_files_only,
        )
        self.config = AutoConfig.from_pretrained(
            model_name_or_path,
            local_files_only=self.local_files_only,
        )
        self.processor = None
        if should_use_processor(self.config):
            logger.info("Loading AutoProcessor for model_type=%s", getattr(self.config, "model_type", None))
            self.processor = AutoProcessor.from_pretrained(
                model_name_or_path,
                local_files_only=self.local_files_only,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            local_files_only=self.local_files_only,
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.debug("Tokenizer pad_token was empty; using eos_token as pad_token")

        model_kwargs = {}
        if self.dtype is not None:
            model_kwargs["dtype"] = self.dtype

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            local_files_only=self.local_files_only,
            **model_kwargs,
        )
        self.model.to(self.device)
        self.model.eval()
        self.wrapper = SplitModelWrapper(self.model, split_points)
        logger.info(
            "Model loaded with %d decoder layers and %d split points",
            len(self.wrapper.layers),
            len(self.wrapper.split_points),
        )

        if run_load_test:
            result = self.generate(load_test_prompt, max_new_tokens=load_test_max_new_tokens)
            logger.info("Load test prompt=%r output=%r", load_test_prompt, result)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        *,
        max_output_tokens: int | None = None,
        max_input_tokens: int | None = None,
        max_total_tokens: int | None = None,
        use_cache: bool | None = None,
        truncation_side: str = "left",
        apply_chat_template: bool = False,
        system_prompt: str | None = None,
        chat_template_kwargs: dict | None = None,
    ) -> str:
        if max_output_tokens is not None:
            max_new_tokens = max_output_tokens
        add_special_tokens = True
        encoded_chat_inputs = None
        if apply_chat_template:
            messages = []
            if system_prompt is not None:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            encoded_chat_inputs = self._build_chat_inputs(messages, chat_template_kwargs=chat_template_kwargs)
            add_special_tokens = False
        logger.info(
            "Generating with max_new_tokens=%d max_input_tokens=%s max_total_tokens=%s use_cache=%s",
            max_new_tokens,
            max_input_tokens if max_input_tokens is not None else self.max_input_tokens,
            max_total_tokens if max_total_tokens is not None else self.max_total_tokens,
            self.use_cache if use_cache is None else use_cache,
        )
        return greedy_generate(
            self.wrapper,
            self.tokenizer,
            prompt,
            device=self.device,
            max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens if max_input_tokens is not None else self.max_input_tokens,
            max_total_tokens=max_total_tokens if max_total_tokens is not None else self.max_total_tokens,
            use_cache=self.use_cache if use_cache is None else use_cache,
            truncation_side=truncation_side,
            add_special_tokens=add_special_tokens,
            encoded_inputs=encoded_chat_inputs,
            eos_token_id=getattr(getattr(self, "model", None), "config", None)
            and getattr(self.model.config, "eos_token_id", None),
        )

    def evaluate_ppl(
        self,
        dataset: Iterable[str],
        *,
        max_length: int,
        stride: int,
        max_samples: int | None = None,
        max_eval_tokens: int | None = None,
        debug: bool = False,
        debug_tokens: int = 100,
        show_progress: bool = True,
    ) -> PerplexityResult:
        return evaluate_perplexity(
            self.wrapper,
            self.tokenizer,
            dataset,
            device=self.device,
            max_length=max_length,
            stride=stride,
            max_samples=max_samples,
            max_eval_tokens=max_eval_tokens,
            debug=debug,
            debug_tokens=debug_tokens,
            show_progress=show_progress,
        )

    def evaluate_chat_template_ppl(
        self,
        dataset: Iterable[str],
        *,
        window_length: int,
        prefix_length: int,
        target_length: int,
        stride: int,
        max_data_length: int | None = None,
        max_samples: int | None = None,
        chat_template_kwargs: dict | None = None,
        debug: bool = False,
        debug_tokens: int = 100,
        show_progress: bool = True,
    ) -> PerplexityResult:
        return evaluate_chat_template_perplexity(
            self.wrapper,
            self.tokenizer,
            dataset,
            device=self.device,
            window_length=window_length,
            prefix_length=prefix_length,
            target_length=target_length,
            stride=stride,
            max_data_length=max_data_length,
            max_samples=max_samples,
            chat_template_kwargs=chat_template_kwargs,
            debug=debug,
            debug_tokens=debug_tokens,
            show_progress=show_progress,
        )

    def write_narrativeqa_predictions(
        self,
        dataset: Iterable[dict[str, Any]],
        output_file: str | Path,
        *,
        max_samples: int | None = None,
        max_new_tokens: int = 64,
        max_input_tokens: int | None = None,
        max_total_tokens: int | None = None,
        use_cache: bool | None = None,
        truncation_side: str = "left",
    ) -> int:
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be positive when provided")

        output_path = Path(output_file).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sample_count = 0
        with output_path.open("w", encoding="utf-8") as handle:
            for row in dataset:
                if max_samples is not None and sample_count >= max_samples:
                    break
                question = str(row.get("text", ""))
                context = str(row.get("context", ""))
                answers = self._normalize_answers(row.get("answer", []))
                prompt = self._build_narrativeqa_prompt(question=question, context=context)
                encoded_inputs = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    enable_thinking=False,
                )
                prediction = greedy_generate(
                    self.wrapper,
                    self.tokenizer,
                    prompt,
                    device=self.device,
                    max_new_tokens=max_new_tokens,
                    max_input_tokens=max_input_tokens if max_input_tokens is not None else self.max_input_tokens,
                    max_total_tokens=max_total_tokens if max_total_tokens is not None else self.max_total_tokens,
                    use_cache=self.use_cache if use_cache is None else use_cache,
                    truncation_side=truncation_side,
                    add_special_tokens=False,
                    encoded_inputs=encoded_inputs,
                    eos_token_id=getattr(getattr(self, "model", None), "config", None)
                    and getattr(self.model.config, "eos_token_id", None),
                    return_full_text=False,
                )
                record = {
                    "question": question,
                    "answer": answers,
                    "prediction": prediction.strip(),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                sample_count += 1

        logger.info("Wrote %d NarrativeQA predictions to %s", sample_count, output_path)
        return sample_count

    def _build_chat_inputs(
        self,
        messages: Sequence[dict[str, str]],
        *,
        chat_template_kwargs: dict | None = None,
        add_generation_prompt: bool = True,
    ) -> dict[str, torch.Tensor]:
        return build_chat_inputs(
            self.tokenizer,
            messages,
            processor=getattr(self, "processor", None),
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        )

    def _apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        *,
        add_generation_prompt: bool,
        chat_template_kwargs: dict | None = None,
    ) -> str:
        return apply_chat_template(
            self.tokenizer,
            messages,
            add_generation_prompt=add_generation_prompt,
            chat_template_kwargs=chat_template_kwargs,
        )

    @staticmethod
    def _build_narrativeqa_prompt(*, question: str, context: str) -> str:
        return NARRATIVEQA_PROMPT_TEMPLATE.format(question=question.strip(), context=context.strip())

    @staticmethod
    def _normalize_answers(answers: Any) -> list[str]:
        if isinstance(answers, str):
            return [answers]
        if isinstance(answers, Sequence):
            return [str(answer) for answer in answers]
        return []

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested, but CUDA is not available")
        return torch.device(device)

    @staticmethod
    def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype | None:
        if isinstance(dtype, torch.dtype):
            return dtype
        if dtype == "auto":
            return None
        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        try:
            return mapping[dtype]
        except KeyError as exc:
            raise ValueError(f"Unsupported dtype: {dtype!r}") from exc
