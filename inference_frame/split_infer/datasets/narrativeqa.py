from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Iterator

from split_infer.logging import get_logger

from .base import PromptDataset


logger = get_logger(__name__)


class NarrativeQAPromptDataset(PromptDataset):
    def __init__(
        self,
        *,
        split: str = "test",
        streaming: bool = False,
        data_file: str | None = None,
        cache_dir: str | None = None,
        max_context_length: int = 4096,
    ) -> None:
        if max_context_length <= 0:
            raise ValueError("max_context_length must be positive")

        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "NarrativeQAPromptDataset requires the optional dependency 'datasets'. "
                "Install it with: pip install datasets"
            ) from exc

        self.max_context_length = max_context_length
        if data_file is not None:
            data_path = Path(data_file).expanduser()
            if data_path.is_dir():
                data_files = [str(path) for path in sorted(data_path.glob("*.parquet"))]
                if not data_files:
                    raise ValueError(f"No parquet files found in directory: {data_path}")
            else:
                data_files = str(data_path)
            if cache_dir is None:
                cache_dir = str(Path(tempfile.gettempdir()) / "split_infer_datasets")
            logger.info(
                "Loading NarrativeQA local parquet data_file=%s split=%s cache_dir=%s",
                data_path,
                split,
                cache_dir,
            )
            self.dataset = load_dataset(
                "parquet",
                data_files={split: data_files},
                split=split,
                streaming=streaming,
                cache_dir=cache_dir,
            )
        else:
            logger.info("Loading NarrativeQA dataset split=%s streaming=%s", split, streaming)
            self.dataset = load_dataset("narrativeqa", split=split, streaming=streaming, cache_dir=cache_dir)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for row in self.dataset:
            question = row.get("question") or {}
            document = row.get("document") or {}
            answers = row.get("answers") or row.get("answer") or []
            question_text = question.get("text", "") if isinstance(question, dict) else ""
            context = self._extract_document_text(document)
            answer_texts = [
                answer.get("text", "")
                for answer in answers
                if isinstance(answer, dict) and answer.get("text")
            ]

            yield {
                "text": question_text,
                "answer": answer_texts,
                "context": context[: self.max_context_length],
            }

    @staticmethod
    def _extract_document_text(document: Any) -> str:
        if not isinstance(document, dict):
            return ""
        summary = document.get("summary")
        if isinstance(summary, dict) and isinstance(summary.get("text"), str):
            return summary["text"]
        text = document.get("text")
        if isinstance(text, str):
            return text
        return ""
