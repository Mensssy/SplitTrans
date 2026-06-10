from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Iterator

from split_infer.logging import get_logger

from .base import PromptDataset


logger = get_logger(__name__)


class WikiText2PromptDataset(PromptDataset):
    def __init__(
        self,
        *,
        split: str = "test",
        name: str = "wikitext-2-raw-v1",
        streaming: bool = False,
        data_file: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "WikiText2PromptDataset requires the optional dependency 'datasets'. "
                "Install it with: pip install datasets"
            ) from exc

        if data_file is not None:
            data_path = Path(data_file).expanduser()
            if cache_dir is None:
                cache_dir = str(Path(tempfile.gettempdir()) / "split_infer_datasets")
            logger.info(
                "Loading WikiText-2 local parquet data_file=%s split=%s cache_dir=%s",
                data_path,
                split,
                cache_dir,
            )
            self.dataset = load_dataset(
                "parquet",
                data_files={split: str(data_path)},
                split=split,
                streaming=streaming,
                cache_dir=cache_dir,
            )
        else:
            logger.info("Loading WikiText-2 dataset name=%s split=%s streaming=%s", name, split, streaming)
            self.dataset = load_dataset("wikitext", name, split=split, streaming=streaming, cache_dir=cache_dir)

    def __iter__(self) -> Iterator[str]:
        for row in self.dataset:
            text = row.get("text", "")
            if text and text.strip():
                yield text
