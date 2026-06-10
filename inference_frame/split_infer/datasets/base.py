from __future__ import annotations

from typing import Any, Iterator


class PromptDataset:
    def __iter__(self) -> Iterator[Any]:
        raise NotImplementedError
