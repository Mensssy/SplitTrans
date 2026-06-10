from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


SplitFn = Callable[..., Tuple[Any, Dict[str, Any]]]


def identity_split_fn(hidden_states: Any, **kwargs: Any) -> Tuple[Any, Dict[str, Any]]:
    return hidden_states, dict(kwargs)


@dataclass(frozen=True)
class SplitPoint:
    """A split point after decoder layer `layer_idx`."""

    layer_idx: int
    send_fn: Optional[SplitFn] = None
    recv_fn: Optional[SplitFn] = None

    def __post_init__(self) -> None:
        if self.layer_idx < 0:
            raise ValueError("layer_idx must be non-negative")

    @property
    def resolved_send_fn(self) -> SplitFn:
        return self.send_fn or identity_split_fn

    @property
    def resolved_recv_fn(self) -> SplitFn:
        return self.recv_fn or identity_split_fn

