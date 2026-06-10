from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Iterator, MutableMapping, Sequence

import torch
from torch import nn

from .logging import get_logger
from .split import SplitPoint


logger = get_logger(__name__)


class SplitModelWrapper:
    """Applies split functions after selected transformer decoder layers."""

    def __init__(self, model: nn.Module, split_points: Sequence[SplitPoint] | None = None):
        self.model = model
        self.layers = self._find_decoder_layers(model)
        self.split_points = list(split_points or [])
        self._split_points_by_layer = self._validate_and_group(self.split_points)
        self.last_split_kwargs: Dict[str, Any] = {}
        logger.info("Configured split points at layers: %s", sorted(self._split_points_by_layer))

    def reset_split_kwargs(self, initial_kwargs: Dict[str, Any] | None = None) -> None:
        self.last_split_kwargs = dict(initial_kwargs or {})
        logger.debug("Reset split kwargs with keys: %s", sorted(self.last_split_kwargs))

    def forward(self, **model_inputs: Any) -> Any:
        if not self._split_points_by_layer:
            return self.model(**model_inputs)

        with self._installed_hooks():
            return self.model(**model_inputs)

    @contextmanager
    def _installed_hooks(self) -> Iterator[None]:
        handles = []
        for layer_idx, split_point in self._split_points_by_layer.items():
            logger.debug("Installing split hook after layer %d", layer_idx)
            handles.append(self.layers[layer_idx].register_forward_hook(self._make_hook(split_point)))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            logger.debug("Removed %d split hooks", len(handles))

    def _make_hook(self, split_point: SplitPoint):
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            hidden_states = self._extract_hidden_states(output)
            split_kwargs = dict(self.last_split_kwargs)
            logger.debug(
                "Running split point at layer %d with hidden_shape=%s kwargs_keys=%s",
                split_point.layer_idx,
                tuple(hidden_states.shape),
                sorted(split_kwargs),
            )

            hidden_states, split_kwargs = split_point.resolved_send_fn(hidden_states, **split_kwargs)
            hidden_states, split_kwargs = split_point.resolved_recv_fn(hidden_states, **split_kwargs)
            if not isinstance(split_kwargs, MutableMapping):
                raise TypeError("send_fn/recv_fn must return kwargs as a mapping")

            self.last_split_kwargs = dict(split_kwargs)
            logger.debug(
                "Finished split point at layer %d with kwargs_keys=%s",
                split_point.layer_idx,
                sorted(self.last_split_kwargs),
            )
            return self._replace_hidden_states(output, hidden_states)

        return hook

    def _validate_and_group(self, split_points: Sequence[SplitPoint]) -> Dict[int, SplitPoint]:
        grouped: Dict[int, SplitPoint] = {}
        layer_count = len(self.layers)
        for split_point in split_points:
            if split_point.layer_idx >= layer_count:
                raise ValueError(
                    f"split layer_idx={split_point.layer_idx} is out of range for model with "
                    f"{layer_count} decoder layers"
                )
            if split_point.layer_idx in grouped:
                raise ValueError(f"duplicate split point for layer_idx={split_point.layer_idx}")
            grouped[split_point.layer_idx] = split_point
            logger.debug("Registered split point for layer %d", split_point.layer_idx)
        return grouped

    @staticmethod
    def _extract_hidden_states(output: Any) -> torch.Tensor:
        if torch.is_tensor(output):
            return output
        if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
            return output[0]
        if hasattr(output, "last_hidden_state") and torch.is_tensor(output.last_hidden_state):
            return output.last_hidden_state
        raise TypeError(f"Unsupported decoder layer output type: {type(output)!r}")

    @staticmethod
    def _replace_hidden_states(output: Any, hidden_states: torch.Tensor) -> Any:
        if torch.is_tensor(output):
            return hidden_states
        if isinstance(output, tuple):
            return (hidden_states, *output[1:])
        if hasattr(output, "last_hidden_state"):
            output.last_hidden_state = hidden_states
            return output
        raise TypeError(f"Unsupported decoder layer output type: {type(output)!r}")

    @staticmethod
    def _find_decoder_layers(model: nn.Module) -> nn.ModuleList:
        candidates = (
            "model.layers",
            "language_model.model.layers",
            "language_model.layers",
            "model.language_model.layers",
            "model.text_model.layers",
            "transformer.h",
            "gpt_neox.layers",
            "decoder.layers",
            "model.decoder.layers",
        )
        for path in candidates:
            value = model
            for part in path.split("."):
                value = getattr(value, part, None)
                if value is None:
                    break
            if isinstance(value, (nn.ModuleList, list, tuple)) and len(value) > 0:
                logger.debug("Found decoder layers at %s", path)
                return value

        for _name, module in model.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 0:
                if all(isinstance(child, nn.Module) for child in module):
                    logger.debug("Found decoder layers by scanning ModuleList")
                    return module

        raise ValueError(
            "Could not locate decoder layers. Supported common layouts include "
            "model.layers, transformer.h, gpt_neox.layers, and decoder.layers."
        )
