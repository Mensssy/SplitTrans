from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    aliases = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in aliases:
        raise ValueError(f"unsupported predictor dtype: {dtype}")
    return aliases[dtype]


def _find_predictor_trainer_root(checkpoint_path: Path) -> Path:
    for parent in checkpoint_path.resolve().parents:
        if (parent / "model.py").is_file():
            return parent
    raise ValueError(f"could not find predictor_trainer root for checkpoint: {checkpoint_path}")


def _load_gru_model(checkpoint_path: Path, checkpoint: dict[str, Any], act_dim: int) -> torch.nn.Module:
    trainer_root = _find_predictor_trainer_root(checkpoint_path)
    if str(trainer_root) not in sys.path:
        sys.path.insert(0, str(trainer_root))

    from model import GRUPredictor  # type: ignore

    config = checkpoint["config"]
    if config.get("model_type") != "gru":
        raise ValueError(f"checkpoint model_type must be 'gru', got {config.get('model_type')!r}")
    return GRUPredictor(
        act_dim=act_dim,
        model_dim=int(config["gru_model_dim"]),
        hidden_dim=int(config["gru_hidden_dim"]),
        num_layers=int(config["gru_num_layers"]),
        dropout=float(config["gru_dropout"]),
    )


def _load_cacheable_transformer_model(
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    act_dim: int,
) -> torch.nn.Module:
    trainer_root = _find_predictor_trainer_root(checkpoint_path)
    if str(trainer_root) not in sys.path:
        sys.path.insert(0, str(trainer_root))

    from model import CacheableTransformerPredictor  # type: ignore

    config = checkpoint["config"]
    if config.get("model_type") != "cacheable_transformer":
        raise ValueError(f"checkpoint model_type must be 'cacheable_transformer', got {config.get('model_type')!r}")
    return CacheableTransformerPredictor(
        act_dim=act_dim,
        input_len=int(config["input_len"]),
        model_dim=int(config["transformer_model_dim"]),
        num_heads=int(config["transformer_num_heads"]),
        ffn_dim=int(config["transformer_ffn_dim"]),
        num_layers=int(config["transformer_num_layers"]),
        dropout=float(config["transformer_dropout"]),
    )


class StatefulGRUActivationPredictor:
    """Stateful GRU predictor wrapper for decode-time activation prediction."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        act_dim: int,
        device: str | torch.device,
        dtype: str | torch.dtype = torch.bfloat16,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = _resolve_dtype(dtype)
        self.act_dim = int(act_dim)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.hidden: torch.Tensor | None = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device,
        dtype: str | torch.dtype = torch.bfloat16,
    ) -> "StatefulGRUActivationPredictor":
        path = Path(checkpoint_path).expanduser()
        checkpoint = torch.load(path, map_location="cpu")
        act_dim = int(checkpoint["act_dim"])
        model = _load_gru_model(path, checkpoint, act_dim)
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model, act_dim=act_dim, device=device, dtype=dtype)

    def reset(self) -> None:
        self.hidden = None

    def _latest_frame(self, activation: torch.Tensor) -> torch.Tensor:
        if activation.shape[-1] != self.act_dim:
            raise ValueError(f"activation hidden dim {activation.shape[-1]} does not match predictor act_dim={self.act_dim}")
        if activation.ndim == 2:
            return activation
        if activation.ndim == 3:
            return activation[:, -1, :]
        raise ValueError(f"expected activation shape [batch, hidden] or [batch, seq, hidden], got {tuple(activation.shape)}")

    @torch.inference_mode()
    def update(self, activation: torch.Tensor) -> None:
        frame = self._latest_frame(activation).to(device=self.device, dtype=self.dtype)
        _, self.hidden = self.model.encode(frame.unsqueeze(1), self.hidden)

    @torch.inference_mode()
    def warmup(self, activation_history: torch.Tensor) -> None:
        if activation_history.ndim != 3:
            raise ValueError(f"expected activation_history shape [batch, seq, hidden], got {tuple(activation_history.shape)}")
        if activation_history.shape[-1] != self.act_dim:
            raise ValueError(
                f"activation hidden dim {activation_history.shape[-1]} does not match predictor act_dim={self.act_dim}"
            )
        history = activation_history.to(device=self.device, dtype=self.dtype)
        _, self.hidden = self.model.encode(history, None)

    @torch.inference_mode()
    def predict_like(self, reference: torch.Tensor) -> torch.Tensor:
        if self.hidden is None:
            raise ValueError("predictor state is empty; call update() before predict_like()")
        batch_size = reference.shape[0]
        if self.hidden.shape[1] != batch_size:
            raise ValueError(f"predictor batch size {self.hidden.shape[1]} does not match activation batch size {batch_size}")
        pred = self.model.predict_from_hidden(self.hidden)
        if reference.ndim == 3:
            pred = pred.unsqueeze(1)
        return pred.to(device=reference.device, dtype=reference.dtype)


class StatefulTransformerActivationPredictor:
    """Stateful cacheable Transformer predictor wrapper for decode-time activation prediction."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        act_dim: int,
        device: str | torch.device,
        dtype: str | torch.dtype = torch.bfloat16,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = _resolve_dtype(dtype)
        self.act_dim = int(act_dim)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.cache: dict[str, Any] | None = None

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device,
        dtype: str | torch.dtype = torch.bfloat16,
    ) -> "StatefulTransformerActivationPredictor":
        path = Path(checkpoint_path).expanduser()
        checkpoint = torch.load(path, map_location="cpu")
        act_dim = int(checkpoint["act_dim"])
        model = _load_cacheable_transformer_model(path, checkpoint, act_dim)
        model.load_state_dict(checkpoint["model_state_dict"])
        return cls(model, act_dim=act_dim, device=device, dtype=dtype)

    def reset(self) -> None:
        self.cache = None

    def _latest_frame(self, activation: torch.Tensor) -> torch.Tensor:
        if activation.shape[-1] != self.act_dim:
            raise ValueError(f"activation hidden dim {activation.shape[-1]} does not match predictor act_dim={self.act_dim}")
        if activation.ndim == 2:
            return activation
        if activation.ndim == 3:
            return activation[:, -1, :]
        raise ValueError(f"expected activation shape [batch, hidden] or [batch, seq, hidden], got {tuple(activation.shape)}")

    @torch.inference_mode()
    def update(self, activation: torch.Tensor) -> None:
        frame = self._latest_frame(activation).to(device=self.device, dtype=self.dtype)
        self.cache = self.model.encode_step(frame, self.cache)

    @torch.inference_mode()
    def warmup(self, activation_history: torch.Tensor) -> None:
        if activation_history.ndim != 3:
            raise ValueError(f"expected activation_history shape [batch, seq, hidden], got {tuple(activation_history.shape)}")
        if activation_history.shape[-1] != self.act_dim:
            raise ValueError(
                f"activation hidden dim {activation_history.shape[-1]} does not match predictor act_dim={self.act_dim}"
            )
        self.cache = None
        history = activation_history.to(device=self.device, dtype=self.dtype)
        for pos in range(history.shape[1]):
            self.cache = self.model.encode_step(history[:, pos, :], self.cache)

    @torch.inference_mode()
    def predict_like(self, reference: torch.Tensor) -> torch.Tensor:
        if self.cache is None:
            raise ValueError("predictor cache is empty; call warmup() or update() before predict_like()")
        pred = self.model.predict_from_cache(self.cache)
        if pred.shape[0] != reference.shape[0]:
            raise ValueError(f"predictor batch size {pred.shape[0]} does not match activation batch size {reference.shape[0]}")
        if reference.ndim == 3:
            pred = pred.unsqueeze(1)
        return pred.to(device=reference.device, dtype=reference.dtype)
