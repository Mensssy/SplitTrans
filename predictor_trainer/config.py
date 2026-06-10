from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class TrainingConfig:
    metadata_path: str = "/home/zmx/dev/split_trans/activation_capture/outputs/glm/train/layer33/metadata.json"
    safetensor_dir: str = "/home/zmx/dev/split_trans/activation_capture/outputs/glm/train/layer33/"
    safetensor_paths: list[str] = None
    val_metadata_path: str = "/home/zmx/dev/split_trans/activation_capture/outputs/glm/val/layer33/metadata.json"
    val_safetensor_dir: str = "/home/zmx/dev/split_trans/activation_capture/outputs/glm/val/layer33/"
    val_safetensor_paths: list[str] = None
    
    save_dir: str = "checkpoints/glm/transformer/layer33/"
    train_log_name: str = "train_log.jsonl"
    val_summary_log_name: str = "val_summary.log"

    batch_size: int = 32
    num_workers: int = 0
    pin_memory: bool = True
    torch_num_threads: int = 8
    torch_num_interop_threads: int = 2

    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    num_epochs: int = 20

    input_len: int = 24 # 给predictor的前序激活长度
    prediction_target: str = "next_activation" # "next_activation" "delta"
    model_type: str = "cacheable_transformer"  # "gru", "transformer", or "cacheable_transformer"
    grad_clip: float = 0.8
    gru_model_dim: int = 2048
    gru_hidden_dim: int = 2048
    gru_num_layers: int = 1
    gru_dropout: float = 0.1
    transformer_model_dim: int = 1024
    transformer_num_layers: int = 1
    transformer_num_heads: int = 8
    transformer_ffn_dim: int = 4096
    transformer_dropout: float = 0.1

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    log_interval: int = 3000
    save_every_epoch: bool = True
    checkpoint_save_interval: int = -1
    run_validation: bool = True
    val_every_epoch: bool = True
    save_best_checkpoint: bool = True
    quantization_bits: int = 8
    compression_level: int = 6
    near_zero_thresholds: list[float] = field(default_factory=lambda: [1e-3, 1e-2, 1e-1])
    val_metrics: list[str] = field(
        default_factory=lambda: [
            "delta_mse",
            "cosine_similarity",
            "residual_energy_ratio",
            "residual_l1_ratio",
            # "near_zero_fraction",
            # "quantized_entropy",
            # "bits_per_element",
            # "reconstruction_mse",
        ]
    )
    seed: int = 217

    shuffle_files: bool = True
    shuffle_subsequences: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def resolved_safetensor_paths(self) -> list[Path]:
        if self.safetensor_paths:
            return [Path(path).expanduser().resolve() for path in self.safetensor_paths]

        safetensor_dir = Path(self.safetensor_dir).expanduser().resolve()
        return sorted(safetensor_dir.glob("*.safetensors"))

    def resolved_val_safetensor_paths(self) -> list[Path]:
        if self.val_safetensor_paths:
            return [Path(path).expanduser().resolve() for path in self.val_safetensor_paths]

        val_safetensor_dir = Path(self.val_safetensor_dir).expanduser().resolve()
        return sorted(val_safetensor_dir.glob("*.safetensors"))
