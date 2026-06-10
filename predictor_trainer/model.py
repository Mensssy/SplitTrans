from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn


class GRUPredictor(nn.Module):
    def __init__(
        self,
        act_dim: int,
        model_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(act_dim, model_dim)
        self.gru = nn.GRU(
            input_size=model_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bias=True,
            batch_first=True,
            dropout=dropout,
            bidirectional=False,
        )
        self.output_proj = nn.Linear(hidden_dim, act_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, input_len, act_dim]
        x = self.input_proj(x)  # [B, input_len, model_dim]
        output, _ = self.gru(x)  # output: [B, input_len, hidden_dim]
        last_hidden = output[:, -1, :]  # [B, hidden_dim]
        delta = self.output_proj(last_hidden)  # [B, act_dim]
        return delta

    def encode(
        self,
        x: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, seq_len, act_dim]
        x = self.input_proj(x)  # [B, seq_len, model_dim]
        return self.gru(x, hidden)

    def predict_from_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [num_layers, B, hidden_dim]
        last_hidden = hidden[-1]  # [B, hidden_dim]
        return self.output_proj(last_hidden)  # [B, act_dim]


class TransformerPredictor(nn.Module):
    def __init__(
        self,
        act_dim: int,
        input_len: int,
        model_dim: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_len = input_len
        self.input_proj = nn.Linear(act_dim, model_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, input_len, model_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
        )
        self.output_proj = nn.Linear(model_dim, act_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, input_len, act_dim]
        seq_len = x.shape[1]
        if seq_len > self.input_len:
            raise ValueError(f"Input seq_len {seq_len} exceeds configured input_len {self.input_len}")

        x = self.input_proj(x)  # [B, input_len, model_dim]
        x = x + self.pos_embed[:, :seq_len, :]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        output = self.encoder(x, mask=causal_mask)  # [B, input_len, model_dim]
        last_hidden = output[:, -1, :]  # [B, model_dim]
        pred = self.output_proj(last_hidden)  # [B, act_dim]
        return pred


class CacheableCausalSelfAttention(nn.Module):
    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        dropout: float,
        max_cache_len: int,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError(f"model_dim must be divisible by num_heads: {model_dim} % {num_heads} != 0")

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        self.max_cache_len = max_cache_len
        self.q_proj = nn.Linear(model_dim, model_dim)
        self.k_proj = nn.Linear(model_dim, model_dim)
        self.v_proj = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # [B, H, T, D]

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch_size, seq_len, self.model_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, seq_len, model_dim]
        seq_len = x.shape[1]
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask.view(1, 1, seq_len, seq_len), torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return self.out_proj(self._merge_heads(output))

    def step(
        self,
        x: torch.Tensor,
        layer_cache: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        # x: [B, 1, model_dim]
        q = self._split_heads(self.q_proj(x))
        new_k = self._split_heads(self.k_proj(x))
        new_v = self._split_heads(self.v_proj(x))

        if layer_cache is None:
            k = new_k
            v = new_v
        else:
            k = torch.cat([layer_cache["k"], new_k], dim=2)
            v = torch.cat([layer_cache["v"], new_v], dim=2)

        if k.shape[2] > self.max_cache_len:
            k = k[:, :, -self.max_cache_len :, :].contiguous()
            v = v[:, :, -self.max_cache_len :, :].contiguous()

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        output = self.out_proj(self._merge_heads(output))
        return output, {"k": k, "v": v}


class CacheableTransformerBlock(nn.Module):
    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        max_cache_len: int,
    ) -> None:
        super().__init__()
        self.self_attn = CacheableCausalSelfAttention(
            model_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            max_cache_len=max_cache_len,
        )
        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, model_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_output = self.self_attn(x)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x

    def step(
        self,
        x: torch.Tensor,
        layer_cache: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        attn_output, next_layer_cache = self.self_attn.step(x, layer_cache)
        x = self.norm1(x + self.dropout(attn_output))
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x, next_layer_cache


class CacheableTransformerPredictor(nn.Module):
    def __init__(
        self,
        act_dim: int,
        input_len: int,
        model_dim: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_len = input_len
        self.input_proj = nn.Linear(act_dim, model_dim)
        self.blocks = nn.ModuleList(
            [
                CacheableTransformerBlock(
                    model_dim=model_dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                    max_cache_len=input_len,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_proj = nn.Linear(model_dim, act_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, input_len, act_dim]
        seq_len = x.shape[1]
        if seq_len > self.input_len:
            raise ValueError(f"Input seq_len {seq_len} exceeds configured input_len {self.input_len}")

        x = self.input_proj(x)  # [B, seq_len, model_dim]
        for block in self.blocks:
            x = block(x)
        last_hidden = x[:, -1, :]  # [B, model_dim]
        return self.output_proj(last_hidden)  # [B, act_dim]

    def init_cache(self) -> dict[str, Any]:
        return {"layers": [None for _ in self.blocks], "last_hidden": None}

    def encode_step(
        self,
        activation: torch.Tensor,
        cache: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # activation: [B, act_dim]
        if cache is None:
            cache = self.init_cache()

        x = self.input_proj(activation.unsqueeze(1))  # [B, 1, model_dim]
        next_layers: list[dict[str, torch.Tensor]] = []
        for block, layer_cache in zip(self.blocks, cache["layers"]):
            x, next_layer_cache = block.step(x, layer_cache)
            next_layers.append(next_layer_cache)
        return {"layers": next_layers, "last_hidden": x[:, -1, :]}

    def predict_from_cache(self, cache: dict[str, Any]) -> torch.Tensor:
        if cache.get("last_hidden") is None:
            raise ValueError("Cache is empty. Call encode_step() with warmup activations before predicting.")
        return self.output_proj(cache["last_hidden"])
