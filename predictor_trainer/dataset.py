from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def _extract_file_name(sample_meta: Any) -> str:
    if isinstance(sample_meta, str):
        return sample_meta

    if isinstance(sample_meta, dict):
        candidate_keys = (
            "file",
            "file_name",
            "filename",
            "path",
            "relative_path",
            "safetensor_file",
            "safetensors_file",
        )
        for key in candidate_keys:
            value = sample_meta.get(key)
            if isinstance(value, str) and value:
                return value

    raise ValueError("Could not infer safetensors file from metadata entry.")


def load_metadata(metadata_path: str | Path) -> dict[str, Any]:
    metadata_path = Path(metadata_path)
    if metadata_path.suffix == ".jsonl":
        merged: dict[str, Any] = {}
        with metadata_path.open("r", encoding="utf-8") as fp:
            for line_no, line in enumerate(fp, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"metadata jsonl line {line_no} must be a JSON object.")

                if "sample_id" in record and isinstance(record["sample_id"], str):
                    sample_id = record["sample_id"]
                    merged[sample_id] = {k: v for k, v in record.items() if k != "sample_id"}
                    continue

                merged.update(record)

        if not merged:
            raise ValueError("metadata.jsonl is empty.")
        return merged

    with metadata_path.open("r", encoding="utf-8") as fp:
        metadata = json.load(fp)

    if isinstance(metadata, dict):
        return metadata

    raise ValueError("metadata file must be a JSON object or JSONL object stream.")


def build_sample_to_file(metadata: dict[str, Any]) -> dict[str, str]:
    if "samples" in metadata and isinstance(metadata["samples"], dict):
        source = metadata["samples"]
    else:
        source = metadata

    sample_to_file: dict[str, str] = {}
    for sample_id, sample_meta in source.items():
        if not isinstance(sample_id, str):
            continue
        sample_to_file[sample_id] = _extract_file_name(sample_meta)

    if not sample_to_file:
        raise ValueError("No sample-to-file mapping could be built from metadata.")

    return sample_to_file


def build_file_to_samples(sample_to_file: dict[str, str]) -> dict[str, list[str]]:
    file_to_samples: dict[str, list[str]] = defaultdict(list)
    for sample_id, file_name in sample_to_file.items():
        file_to_samples[file_name].append(sample_id)

    return {file_name: sorted(sample_ids) for file_name, sample_ids in file_to_samples.items()}


def get_samples_for_file(
    file_to_samples: dict[str, list[str]],
    file_path: str | Path,
) -> list[str]:
    file_path = Path(file_path)
    candidates = (str(file_path), file_path.name, file_path.as_posix())
    for key in candidates:
        if key in file_to_samples:
            return file_to_samples[key]
    return []


def infer_act_dim(data: dict[str, torch.Tensor], sample_ids: list[str]) -> int:
    for sample_id in sample_ids:
        tensor = data.get(sample_id)
        if tensor is None:
            continue
        if tensor.ndim != 2:
            raise ValueError(f"Sample {sample_id} must have shape [seq_len, act_dim], got {tuple(tensor.shape)}")
        return int(tensor.shape[-1])
    raise ValueError("Could not infer act_dim from the current safetensors data.")


class SingleFileActivationDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str, int]]):
    def __init__(
        self,
        data: dict[str, torch.Tensor],
        sample_ids: list[str],
        input_len: int,
        prediction_target: str = "delta",
        shuffle_subsequences: bool = True,
        seed: int | None = None,
    ) -> None:
        self.data = data
        self.sample_ids = sample_ids
        self.input_len = input_len
        self.prediction_target = prediction_target
        self.index_map: list[tuple[str, int]] = []

        for sample_id in sample_ids:
            if sample_id not in data:
                continue

            tensor = data[sample_id]
            if tensor.ndim != 2:
                raise ValueError(
                    f"Sample {sample_id} must have shape [seq_len, act_dim], got {tuple(tensor.shape)}"
                )

            seq_len = int(tensor.shape[0])
            if seq_len <= input_len:
                continue

            max_start = seq_len - input_len
            for start_idx in range(max_start):
                self.index_map.append((sample_id, start_idx))

        if shuffle_subsequences and self.index_map:
            rng = random.Random(seed)
            rng.shuffle(self.index_map)

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str, int]:
        sample_id, start_idx = self.index_map[index]
        seq = self.data[sample_id][start_idx : start_idx + self.input_len + 1]
        x = seq[: self.input_len]
        if self.prediction_target == "delta":
            y = seq[self.input_len] - seq[self.input_len - 1]
        elif self.prediction_target == "next_activation":
            y = seq[self.input_len]
        else:
            raise ValueError(f"Unsupported prediction_target: {self.prediction_target}")
        return x, y, sample_id, start_idx


class SingleFileActivationSequenceDataset(Dataset[tuple[torch.Tensor, str, int]]):
    def __init__(
        self,
        data: dict[str, torch.Tensor],
        sample_ids: list[str],
        warmup_len: int,
        shuffle_samples: bool = True,
        seed: int | None = None,
    ) -> None:
        self.data = data
        self.index_map: list[str] = []

        for sample_id in sample_ids:
            tensor = data.get(sample_id)
            if tensor is None:
                continue
            if tensor.ndim != 2:
                raise ValueError(
                    f"Sample {sample_id} must have shape [seq_len, act_dim], got {tuple(tensor.shape)}"
                )
            if int(tensor.shape[0]) <= warmup_len:
                continue
            self.index_map.append(sample_id)

        if shuffle_samples and self.index_map:
            rng = random.Random(seed)
            rng.shuffle(self.index_map)

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str, int]:
        sample_id = self.index_map[index]
        seq = self.data[sample_id]
        return seq, sample_id, int(seq.shape[0])


def collate_activation_sequences(
    batch: list[tuple[torch.Tensor, str, int]],
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    sequences, sample_ids, lengths = zip(*batch)
    max_len = max(lengths)
    act_dim = int(sequences[0].shape[-1])
    padded = sequences[0].new_zeros((len(sequences), max_len, act_dim))
    for index, seq in enumerate(sequences):
        padded[index, : seq.shape[0]] = seq
    return padded, list(sample_ids), torch.tensor(lengths, dtype=torch.long)
