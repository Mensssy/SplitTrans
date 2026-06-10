from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print the config stored inside a training checkpoint.")
    parser.add_argument("checkpoint_path", type=str, help="Path to the .pt checkpoint file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    if "config" not in checkpoint:
        raise KeyError(f"No 'config' field found in checkpoint: {checkpoint_path}")

    print(json.dumps(checkpoint["config"], ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
