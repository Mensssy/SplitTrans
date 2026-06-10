import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = SCRIPT_DIR / "prefill_decode_activations.safetensors"
DEFAULT_OUTPUT_FILE = SCRIPT_DIR / "activation_distribution_points.pdf"
REQUIRED_KEYS = (
    "prefill_layer1",
    "prefill_layer2",
    "decode_layer1_0",
    "decode_layer1_1",
    "decode_layer2_0",
    "decode_layer2_1",
)


def load_activations(input_file: Path) -> dict[str, torch.Tensor]:
    tensors = load_file(str(input_file))
    missing_keys = [key for key in REQUIRED_KEYS if key not in tensors]
    if missing_keys:
        raise KeyError(f"missing required activation tensor(s): {', '.join(missing_keys)}")
    return tensors


def validate_same_shape(left: torch.Tensor, right: torch.Tensor, *, left_name: str, right_name: str) -> None:
    if left.shape != right.shape:
        raise ValueError(
            f"{left_name} and {right_name} must have the same shape, "
            f"got {tuple(left.shape)} and {tuple(right.shape)}"
        )


def flattened_numpy(tensor: torch.Tensor):
    return tensor.float().reshape(-1).cpu().numpy()


def fit_affine_by_hidden(source: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    source = source.float()
    target = target.float()
    reduce_dims = tuple(range(target.ndim - 1))
    source_mean = source.mean(dim=reduce_dims, keepdim=True)
    target_mean = target.mean(dim=reduce_dims, keepdim=True)
    centered_source = source - source_mean
    centered_target = target - target_mean
    variance = centered_source.square().mean(dim=reduce_dims, keepdim=True)
    covariance = (centered_source * centered_target).mean(dim=reduce_dims, keepdim=True)
    scale = covariance / torch.clamp(variance, min=torch.finfo(torch.float32).eps)
    bias = target_mean - scale * source_mean
    return scale, bias


def apply_affine(hidden_states: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return hidden_states.float() * scale.to(device=hidden_states.device) + bias.to(device=hidden_states.device)


def build_plot_data(tensors: dict[str, torch.Tensor]) -> list[tuple[list, list[str], str]]:
    prefill_layer1 = tensors["prefill_layer1"].float()
    prefill_layer2 = tensors["prefill_layer2"].float()
    decode_layer1_0 = tensors["decode_layer1_0"].float()
    decode_layer1_1 = tensors["decode_layer1_1"].float()
    decode_layer2_0 = tensors["decode_layer2_0"].float()
    decode_layer2_1 = tensors["decode_layer2_1"].float()

    validate_same_shape(
        prefill_layer1,
        prefill_layer2,
        left_name="prefill_layer1",
        right_name="prefill_layer2",
    )
    validate_same_shape(
        decode_layer1_0,
        decode_layer1_1,
        left_name="decode_layer1_0",
        right_name="decode_layer1_1",
    )
    validate_same_shape(
        decode_layer2_0,
        decode_layer2_1,
        left_name="decode_layer2_0",
        right_name="decode_layer2_1",
    )

    affine_scale, affine_bias = fit_affine_by_hidden(prefill_layer1, prefill_layer2)
    aligned_prefill_layer1 = apply_affine(prefill_layer1, affine_scale, affine_bias)
    prefill_delta = prefill_layer2 - aligned_prefill_layer1.to(dtype=prefill_layer2.dtype)

    return [
        (
            [flattened_numpy(prefill_layer2), flattened_numpy(prefill_delta)],
            [r"$H_2$", r"$H_2 - H'_1$"],
            "Activation value",
        ),
        (
            [flattened_numpy(decode_layer1_1), flattened_numpy(decode_layer1_1 - decode_layer1_0)],
            [r"$H_1$", r"$H_1 - H_{prev1}$"],
            "Activation value",
        ),
        (
            [flattened_numpy(decode_layer2_1), flattened_numpy(decode_layer2_1 - decode_layer2_0)],
            [r"$H_2$", r"$H_2 - H_{prev2}$"],
            "Activation value",
        ),
    ]


def style_axis(ax: plt.Axes, labels: list[str], *, yscale: str) -> None:
    ax.set_xticks([0.9, 1.1], labels=labels)
    ax.set_xlim(0.72, 1.28)
    ax.set_ylabel("Value", fontsize=16)
    ax.tick_params(axis="both", labelsize=13, width=1.0, colors="black")
    ax.grid(axis="y", linestyle="--", linewidth=0.8, color="#8a8a8a", alpha=0.75)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.1)

    if yscale != "linear":
        ax.set_yscale(yscale)


def plot_distributions(
    panels: list[tuple[list, list[str], str]],
    *,
    output_file: Path,
    yscale: str,
    point_size: float,
    extrema_point_size: float,
    point_alpha: float,
    jitter: float,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3), layout="constrained")
    rng = np.random.default_rng(0)
    x_positions = [0.9, 1.1]

    for ax, (values, labels, _ylabel) in zip(axes, panels):
        for x_position, series in zip(x_positions, values):
            xs = x_position + rng.uniform(-jitter, jitter, size=len(series))
            ax.scatter(
                xs,
                series,
                s=point_size,
                alpha=point_alpha,
                color="#0b4f8a",
                edgecolors="none",
                rasterized=True,
            )
            extrema = [float(np.min(series)), float(np.max(series))]
            ax.scatter(
                [x_position, x_position],
                extrema,
                s=extrema_point_size,
                alpha=1.0,
                color="#d62728",
                edgecolors="none",
                linewidths=0.0,
                zorder=4,
            )
        style_axis(ax, labels, yscale=yscale)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, dpi=600)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot activation distributions from captured safetensors.")
    parser.add_argument("--input-file", type=Path, default=DEFAULT_INPUT_FILE)
    parser.add_argument("--output-file", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--yscale", choices=("linear", "symlog", "log"), default="linear")
    parser.add_argument("--point-size", type=float, default=3.0)
    parser.add_argument("--extrema-point-size", type=float, default=12.0)
    parser.add_argument("--point-alpha", type=float, default=0.55)
    parser.add_argument("--jitter", type=float, default=0.035)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tensors = load_activations(args.input_file.expanduser())
    panels = build_plot_data(tensors)
    plot_distributions(
        panels,
        output_file=args.output_file.expanduser(),
        yscale=args.yscale,
        point_size=args.point_size,
        extrema_point_size=args.extrema_point_size,
        point_alpha=args.point_alpha,
        jitter=args.jitter,
    )
    print(f"Saved activation distribution plot to {args.output_file}")


if __name__ == "__main__":
    main()
