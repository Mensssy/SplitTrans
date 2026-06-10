from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = "activation_cosine_similarity.pdf"
VALUE_AGGREGATION = "mean"
PREFILL_XTICK_ROTATION = 30
XTICK_LABEL_STEPS = {
    "a": 3,
    "b": 3,
    "c": 3,
    "d": 3,
}
Y_AXIS_MAX = {
    "a": 1.0,
    "b": 1.1,
    "c": 1.0,
    "d": 1.0,
}
TITLE_FONTSIZE = 18
TICK_FONTSIZE = 18
AXIS_LABEL_FONTSIZE = 19
LINE_MARKER_SIZE = 4.2
LINE_WIDTH = 2.0
SUBPLOT_WSPACE = 0.1


def load_results(filename: str) -> dict:
    with (SCRIPT_DIR / filename).open("r", encoding="utf-8") as f:
        return json.load(f)


def aggregate_rounded(values: list[float]) -> float:
    float_values = [float(value) for value in values]
    if VALUE_AGGREGATION == "max":
        aggregated = max(float_values)
    elif VALUE_AGGREGATION == "mean":
        aggregated = sum(float_values) / len(float_values)
    else:
        raise ValueError('VALUE_AGGREGATION must be "max" or "mean"')

    return round(aggregated, 2)


def prefill_points(results: dict) -> tuple[list[str], list[float]]:
    points = []
    for pair, values in results["prefill_pair_cosine"].items():
        left, right = (int(layer) for layer in pair.split(",", maxsplit=1))
        points.append((left, pair, aggregate_rounded(values)))
    points.sort(key=lambda item: item[0])
    return [pair for _, pair, _ in points], [y for _, _, y in points]


def decode_points(results: dict) -> tuple[list[int], list[float]]:
    points = [
        (int(layer_idx), aggregate_rounded(values))
        for layer_idx, values in results["decode_adjacent_cosine"].items()
    ]
    points.sort(key=lambda item: item[0])
    return [x for x, _ in points], [y for _, y in points]


def numeric_positions(xs: list[int] | list[str]) -> list[int]:
    return list(range(len(xs)))


def set_sparse_xticks(ax: plt.Axes, xs: list[int] | list[str], label_step: int) -> None:
    positions = numeric_positions(xs)
    labels = [str(x) for x in xs]

    step = max(1, label_step)
    tick_indices = list(range(0, len(xs), step))

    ax.set_xticks(
        [positions[idx] for idx in tick_indices],
        labels=[labels[idx] for idx in tick_indices],
    )


def style_axis(
    ax: plt.Axes,
    xs: list[int] | list[str],
    xtick_rotation: int = 0,
    xtick_label_step: int = 1,
    y_max: float = 1.0,
) -> None:
    ax.set_ylim(0, y_max)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    set_sparse_xticks(ax, xs, xtick_label_step)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=1.1, colors="black")
    ax.tick_params(axis="x", rotation=xtick_rotation)
    ax.grid(axis="y", linestyle="--", linewidth=0.9, color="#b0b0b0", alpha=0.75)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.1)


def plot_line(
    ax: plt.Axes,
    xs: list[int] | list[str],
    ys: list[float],
    title: str,
    color: str,
    xtick_rotation: int = 0,
    xtick_label_step: int = 1,
    y_max: float = 1.0,
) -> None:
    plot_xs = numeric_positions(xs)
    ax.plot(
        plot_xs,
        ys,
        marker="o",
        markersize=LINE_MARKER_SIZE,
        linewidth=LINE_WIDTH,
        color=color,
    )
    ax.set_title(title, fontsize=TITLE_FONTSIZE)
    style_axis(
        ax,
        xs,
        xtick_rotation=xtick_rotation,
        xtick_label_step=xtick_label_step,
        y_max=y_max,
    )


def hide_y_ticks(ax: plt.Axes) -> None:
    ax.tick_params(axis="y", left=False, labelleft=False)


def main() -> None:
    os.chdir(SCRIPT_DIR)

    glm_results = load_results("output/glm_activation_cosine_results.json")
    qwen_results = load_results("output/qwen_activation_cosine_results.json")

    panels = [
        (
            *prefill_points(glm_results),
            "a) GLM Prefill",
            "#1f77b4",
            PREFILL_XTICK_ROTATION,
            XTICK_LABEL_STEPS["a"],
            Y_AXIS_MAX["a"],
        ),
        (
            *prefill_points(qwen_results),
            "b) Qwen Prefill",
            "#2ca02c",
            PREFILL_XTICK_ROTATION,
            XTICK_LABEL_STEPS["b"],
            Y_AXIS_MAX["b"],
        ),
        (
            *decode_points(glm_results),
            "c) GLM Decode",
            "#d62728",
            0,
            XTICK_LABEL_STEPS["c"],
            Y_AXIS_MAX["c"],
        ),
        (
            *decode_points(qwen_results),
            "d) Qwen Decode",
            "#9467bd",
            0,
            XTICK_LABEL_STEPS["d"],
            Y_AXIS_MAX["d"],
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.7))
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.28, top=0.84, wspace=SUBPLOT_WSPACE)

    for ax, (xs, ys, title, color, xtick_rotation, xtick_label_step, y_max) in zip(
        axes, panels
    ):
        plot_line(ax, xs, ys, title, color, xtick_rotation, xtick_label_step, y_max)
    for ax in axes[1:]:
        hide_y_ticks(ax)

    fig.supxlabel("Layer Index / Pair", fontsize=AXIS_LABEL_FONTSIZE)
    fig.supylabel("Cosine Similarity", fontsize=AXIS_LABEL_FONTSIZE)

    plt.savefig(OUTPUT_FILE, dpi=600)


if __name__ == "__main__":
    main()
