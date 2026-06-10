from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_FILE = "decode_predictor_cosine_similarity.png"
DEFAULT_GLM_RESULTS = "output/glm_decode_predictor_cosine_results.json"
DEFAULT_QWEN_RESULTS = "output/qwen_decode_predictor_cosine_results.json"
RAW_COLOR = "#8a8a8a"
PREDICTOR_COLORS = {
    "glm": "#d62728",
    "qwen": "#9467bd",
}
XTICK_LABEL_STEP = 1
Y_AXIS_MAX = 1.0
TITLE_FONTSIZE = 17
TICK_FONTSIZE = 17
AXIS_LABEL_FONTSIZE = 18
LEGEND_FONTSIZE = 17
SUBPLOT_WSPACE = 0.1


def load_results(filename: str) -> dict:
    with (SCRIPT_DIR / filename).open("r", encoding="utf-8") as f:
        return json.load(f)


def decode_layers(results: dict) -> list[int]:
    layers = [int(layer_idx) for layer_idx in results["config"]["decode_layers"]]
    if len(layers) != 2:
        raise ValueError(f"expected exactly two decode layers, got {layers}")
    return layers


def aggregate(values: list[float], method: str) -> float:
    if not values:
        raise ValueError("cannot aggregate an empty value list")
    float_values = [float(value) for value in values]
    if method == "mean":
        value = sum(float_values) / len(float_values)
    elif method == "max":
        value = max(float_values)
    else:
        raise ValueError('aggregation method must be "mean" or "max"')
    return round(value, 2)


def decode_points(
    results: dict,
    *,
    layer_idx: int,
    predictor_aggregation: str,
) -> tuple[list[int], list[float], list[float]]:
    points = []
    layer_key = str(layer_idx)
    for input_result in results["per_input"]:
        if layer_key not in input_result["layers"]:
            raise ValueError(f"layer {layer_idx} is not available in input_idx={input_result['input_idx']}")
        metrics = input_result["layers"][layer_key]
        raw_value = aggregate(metrics["adjacent_decode_cosine"], "mean")
        predictor_value = aggregate(metrics["predictor_cosine"], predictor_aggregation)
        points.append((int(input_result["input_idx"]), raw_value, predictor_value))
    points.sort(key=lambda item: item[0])
    return [x for x, _, _ in points], [raw for _, raw, _ in points], [pred for _, _, pred in points]


def numeric_positions(xs: list[int]) -> list[int]:
    return list(range(len(xs)))


def set_sparse_xticks(ax: plt.Axes, xs: list[int], label_step: int) -> None:
    positions = numeric_positions(xs)
    labels = [str(x) for x in xs]
    step = max(1, label_step)
    tick_indices = list(range(0, len(xs), step))
    ax.set_xticks(
        [positions[idx] for idx in tick_indices],
        labels=[labels[idx] for idx in tick_indices],
    )


def style_axis(ax: plt.Axes, xs: list[int]) -> None:
    ax.set_ylim(0, Y_AXIS_MAX)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    set_sparse_xticks(ax, xs, XTICK_LABEL_STEP)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=1.1, colors="black")
    ax.grid(axis="y", linestyle="--", linewidth=0.9, color="#b0b0b0", alpha=0.75)
    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1.1)


def hide_y_ticks(ax: plt.Axes) -> None:
    ax.tick_params(axis="y", left=False, labelleft=False)


def plot_panel(
    ax: plt.Axes,
    *,
    xs: list[int],
    raw_values: list[float],
    predictor_values: list[float],
    title: str,
    predictor_color: str,
) -> None:
    plot_xs = numeric_positions(xs)
    ax.plot(
        plot_xs,
        raw_values,
        marker="o",
        markersize=4.2,
        linewidth=2.0,
        color=RAW_COLOR,
        label="Origin",
    )
    ax.plot(
        plot_xs,
        predictor_values,
        marker="o",
        markersize=4.2,
        linewidth=2.0,
        color=predictor_color,
        label="Predictor",
    )
    ax.set_title(title, fontsize=TITLE_FONTSIZE)
    style_axis(ax, xs)
    ax.legend(loc="lower right", fontsize=LEGEND_FONTSIZE, frameon=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot decode adjacent-step cosine and predictor cosine curves. "
            "Adjacent decode values always use mean aggregation; predictor values use mean or max."
        )
    )
    parser.add_argument("--glm-results", default=DEFAULT_GLM_RESULTS)
    parser.add_argument("--qwen-results", default=DEFAULT_QWEN_RESULTS)
    parser.add_argument("--output-file", default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--predictor-aggregation", choices=["mean", "max"], default="mean")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    os.chdir(SCRIPT_DIR)

    glm_results = load_results(args.glm_results)
    qwen_results = load_results(args.qwen_results)
    glm_layers = decode_layers(glm_results)
    qwen_layers = decode_layers(qwen_results)

    panels = [
        (
            glm_results,
            f"a) GLM Decode L{glm_layers[0]+1}",
            PREDICTOR_COLORS["glm"],
            glm_layers[0],
        ),
        (
            glm_results,
            f"b) GLM Decode L{glm_layers[1]+1}",
            PREDICTOR_COLORS["glm"],
            glm_layers[1],
        ),
        (
            qwen_results,
            f"c) Qwen Decode L{qwen_layers[0]+1}",
            PREDICTOR_COLORS["qwen"],
            qwen_layers[0],
        ),
        (
            qwen_results,
            f"d) Qwen Decode L{qwen_layers[1]+1}",
            PREDICTOR_COLORS["qwen"],
            qwen_layers[1],
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.5))
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.22, top=0.84, wspace=SUBPLOT_WSPACE)
    
    for ax, (results, title, predictor_color, layer_idx) in zip(axes, panels):
        xs, raw_values, predictor_values = decode_points(
            results,
            layer_idx=layer_idx,
            predictor_aggregation=args.predictor_aggregation,
        )
        plot_panel(
            ax,
            xs=xs,
            raw_values=raw_values,
            predictor_values=predictor_values,
            title=title,
            predictor_color=predictor_color,
        )
    for ax in axes[1:]:
        hide_y_ticks(ax)

    fig.supxlabel("Input Sample Index", fontsize=AXIS_LABEL_FONTSIZE)
    fig.supylabel("Cosine Similarity", fontsize=AXIS_LABEL_FONTSIZE)

    output_path = Path(args.output_file)
    plt.savefig(output_path, dpi=600)
    print(f"Saved decode predictor cosine plot to {output_path}")


if __name__ == "__main__":
    main()
