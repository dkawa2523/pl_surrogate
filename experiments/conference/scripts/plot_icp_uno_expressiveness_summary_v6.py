"""One-slide, non-specialist summary of Dimension-UNO vs SDF-UNO expressiveness.

The figure uses one completed controlled-path experiment and connects three
pieces of direct evidence in reading order:

    physical layout -> actual model representation -> checkpoint prediction

It is intentionally separate from model/training code and from v3-v5 figure
suites.  No deformed-layout simulation truth exists, so the output panel shows
model responsiveness rather than accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patches
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3
from experiments.conference.scripts import plot_icp_uno_structural_support_suite_v4 as v4


DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_expressiveness_summary_v6"

BLUE = v3.BLUE
ORANGE = v3.ORANGE
GREEN = v3.GREEN
INK = v3.INK
MID = v3.MID
LIGHT = v3.LIGHT
XLIGHT = v3.XLIGHT
GRID = v3.GRID
WHITE = v3.WHITE


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--max-shift-cm", type=float, default=2.5)
    parser.add_argument("--shift-step-px", type=int, default=2)
    parser.add_argument("--support-stride", type=int, default=4)
    parser.add_argument("--support-z-min-cm", type=float, default=13.0)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=20)
    return parser.parse_args()


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    return v3._save(fig, out_dir, stem)


def _selected_indexes(shifts: np.ndarray) -> list[int]:
    targets = (0.0, 1.3, 2.5)
    result = [int(np.argmin(np.abs(np.asarray(shifts, dtype=np.float64) - value))) for value in targets]
    if len(set(result)) != 3:
        raise ValueError("three distinct controlled layouts are required")
    return result


def _coil_crop(data: dict[str, Any], padding_cm: float = 1.1) -> tuple[slice, slice]:
    union = np.max(np.stack([np.max(stack, axis=0) for stack in data["stacks"]]), axis=0) > 0.5
    rows, columns = np.where(union)
    spacing = float(data["grid_spacing_cm"])
    padding = int(np.ceil(padding_cm / spacing))
    return (
        slice(max(int(rows.min()) - padding, 0), min(int(rows.max()) + padding + 1, union.shape[0])),
        slice(max(int(columns.min()) - padding, 0), min(int(columns.max()) + padding + 1, union.shape[1])),
    )


def _layout_rgb(stack: np.ndarray, middle_slot: int) -> np.ndarray:
    result = np.ones((*stack.shape[1:], 3), dtype=np.float64)
    fixed = np.max(np.delete(stack, middle_slot, axis=0), axis=0) > 0.5
    moving = stack[middle_slot] > 0.5
    fixed_color = np.asarray([0.36, 0.40, 0.48], dtype=np.float64)
    moving_color = np.asarray(colors.to_rgb(ORANGE), dtype=np.float64)
    result[fixed] = fixed_color
    result[moving] = moving_color
    return result


def _triplet_insets(
    axis: plt.Axes,
    *,
    title: str,
    indexes: list[int],
    shifts: np.ndarray,
    draw: Any,
) -> None:
    axis.set_axis_off()
    axis.set_title(title, loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=2)
    widths = (0.305, 0.305, 0.305)
    lefts = (0.00, 0.347, 0.694)
    for left, width, index in zip(lefts, widths, indexes, strict=True):
        inset = axis.inset_axes([left, 0.17, width, 0.72])
        draw(inset, index)
        inset.set_title(f"{float(shifts[index]):.1f} cm", fontsize=8.9, color=INK, pad=1.5)


def _plot_physical_triplet(
    axis: plt.Axes,
    data: dict[str, Any],
    indexes: list[int],
    row_slice: slice,
    column_slice: slice,
) -> None:
    r = np.asarray(data["r"], dtype=np.float64)[column_slice]
    z = np.asarray(data["z"], dtype=np.float64)[row_slice]
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]

    def draw(inset: plt.Axes, index: int) -> None:
        rgb = _layout_rgb(np.asarray(data["stacks"][index]), int(data["middle_slot"]))
        inset.imshow(
            rgb[row_slice, column_slice],
            origin="lower",
            extent=extent,
            interpolation="nearest",
            aspect="equal",
        )
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_color(LIGHT)
            spine.set_linewidth(1.0)

    _triplet_insets(
        axis,
        title="1. Same physical layouts",
        indexes=indexes,
        shifts=np.asarray(data["shifts"]),
        draw=draw,
    )
    axis.text(
        0.5,
        0.01,
        "orange = translated middle coil",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.6,
        color=MID,
    )


def _dimension_input_cards(axis: plt.Axes, data: dict[str, Any], indexes: list[int]) -> None:
    axis.set_axis_off()
    axis.set_title("2. What Dimension-UNO receives", loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=2)
    box = patches.FancyBboxPatch(
        (0.18, 0.27),
        0.64,
        0.50,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        transform=axis.transAxes,
        facecolor="#EAF3F9",
        edgecolor=BLUE,
        linewidth=2.0,
    )
    axis.add_patch(box)
    axis.text(0.5, 0.64, "ALL 26 LAYOUTS", transform=axis.transAxes, ha="center", fontsize=9.0, color=MID, fontweight="bold")
    axis.text(0.5, 0.50, "same input", transform=axis.transAxes, ha="center", fontsize=14.0, color=BLUE, fontweight="bold")
    axis.text(0.5, 0.37, "7 fixed numbers", transform=axis.transAxes, ha="center", fontsize=9.5, color=INK)
    axis.text(
        0.5,
        0.02,
        "26 tested layouts  →  1 distinct input",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=10.7,
        color=BLUE,
        fontweight="bold",
    )


def _sdf_input_triplet(
    axis: plt.Axes,
    data: dict[str, Any],
    indexes: list[int],
    row_slice: slice,
    column_slice: slice,
) -> None:
    r = np.asarray(data["r"], dtype=np.float64)[column_slice]
    z = np.asarray(data["z"], dtype=np.float64)[row_slice]
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    spacing = float(data["grid_spacing_cm"])
    sdf_maps = [np.asarray(data["feature_maps"][index]["part_sdf_union"], dtype=np.float64) * spacing for index in indexes]
    limit = max(2.0, float(np.percentile(np.abs(np.stack([values[row_slice, column_slice] for values in sdf_maps])), 92.0)))

    def draw(inset: plt.Axes, index: int) -> None:
        local = indexes.index(index)
        values = sdf_maps[local][row_slice, column_slice]
        inset.imshow(
            values,
            origin="lower",
            extent=extent,
            cmap="coolwarm",
            norm=colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
            interpolation="nearest",
            aspect="equal",
        )
        inset.contour(r, z, values, levels=[0.0], colors=[INK], linewidths=0.85)
        inset.set_xticks([])
        inset.set_yticks([])
        for spine in inset.spines.values():
            spine.set_color(LIGHT)
            spine.set_linewidth(1.0)

    _triplet_insets(
        axis,
        title="2. What SDF-UNO receives",
        indexes=indexes,
        shifts=np.asarray(data["shifts"]),
        draw=draw,
    )
    axis.text(
        0.5,
        0.115,
        "spatial color map = distance to the coils",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=MID,
    )
    axis.text(
        0.5,
        0.01,
        "26 tested layouts  →  26 distinct spatial inputs",
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=10.7,
        color=ORANGE,
        fontweight="bold",
    )


def _profile_changes(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    profiles = np.asarray(data["inference"]["sdf_profiles"], dtype=np.float64)
    denominator = np.maximum(np.abs(profiles[0]), 1.0e-30)
    changes = 100.0 * (profiles - profiles[0][None]) / denominator[None]
    return np.asarray(data["inference"]["radial_centers"], dtype=np.float64), changes


def _output_panel(
    axis: plt.Axes,
    *,
    model: str,
    data: dict[str, Any],
    indexes: list[int],
    y_limits: tuple[float, float],
) -> None:
    radii, sdf_changes = _profile_changes(data)
    shifts = np.asarray(data["shifts"], dtype=np.float64)
    line_colors = (MID, "#E69F00", ORANGE)
    line_styles = ("--", "-", "-")
    markers = (None, "s", "o")
    axis.axhline(0.0, color=INK, linewidth=1.0, linestyle=":")
    if model == "dimension":
        for color, style, marker, index in zip(line_colors, line_styles, markers, indexes, strict=True):
            axis.plot(
                radii,
                np.zeros_like(radii),
                color=color,
                linewidth=2.0,
                linestyle=style,
                marker=marker,
                markersize=3.5,
                label=f"{shifts[index]:.1f} cm",
            )
        axis.text(
            0.5,
            0.80,
            "all predictions overlap\n0% response",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=10.6,
            color=BLUE,
            fontweight="bold",
            bbox={"facecolor": WHITE, "edgecolor": BLUE, "boxstyle": "round,pad=0.35", "alpha": 0.95},
        )
    else:
        for color, style, marker, index in zip(line_colors, line_styles, markers, indexes, strict=True):
            axis.plot(
                radii,
                sdf_changes[index],
                color=color,
                linewidth=2.1 if index != indexes[-1] else 2.7,
                linestyle=style,
                marker=marker,
                markersize=3.6,
                label=f"{shifts[index]:.1f} cm",
            )
        axis.text(
            0.04,
            0.08,
            "prediction changes\nwith geometry",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=10.2,
            color=ORANGE,
            fontweight="bold",
            bbox={"facecolor": WHITE, "edgecolor": ORANGE, "boxstyle": "round,pad=0.30", "alpha": 0.92},
        )
    model_label = "SDF" if model == "sdf" else "Dimension"
    axis.set_title(f"3. What {model_label}-UNO predicts", loc="left", fontsize=11.3, fontweight="bold", color=INK, pad=4)
    axis.set_xlabel("Wafer radius  (cm)")
    axis.set_ylabel("Predicted Bohm-flux change  (%)")
    axis.set_xlim(float(np.min(radii)), float(np.max(radii)))
    axis.set_ylim(*y_limits)
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.legend(frameon=False, loc="lower right" if model == "dimension" else "upper left", fontsize=8.0, ncol=1, title="middle-coil shift", title_fontsize=8.0)


def _arrow(fig: plt.Figure, x_start: float, x_end: float, y: float, color: str) -> None:
    arrow = patches.FancyArrowPatch(
        (x_start, y),
        (x_end, y),
        transform=fig.transFigure,
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.8,
        color=color,
    )
    fig.add_artist(arrow)


def _plot_summary(out_dir: Path, data: dict[str, Any]) -> list[str]:
    indexes = _selected_indexes(np.asarray(data["shifts"], dtype=np.float64))
    row_slice, column_slice = _coil_crop(data)
    _, changes = _profile_changes(data)
    selected_values = changes[indexes]
    low = min(-1.0, float(np.min(selected_values)))
    high = max(1.0, float(np.max(selected_values)))
    padding = 0.10 * (high - low)
    y_limits = (low - padding, high + padding)

    fig = plt.figure(figsize=(13.333, 7.5))
    grid = fig.add_gridspec(
        2,
        3,
        left=0.075,
        right=0.975,
        top=0.79,
        bottom=0.12,
        width_ratios=[1.0, 1.0, 1.13],
        hspace=0.52,
        wspace=0.24,
    )
    fig.text(0.055, 0.975, "Geometry representation determines what UNO can respond to", fontsize=19.0, fontweight="bold", va="top", color=INK)
    fig.text(
        0.055,
        0.922,
        "Actual checkpoint experiment: move one coil while all seven Dimension inputs stay fixed. Read each row from physical layout to input to prediction.",
        fontsize=10.5,
        va="top",
        color=MID,
    )
    fig.text(0.018, 0.675, "DIMENSION-UNO", rotation=90, ha="center", va="center", fontsize=11.8, color=BLUE, fontweight="bold")
    fig.text(0.018, 0.325, "SDF-UNO", rotation=90, ha="center", va="center", fontsize=11.8, color=ORANGE, fontweight="bold")

    dim_geometry = fig.add_subplot(grid[0, 0])
    dim_input = fig.add_subplot(grid[0, 1])
    dim_output = fig.add_subplot(grid[0, 2])
    sdf_geometry = fig.add_subplot(grid[1, 0])
    sdf_input = fig.add_subplot(grid[1, 1])
    sdf_output = fig.add_subplot(grid[1, 2])

    _plot_physical_triplet(dim_geometry, data, indexes, row_slice, column_slice)
    _dimension_input_cards(dim_input, data, indexes)
    _output_panel(dim_output, model="dimension", data=data, indexes=indexes, y_limits=y_limits)
    _plot_physical_triplet(sdf_geometry, data, indexes, row_slice, column_slice)
    _sdf_input_triplet(sdf_input, data, indexes, row_slice, column_slice)
    _output_panel(sdf_output, model="sdf", data=data, indexes=indexes, y_limits=y_limits)

    _arrow(fig, 0.342, 0.370, 0.650, BLUE)
    _arrow(fig, 0.653, 0.681, 0.650, BLUE)
    _arrow(fig, 0.342, 0.370, 0.300, ORANGE)
    _arrow(fig, 0.653, 0.681, 0.300, ORANGE)

    fig.text(
        0.055,
        0.045,
        "Expressiveness result: Dimension-UNO cannot react to this missing geometry coordinate; SDF-UNO can. Responsiveness is not an accuracy guarantee—no simulation truth exists for the deformed layouts.",
        fontsize=9.2,
        color=MID,
    )
    return _save(fig, out_dir, "uno_expressiveness_shape_to_input_to_prediction")


def _write_report(out_dir: Path, data: dict[str, Any], generated: list[str]) -> None:
    indexes = _selected_indexes(np.asarray(data["shifts"], dtype=np.float64))
    radii, changes = _profile_changes(data)
    summary = {
        "figure_question": "Can a non-specialist see why the two UNO models respond differently to the same geometry change?",
        "direct_evidence_chain": ["physical layout", "actual model input", "completed-checkpoint wafer prediction"],
        "anchor_case": data["row"]["case_id"],
        "selected_middle_coil_shifts_cm": [float(data["shifts"][index]) for index in indexes],
        "full_controlled_path": {
            "physical_layouts": int(len(data["shifts"])),
            "dimension_distinct_inputs": 1,
            "sdf_distinct_inputs": int(data["distinct_sdf_states"]),
        },
        "endpoint_sdf_predicted_wafer_change_pct": {
            "minimum_radial_bin": float(np.min(changes[-1])),
            "maximum_radial_bin": float(np.max(changes[-1])),
            "radial_bin_count": int(radii.size),
        },
        "dimension_predicted_change_pct": 0.0,
        "required_caveat": "No simulation truth exists for the deformed layouts; the figure demonstrates representation-dependent responsiveness, not accuracy.",
        "generated_files": generated,
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    readme = """# UNO expressiveness summary v6

## Recommended use

Use this as the first and main figure for a general conference audience. It combines the strongest parts of the earlier figures into one evidence chain:

1. the same physical coil layouts are shown for both models;
2. Dimension-UNO receives the same seven-number vector, while SDF-UNO receives different spatial fields;
3. the completed Dimension checkpoint predicts no change, while the completed SDF checkpoint changes its wafer prediction.

The intended conclusion is **representation-dependent responsiveness**, not SDF interpolation or prediction accuracy. Training-support figures such as v5 P/N should follow only if the audience needs the interpolation/extrapolation discussion.

## Reproduce

```powershell
.\\.venv-torch\\Scripts\\python.exe experiments\\conference\\scripts\\plot_icp_uno_expressiveness_summary_v6.py
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    v3._style()
    data = v4._prepare(args)
    generated = _plot_summary(out_dir, data)
    _write_report(out_dir, data, generated)
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
