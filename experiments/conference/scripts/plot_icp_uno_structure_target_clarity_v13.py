"""Build direct, conference-ready structure-to-target UNO comparison figures.

This standalone postprocessor reads the completed COMSOL/UNO comparison arrays
from v10.  It does not modify the dataset, checkpoints, training code, or model
inference.  The figures separate three questions that must not be conflated:

1. Which coil geometry was supplied?
2. What absolute wafer-near Bohm-flux profile was predicted?
3. Did the predicted change from the equal-spacing anchor agree with COMSOL?
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "uno_unequal_spacing_left_right_v10"
)
DEFAULT_OUT = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "uno_structure_target_clarity_v13"
)

CASES = ("left", "anchor", "right")
CASE_LABELS = {
    "left": "Middle coil -2.5 cm",
    "anchor": "Original equal spacing",
    "right": "Middle coil +2.5 cm",
}
CASE_SHORT = {"left": "Left", "anchor": "Equal", "right": "Right"}

INK = "#172033"
MID = "#667085"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREY = "#7B8496"
LIGHT = "#D8DDE6"
XLIGHT = "#F3F5F8"
WHITE = "#FFFFFF"
RED = "#A63D40"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 9.8,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 1.0,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    outputs: list[str] = []
    for suffix, options in (("png", {"dpi": 190}), ("pdf", {}), ("svg", {})):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **options)
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.045, 0.982, title, fontsize=19.5, fontweight="bold", va="top", color=INK)
    fig.text(0.045, 0.949, subtitle, fontsize=10.2, va="top", color=MID)


def _clean_axis(axis: plt.Axes) -> None:
    axis.grid(color=LIGHT, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)


def _read(source_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(source_dir / "comparison_arrays.npz", allow_pickle=False) as pack:
        arrays = {key: np.asarray(pack[key]) for key in pack.files}
    summary = json.loads(
        (source_dir / "validation_summary.json").read_text(encoding="utf-8")
    )
    if tuple(np.asarray(arrays["comsol_wafer_profiles"]).shape) != (3, 20):
        raise ValueError("expected left/equal/right COMSOL profiles with 20 radial bins")
    if tuple(np.asarray(arrays["sdf_wafer_profiles"]).shape) != (3, 20):
        raise ValueError("expected left/equal/right SDF profiles with 20 radial bins")
    if int(summary["dimension_distinct_inputs"]) != 1:
        raise ValueError("the dimension-flatness explanation requires one distinct input")
    return arrays, summary


def _draw_structure(
    axis: plt.Axes,
    *,
    case: str,
    geometry_bounds: dict[str, Any],
) -> None:
    bounds = geometry_bounds[case]
    anchor_bounds = geometry_bounds["anchor"]
    z0, z1 = [float(value) for value in bounds["coil_z_bounds_cm"]]
    anchor_middle = [float(value) for value in anchor_bounds["coil_r_bounds_cm"][1]]
    current = [[float(value) for value in pair] for pair in bounds["coil_r_bounds_cm"]]

    if case != "anchor":
        axis.add_patch(
            Rectangle(
                (anchor_middle[0], z0),
                anchor_middle[1] - anchor_middle[0],
                z1 - z0,
                facecolor="none",
                edgecolor=BLUE,
                linewidth=1.8,
                linestyle="--",
                label="Equal-spacing middle coil",
            )
        )
    for index, (r0, r1) in enumerate(current):
        moving = index == 1 and case != "anchor"
        axis.add_patch(
            Rectangle(
                (r0, z0),
                r1 - r0,
                z1 - z0,
                facecolor=ORANGE if moving else GREY,
                edgecolor=INK,
                linewidth=0.6,
                label="Moved middle coil" if moving else None,
            )
        )
    axis.set_xlim(6.8, 18.8)
    axis.set_ylim(16.85, 18.75)
    axis.set_xticks([8, 10, 12, 14, 16, 18])
    axis.set_yticks([17, 18])
    axis.set_xlabel(r"Coil radius $r$  (cm)")
    axis.set_title(CASE_LABELS[case], fontweight="bold")
    axis.set_aspect("equal", adjustable="box")
    _clean_axis(axis)


def _response_error(predicted_delta: np.ndarray, truth_delta: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(truth_delta)), 1.0e-30)
    return 100.0 * float(np.linalg.norm(predicted_delta - truth_delta)) / denominator


def _main_figure(
    out_dir: Path,
    arrays: dict[str, np.ndarray],
    summary: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    radius = np.asarray(arrays["radial_centers"], dtype=np.float64)
    truth = np.asarray(arrays["comsol_wafer_profiles"], dtype=np.float64) / 1.0e20
    sdf = np.asarray(arrays["sdf_wafer_profiles"], dtype=np.float64) / 1.0e20
    dimension = np.asarray(arrays["dimension_wafer_profile"], dtype=np.float64) / 1.0e20
    geometry_bounds = summary["geometry_bounds_qa"]
    anchor_index = 1

    fig = plt.figure(figsize=(14.4, 11.5))
    outer = fig.add_gridspec(
        3,
        3,
        left=0.065,
        right=0.985,
        top=0.875,
        bottom=0.075,
        height_ratios=(0.72, 1.18, 1.22),
        hspace=0.49,
        wspace=0.24,
    )
    _header(
        fig,
        "Coil structure, evaluated target, and actual model response",
        "Same operating condition in all columns. Target = radial Bohm ion-flux profile in the 10 grid layers nearest the wafer, summarized into 20 equal-area radial bins.",
    )

    for column, case in enumerate(CASES):
        axis = fig.add_subplot(outer[0, column])
        _draw_structure(axis, case=case, geometry_bounds=geometry_bounds)
        if column == 0:
            axis.set_ylabel(r"Axial position $z$  (cm)")

    absolute_axes: list[plt.Axes] = []
    for column, case in enumerate(CASES):
        axis = fig.add_subplot(outer[1, column])
        absolute_axes.append(axis)
        axis.plot(radius, truth[column], color=INK, linewidth=2.8, marker="o", markersize=3.2, markerfacecolor=WHITE, label="COMSOL truth")
        axis.plot(radius, dimension, color=BLUE, linewidth=2.3, linestyle=":", marker="^", markersize=3.2, label="Dimension-UNO")
        axis.plot(radius, sdf[column], color=ORANGE, linewidth=2.3, linestyle="--", marker="s", markersize=3.0, label="SDF-UNO")
        axis.set_xlim(float(radius.min()), float(radius.max()))
        axis.set_ylim(1.02, 2.52)
        axis.set_xlabel(r"Wafer radius $r$  (cm)")
        axis.set_title(f"Measured target: {CASE_SHORT[case]} layout", loc="left", fontweight="bold")
        _clean_axis(axis)
        wafer = summary["wafer_response"][case]
        axis.text(
            0.03,
            0.04,
            f"Profile error:  Dimension {float(wafer['dimension_absolute_profile_error_pct']):.1f}%  |  SDF {float(wafer['sdf_absolute_profile_error_pct']):.1f}%",
            transform=axis.transAxes,
            fontsize=8.2,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 1.8},
        )
    absolute_axes[0].set_ylabel(r"Bohm ion flux  ($10^{20}$ m$^{-2}$ s$^{-1}$)")
    handles, labels = absolute_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.54, 0.675), fontsize=8.7)

    metrics: list[dict[str, Any]] = []
    delta_axes: dict[str, plt.Axes] = {}
    for column, case, index in ((0, "left", 0), (2, "right", 2)):
        axis = fig.add_subplot(outer[2, column])
        delta_axes[case] = axis
        truth_delta = truth[index] - truth[anchor_index]
        sdf_delta = sdf[index] - sdf[anchor_index]
        error = _response_error(sdf_delta, truth_delta)
        skill = 100.0 - error
        metrics.append(
            {
                "case": case,
                "sdf_change_error_pct": error,
                "sdf_change_skill_pct": skill,
                "sdf_better_than_unchanged_dimension": bool(error < 100.0),
                "dimension_change_error_pct": 100.0,
            }
        )
        axis.axhline(0.0, color=BLUE, linewidth=2.2, linestyle=":", label="Dimension change = 0")
        axis.plot(radius, truth_delta, color=INK, linewidth=2.8, marker="o", markersize=3.2, markerfacecolor=WHITE, label="COMSOL change")
        axis.plot(radius, sdf_delta, color=ORANGE, linewidth=2.4, linestyle="--", marker="s", markersize=3.0, label="SDF change")
        axis.set_xlim(float(radius.min()), float(radius.max()))
        axis.set_xlabel(r"Wafer radius $r$  (cm)")
        axis.set_title(f"{CASE_LABELS[case]} minus equal spacing", loc="left", fontweight="bold")
        _clean_axis(axis)
        verdict = "NO" if error >= 100.0 else "PARTLY"
        verdict_color = RED if error >= 100.0 else INK
        axis.text(
            0.03,
            0.95,
            f"Did SDF improve on no change?  {verdict}\nSDF change error {error:.0f}%  (no-change reference = 100%)",
            transform=axis.transAxes,
            va="top",
            fontsize=8.6,
            color=verdict_color,
            fontweight="bold" if error >= 100.0 else "normal",
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 2.0},
        )

    delta_limit = 1.12 * max(
        float(np.max(np.abs(axis_values)))
        for index in (0, 2)
        for axis_values in (truth[index] - truth[anchor_index], sdf[index] - sdf[anchor_index])
    )
    for axis in delta_axes.values():
        axis.set_ylim(-delta_limit, delta_limit)
    delta_axes["left"].set_ylabel(r"Bohm-flux change  ($10^{20}$ m$^{-2}$ s$^{-1}$)")

    proof_grid = outer[2, 1].subgridspec(2, 1, hspace=0.58)
    proof_abs = fig.add_subplot(proof_grid[0, 0])
    proof_abs.plot(radius, dimension, color=BLUE, linewidth=2.8)
    proof_abs.set_xlim(float(radius.min()), float(radius.max()))
    proof_abs.set_ylabel("Absolute flux")
    proof_abs.set_title("Why the Dimension change is a flat zero line", loc="left", fontweight="bold")
    proof_abs.text(
        0.03,
        0.08,
        "Left = Equal = Right\n(the same non-flat curve overlaps exactly)",
        transform=proof_abs.transAxes,
        fontsize=8.4,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.92, "pad": 1.8},
    )
    _clean_axis(proof_abs)

    proof_delta = fig.add_subplot(proof_grid[1, 0], sharex=proof_abs)
    proof_delta.axhline(0.0, color=BLUE, linewidth=2.8)
    proof_delta.plot(radius[::3], np.zeros_like(radius[::3]), linestyle="none", marker="o", markersize=3.0, color=BLUE)
    proof_delta.set_ylim(-0.04, 0.04)
    proof_delta.set_yticks([0.0], ["0"])
    proof_delta.set_xlabel(r"Wafer radius $r$  (cm)")
    proof_delta.set_ylabel("Change")
    proof_delta.text(0.03, 0.78, "same prediction - same equal prediction = 0", transform=proof_delta.transAxes, fontsize=8.2)
    _clean_axis(proof_delta)

    left_metric = next(row for row in metrics if row["case"] == "left")
    right_metric = next(row for row in metrics if row["case"] == "right")
    improved_cases = [
        CASE_SHORT[row["case"]]
        for row in metrics
        if row["sdf_better_than_unchanged_dimension"]
    ]
    fig.text(
        0.985,
        0.026,
        (
            "Result: SDF distinguishes and responds to both layouts; it improves on the no-response "
            f"reference for {', '.join(improved_cases) if improved_cases else 'neither shifted case'}. "
            f"Change errors: left {left_metric['sdf_change_error_pct']:.0f}%, right {right_metric['sdf_change_error_pct']:.0f}%."
        ),
        ha="right",
        fontsize=8.5,
        color=MID,
    )
    return _save(fig, out_dir, "00_structure_target_results"), metrics


def _flatness_figure(out_dir: Path, arrays: dict[str, np.ndarray]) -> list[str]:
    radius = np.asarray(arrays["radial_centers"], dtype=np.float64)
    dimension = np.asarray(arrays["dimension_wafer_profile"], dtype=np.float64) / 1.0e20

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.72, bottom=0.17, wspace=0.25)
    fig.text(
        0.03,
        0.975,
        "The Dimension profile is not flat; only its structural difference is zero",
        fontsize=18.0,
        fontweight="bold",
        va="top",
        color=INK,
    )
    fig.text(
        0.03,
        0.885,
        "The individual middle-coil offset is absent from the seven Dimension inputs, so left, equal, and right layouts are evaluated with exactly the same input vector.",
        fontsize=9.6,
        va="top",
        color=MID,
    )

    axes[0].plot(radius, dimension, color=BLUE, linewidth=3.0)
    axes[0].set_xlim(float(radius.min()), float(radius.max()))
    axes[0].set_xlabel(r"Wafer radius $r$  (cm)")
    axes[0].set_ylabel(r"Absolute Bohm flux  ($10^{20}$ m$^{-2}$ s$^{-1}$)")
    axes[0].set_title("A. Absolute Dimension-UNO prediction", loc="left", fontweight="bold")
    axes[0].text(0.04, 0.10, "Three predictions overlap exactly\nand the curve itself varies with radius.", transform=axes[0].transAxes, fontsize=9.2)
    _clean_axis(axes[0])

    axes[1].axhline(0.0, color=BLUE, linewidth=3.0)
    axes[1].plot(radius[::2], np.zeros_like(radius[::2]), linestyle="none", marker="o", color=BLUE, markersize=4.0)
    axes[1].set_xlim(float(radius.min()), float(radius.max()))
    axes[1].set_ylim(-0.05, 0.05)
    axes[1].set_yticks([0.0], ["0"])
    axes[1].set_xlabel(r"Wafer radius $r$  (cm)")
    axes[1].set_ylabel(r"Prediction minus equal prediction")
    axes[1].set_title("B. Structural change from equal spacing", loc="left", fontweight="bold")
    axes[1].text(0.04, 0.78, "Left - Equal = 0\nRight - Equal = 0", transform=axes[1].transAxes, fontsize=9.2)
    _clean_axis(axes[1])

    fig.text(
        0.985,
        0.035,
        r"Same 7-number input $\rightarrow$ same absolute prediction $\rightarrow$ subtraction from the equal case gives a zero line.",
        ha="right",
        fontsize=8.8,
        color=MID,
    )
    return _save(fig, out_dir, "01_why_dimension_change_is_flat")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _args()
    _style()
    source_dir = args.source_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays, summary = _read(source_dir)
    generated, metrics = _main_figure(out_dir, arrays, summary)
    generated += _flatness_figure(out_dir, arrays)
    _write_csv(out_dir / "structural_change_verdict.csv", metrics)

    validation = {
        "schema": "icp_uno_structure_target_clarity_v13",
        "source_dir": str(source_dir.relative_to(ROOT)).replace("\\", "/"),
        "training_changed": bool(summary.get("training_changed", False)),
        "core_model_files_changed": False,
        "dimension_distinct_inputs": int(summary["dimension_distinct_inputs"]),
        "sdf_distinct_inputs": int(summary["sdf_distinct_inputs"]),
        "dimension_flat_line_explanation": "The absolute radial profile is non-flat. The structural delta is identically zero because all three layouts share one Dimension input and therefore one prediction.",
        "physical_validation": {
            row["case"]: {
                "sdf_change_error_pct": row["sdf_change_error_pct"],
                "no_change_reference_error_pct": 100.0,
                "sdf_better_than_no_change": row["sdf_better_than_unchanged_dimension"],
            }
            for row in metrics
        },
        "required_caveat": (
            "Both shifted layouts are external COMSOL validation points, not training data. "
            "Input distinguishability and performance at these two points do not establish accuracy "
            "over the entire unequal-spacing path."
        ),
        "generated_files": generated,
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "README.md").write_text(
        "# Structure-to-target direct comparison\n\n"
        "Standalone postprocessing of completed COMSOL/UNO comparison arrays. The main figure "
        "links each coil layout to the absolute wafer-near Bohm-flux target and then to the "
        "change from equal spacing. The second figure isolates why the Dimension structural "
        "difference is a zero line even though its absolute radial profile is not flat.\n\n"
        "No training data, checkpoint, or core model file is modified.\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
