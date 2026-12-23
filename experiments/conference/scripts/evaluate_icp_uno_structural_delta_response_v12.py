"""Evaluate UNO structural expressiveness with anchor-bias-free response metrics.

This standalone postprocessor uses the completed left/equal/right COMSOL
validation and UNO inference artifacts.  It does not edit training data,
checkpoints, or model code.  Absolute anchor errors are intentionally excluded:
the evaluated quantity is the structural response

    delta y = y(changed geometry) - y(equal-spacing anchor).

The response skill is zero for a model that does not respond to geometry,
100 percent for an exact COMSOL response, and negative when a prediction is
worse than keeping the anchor output unchanged.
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
    / "uno_structural_delta_response_v12"
)

INK = "#172033"
MID = "#667085"
BLUE = "#0072B2"
ORANGE = "#D55E00"
LIGHT = "#D8DDE6"
XLIGHT = "#F3F5F8"
WHITE = "#FFFFFF"
FIELDS = ("ne", "ni", "Te", "phi")
QUANTITIES = (*FIELDS, "Bohm")
FIELD_LABELS = {
    "ne": r"$n_e$",
    "ni": r"$n_i$",
    "Te": r"$T_e$",
    "phi": r"$\phi$",
    "Bohm": "Bohm flux",
}
CASE_LABELS = {"left": "Middle coil -2.5 cm", "right": "Middle coil +2.5 cm"}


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
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    outputs: list[str] = []
    for suffix, options in (("png", {"dpi": 190}), ("pdf", {}), ("svg", {})):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **options)
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.045, 0.975, title, fontsize=20, fontweight="bold", va="top", color=INK)
    fig.text(0.045, 0.925, subtitle, fontsize=10.2, va="top", color=MID)


def _response_error(predicted_delta: np.ndarray, truth_delta: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(truth_delta)), 1.0e-30)
    return 100.0 * float(np.linalg.norm(predicted_delta - truth_delta)) / denominator


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1.0e-30:
        return float("nan")
    return float(np.sum(left * right) / denominator)


def _build_metrics(source_dir: Path) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    response_rows = _read_csv(source_dir / "field_response_metrics.csv")
    with np.load(source_dir / "comparison_arrays.npz", allow_pickle=False) as pack:
        arrays = {key: np.asarray(pack[key]) for key in pack.files}

    result: list[dict[str, Any]] = []
    for case in ("left", "right"):
        for field in FIELDS:
            source = next(
                row
                for row in response_rows
                if row["case"] == case and row["field"] == field
            )
            sdf_error = float(source["sdf_delta_error_rel_comsol_delta_pct"])
            result.append(
                {
                    "case": case,
                    "quantity": field,
                    "comsol_change_rel_anchor_pct": float(
                        source["comsol_change_rel_anchor_pct"]
                    ),
                    "dimension_response_error_pct": 100.0,
                    "sdf_response_error_pct": sdf_error,
                    "dimension_response_skill_pct": 0.0,
                    "sdf_response_skill_pct": 100.0 - sdf_error,
                    "sdf_delta_cosine_with_comsol": float(
                        source["sdf_delta_cosine_with_comsol"]
                    ),
                    "sdf_to_comsol_change_norm_ratio": float(
                        source["sdf_to_comsol_change_norm_ratio"]
                    ),
                }
            )

    truth = np.asarray(arrays["comsol_wafer_profiles"], dtype=np.float64)
    sdf = np.asarray(arrays["sdf_wafer_profiles"], dtype=np.float64)
    anchor_index = 1
    case_indexes = {"left": 0, "right": 2}
    for case, index in case_indexes.items():
        truth_delta = truth[index] - truth[anchor_index]
        sdf_delta = sdf[index] - sdf[anchor_index]
        error = _response_error(sdf_delta, truth_delta)
        result.append(
            {
                "case": case,
                "quantity": "Bohm",
                "comsol_change_rel_anchor_pct": 100.0
                * float(np.linalg.norm(truth_delta))
                / max(float(np.linalg.norm(truth[anchor_index])), 1.0e-30),
                "dimension_response_error_pct": 100.0,
                "sdf_response_error_pct": error,
                "dimension_response_skill_pct": 0.0,
                "sdf_response_skill_pct": 100.0 - error,
                "sdf_delta_cosine_with_comsol": _cosine(sdf_delta, truth_delta),
                "sdf_to_comsol_change_norm_ratio": float(
                    np.linalg.norm(sdf_delta)
                    / max(float(np.linalg.norm(truth_delta)), 1.0e-30)
                ),
            }
        )
    return result, arrays


def _plot_scorecard(
    out_dir: Path,
    rows: list[dict[str, Any]],
    geometry_iou: dict[str, float],
) -> list[str]:
    fig = plt.figure(figsize=(14.2, 6.8))
    grid = fig.add_gridspec(
        1,
        3,
        left=0.055,
        right=0.985,
        top=0.76,
        bottom=0.13,
        width_ratios=(0.85, 1.15, 1.15),
        wspace=0.35,
    )
    _header(
        fig,
        "Structural-response evaluation after cancelling anchor bias",
        "Response skill (%) = 100 - normalized response error (%): 100 is exact COMSOL, 0 equals no structural response, and negative is worse than staying unchanged.",
    )

    representation = fig.add_subplot(grid[0, 0])
    labels = ["Different geometry pairs\nencoded differently", "Shifted layouts with\nnon-zero model response"]
    y = np.arange(2, dtype=float)
    width = 0.34
    dimension = np.asarray([0.0, 0.0])
    sdf = np.asarray([100.0, 100.0])
    dim_bars = representation.barh(
        y - width / 2,
        dimension,
        width,
        color=BLUE,
        edgecolor=INK,
        hatch="//",
        linewidth=0.7,
        label="Dimension-UNO",
    )
    sdf_bars = representation.barh(
        y + width / 2,
        sdf,
        width,
        color=ORANGE,
        edgecolor=INK,
        linewidth=0.7,
        label="SDF-UNO",
    )
    representation.bar_label(dim_bars, labels=["0/3", "0/2"], padding=4, fontsize=9)
    representation.bar_label(sdf_bars, labels=["3/3", "2/2"], padding=4, fontsize=9)
    representation.set_yticks(y, labels)
    representation.invert_yaxis()
    representation.set_xlim(0.0, 116.0)
    representation.set_xlabel("Coverage  (%)")
    representation.set_title("A. Representation and response", loc="left", fontweight="bold")
    representation.grid(axis="x", color=LIGHT, linewidth=0.7)
    representation.spines[["top", "right"]].set_visible(False)
    representation.legend(frameon=False, loc="lower right", fontsize=8.2)
    representation.text(
        0.0,
        -0.16,
        "SDF geometry-to-COMSOL raster IoU: "
        + " / ".join(f"{case} {geometry_iou[case]:.3f}" for case in ("left", "anchor", "right")),
        transform=representation.transAxes,
        fontsize=8.0,
        color=MID,
        va="top",
    )

    for panel, case in enumerate(("left", "right"), start=1):
        axis = fig.add_subplot(grid[0, panel])
        selected = [next(row for row in rows if row["case"] == case and row["quantity"] == q) for q in QUANTITIES]
        skill = np.asarray([float(row["sdf_response_skill_pct"]) for row in selected])
        yq = np.arange(len(QUANTITIES), dtype=float)
        colors = [ORANGE if value < 0.0 else BLUE for value in skill]
        bars = axis.barh(yq, skill, color=colors, edgecolor=INK, linewidth=0.7)
        axis.axvline(0.0, color=INK, linewidth=1.3, linestyle=":")
        for bar, value in zip(bars, skill, strict=True):
            offset = 0.8 if value >= 0.0 else -0.8
            axis.text(
                value + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{value:+.1f}",
                ha="left" if value >= 0.0 else "right",
                va="center",
                fontsize=9.0,
            )
        axis.set_yticks(yq, [FIELD_LABELS[q] for q in QUANTITIES])
        axis.invert_yaxis()
        axis.set_xlim(-28.0, 42.0)
        axis.set_xlabel("Response skill  (%)")
        axis.set_title(
            f"{'B' if case == 'left' else 'C'}. {CASE_LABELS[case]}",
            loc="left",
            fontweight="bold",
        )
        axis.grid(axis="x", color=LIGHT, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        passed = int(np.count_nonzero(skill > 0.0))
        axis.text(
            0.98,
            0.03,
            f"SDF better than no-response: {passed}/5\nDimension-UNO reference: 0/5",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.4,
            color=INK,
        )

    fig.text(
        0.985,
        0.035,
        "The score evaluates physical delta accuracy; representation coverage alone is not an accuracy guarantee.",
        ha="right",
        fontsize=8.4,
        color=MID,
    )
    return _save(fig, out_dir, "00_structural_response_scorecard")


def _plot_bohm_delta_profiles(
    out_dir: Path,
    rows: list[dict[str, Any]],
    arrays: dict[str, np.ndarray],
) -> list[str]:
    radius = np.asarray(arrays["radial_centers"], dtype=np.float64)
    truth = np.asarray(arrays["comsol_wafer_profiles"], dtype=np.float64)
    sdf = np.asarray(arrays["sdf_wafer_profiles"], dtype=np.float64)
    anchor_index = 1
    scale = max(float(np.mean(truth[anchor_index])), 1.0e-30)
    case_indexes = {"left": 0, "right": 2}
    deltas: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for case, index in case_indexes.items():
        deltas[case] = (
            100.0 * (truth[index] - truth[anchor_index]) / scale,
            100.0 * (sdf[index] - sdf[anchor_index]) / scale,
        )
    limit = 1.14 * max(
        float(np.max(np.abs(values)))
        for pair in deltas.values()
        for values in pair
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.73, bottom=0.17, wspace=0.20)
    _header(
        fig,
        "Bohm-flux response to the same left and right structural changes",
        "Only delta from the equal-spacing anchor is plotted; the same normalization and y-axis are used in both panels.",
    )
    for axis, case in zip(axes, ("left", "right"), strict=True):
        truth_delta, sdf_delta = deltas[case]
        metric = next(row for row in rows if row["case"] == case and row["quantity"] == "Bohm")
        axis.axhline(0.0, color=BLUE, linewidth=2.0, linestyle=":", label="Dimension-UNO (no response)")
        axis.plot(radius, truth_delta, color=INK, linewidth=2.8, marker="o", markersize=3.4, markerfacecolor=WHITE, label="COMSOL delta")
        axis.plot(radius, sdf_delta, color=ORANGE, linewidth=2.5, linestyle="--", marker="s", markersize=3.2, label="SDF-UNO delta")
        axis.set_xlim(float(radius.min()), float(radius.max()))
        axis.set_ylim(-limit, limit)
        axis.set_xlabel(r"Wafer radius $r$  (cm)")
        axis.set_title(CASE_LABELS[case], fontweight="bold")
        axis.grid(color=LIGHT, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        text_y = 0.04 if case == "left" else 0.96
        axis.text(
            0.03,
            text_y,
            f"SDF response error {metric['sdf_response_error_pct']:.1f}%\n"
            f"response skill {metric['sdf_response_skill_pct']:+.1f}%\n"
            f"Dimension response error 100.0%",
            transform=axis.transAxes,
            ha="left",
            va="bottom" if case == "left" else "top",
            fontsize=8.8,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 2.0},
        )
    axes[0].set_ylabel(r"Bohm-flux change  (% of mean anchor COMSOL flux)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.54, 0.80), ncol=3, fontsize=8.8)
    fig.text(
        0.985,
        0.04,
        "A positive skill means the predicted structural response is closer to COMSOL than a model that stays unchanged.",
        ha="right",
        fontsize=8.4,
        color=MID,
    )
    return _save(fig, out_dir, "01_bohm_delta_profiles")


def main() -> None:
    args = _args()
    _style()
    source_dir = args.source_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, arrays = _build_metrics(source_dir)
    _write_csv(out_dir / "structural_response_skill.csv", rows)

    validation = json.loads(
        (source_dir / "validation_summary.json").read_text(encoding="utf-8")
    )
    geometry_iou = {
        key: float(value)
        for key, value in validation["comsol_sdf_coil_raster_iou"].items()
    }
    representation_rows = [
        {
            "metric": "different_geometry_pairs_encoded_differently",
            "denominator": 3,
            "dimension_count": 0,
            "sdf_count": 3,
            "dimension_pct": 0.0,
            "sdf_pct": 100.0,
        },
        {
            "metric": "shifted_layouts_with_nonzero_model_response",
            "denominator": 2,
            "dimension_count": 0,
            "sdf_count": 2,
            "dimension_pct": 0.0,
            "sdf_pct": 100.0,
        },
    ]
    _write_csv(out_dir / "representation_response_coverage.csv", representation_rows)

    truth = np.asarray(arrays["comsol_wafer_profiles"], dtype=np.float64)
    sdf = np.asarray(arrays["sdf_wafer_profiles"], dtype=np.float64)
    radius = np.asarray(arrays["radial_centers"], dtype=np.float64)
    anchor_index = 1
    scale = max(float(np.mean(truth[anchor_index])), 1.0e-30)
    profile_rows: list[dict[str, Any]] = []
    for case, index in (("left", 0), ("right", 2)):
        for bin_index, r_value in enumerate(radius):
            profile_rows.append(
                {
                    "case": case,
                    "radial_bin": bin_index,
                    "radius_cm": float(r_value),
                    "comsol_delta_pct_of_mean_anchor": 100.0
                    * float(truth[index, bin_index] - truth[anchor_index, bin_index])
                    / scale,
                    "sdf_delta_pct_of_mean_anchor": 100.0
                    * float(sdf[index, bin_index] - sdf[anchor_index, bin_index])
                    / scale,
                    "dimension_delta_pct_of_mean_anchor": 0.0,
                }
            )
    _write_csv(out_dir / "bohm_delta_profile_bins.csv", profile_rows)

    generated: list[str] = []
    generated += _plot_scorecard(out_dir, rows, geometry_iou)
    generated += _plot_bohm_delta_profiles(out_dir, rows, arrays)

    summary = {
        "schema": "icp_uno_structural_delta_response_v12",
        "source_dir": str(source_dir.relative_to(ROOT)).replace("\\", "/"),
        "training_changed": False,
        "evaluated_cases": ["left", "right"],
        "anchor_case": "equal spacing",
        "response_definition": "delta y = y(changed) - y(equal anchor)",
        "response_error_definition": "100 * ||delta prediction - delta COMSOL|| / ||delta COMSOL||",
        "response_skill_definition": "100 - response error percent",
        "interpretation": {
            "100_pct": "exact COMSOL structural response",
            "0_pct": "same error as a no-response model",
            "negative": "worse than keeping the anchor output unchanged",
        },
        "representation": {
            "dimension_distinguishable_pairs": "0/3",
            "sdf_distinguishable_pairs": "3/3",
            "dimension_nonzero_response_cases": "0/2",
            "sdf_nonzero_response_cases": "2/2",
            "sdf_comsol_geometry_iou": geometry_iou,
        },
        "positive_response_skill_count": {
            case: {
                "Dimension-UNO": "0/5",
                "SDF-UNO": f"{sum(float(row['sdf_response_skill_pct']) > 0.0 for row in rows if row['case'] == case)}/5",
            }
            for case in ("left", "right")
        },
        "required_caveat": "SDF represents and responds to both shifted geometries, but physical response accuracy is validated only for the right shift; the left shift is a failure case under this checkpoint.",
        "generated_files": generated,
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "README.md").write_text(
        "# Anchor-bias-free structural response evaluation\n\n"
        "This standalone postprocessing compares left and right middle-coil shifts using "
        "delta responses relative to the equal-spacing anchor. Absolute anchor accuracy is "
        "not part of the score. A response skill of 0% is the Dimension-UNO no-response "
        "reference; positive values improve on it and negative values do not.\n\n"
        "The evaluation separates structural representation, non-zero responsiveness, and "
        "COMSOL response accuracy. No training data or checkpoint was changed.\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
