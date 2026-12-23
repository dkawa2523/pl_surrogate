"""Overlay COMSOL truth on the three hidden-geometry UNO profile panels.

This is a standalone conference post-processing script.  It reuses the
geometry construction from the v7 figure and the already validated COMSOL /
UNO wafer profiles from ``uno_three_geometry_comsol_validation_v1``.  It does
not modify training code, checkpoints, COMSOL models, or source datasets.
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
from matplotlib import colors
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7


DEFAULT_COMPARISON = (
    ROOT
    / "reports/icp_conference_materials/uno_three_geometry_comsol_validation_v1/comparison_arrays.npz"
)
DEFAULT_OUT = (
    ROOT
    / "reports/icp_conference_materials/uno_expressiveness_three_freedoms_v8_truth_overlay"
)

NAMES = ("anchor", "unequal_spacing", "individual_size", "individual_height")
DEFORMED = NAMES[1:]
BLACK = "#151A22"
BLUE = v3.BLUE
ORANGE = v3.ORANGE
INK = v3.INK
MID = v3.MID
GRID = v3.GRID
WHITE = v3.WHITE


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--radial-shift-cm", type=float, default=2.5)
    parser.add_argument("--middle-size-factor", type=float, default=1.6)
    parser.add_argument("--axial-shift-cm", type=float, default=1.5)
    return parser.parse_args()


def _prepare_geometry(args: argparse.Namespace) -> dict[str, Any]:
    row, base, r, z, plasma = v7._load_anchor(str(args.anchor_case))
    dr = float(np.median(np.diff(r)))
    dz = float(np.median(np.diff(z)))
    if not np.isclose(dr, dz, rtol=0.0, atol=1.0e-6):
        raise ValueError("expected an isotropic geometry grid")
    active = v3._active_part_indices(base)
    if len(active) != 3:
        raise ValueError(f"expected three active coils, got {active}")
    middle = active[1]

    spacing = base.copy()
    spacing[middle] = v7._shift_mask(
        base[middle], column_shift=int(round(float(args.radial_shift_cm) / dr))
    )
    size = base.copy()
    size[middle] = v7._resize_square(base[middle], float(args.middle_size_factor))
    height = base.copy()
    height[middle] = v7._shift_mask(
        base[middle], row_shift=int(round(float(args.axial_shift_cm) / dz))
    )
    stacks = [base, spacing, size, height]
    for stack, label in zip(stacks, NAMES, strict=True):
        v7._check_no_overlap(stack, active, label)

    return {
        "row": row,
        "r": r,
        "z": z,
        "plasma": plasma,
        "dr": dr,
        "dz": dz,
        "active": active,
        "middle": middle,
        "stacks": stacks,
        "feature_maps": [v3.part_source_maps_from_stack(stack) for stack in stacks],
    }


def _load_profiles(path: Path) -> dict[str, np.ndarray]:
    with np.load(path.resolve(), allow_pickle=False) as pack:
        required = (
            "radial_centers",
            "comsol_wafer_profiles",
            "sdf_wafer_profiles",
            "dimension_wafer_profile",
        )
        missing = [name for name in required if name not in pack.files]
        if missing:
            raise KeyError(f"missing arrays in {path}: {missing}")
        result = {name: np.asarray(pack[name], dtype=np.float64) for name in required}

    radius = result["radial_centers"]
    truth = result["comsol_wafer_profiles"]
    sdf = result["sdf_wafer_profiles"]
    dimension = result["dimension_wafer_profile"]
    if radius.ndim != 1 or truth.shape != sdf.shape or truth.shape != (4, radius.size):
        raise ValueError(
            f"unexpected profile shapes: radius={radius.shape}, truth={truth.shape}, sdf={sdf.shape}"
        )
    if dimension.shape != radius.shape:
        raise ValueError(f"unexpected Dimension profile shape: {dimension.shape}")
    if not all(np.all(np.isfinite(value)) for value in result.values()):
        raise ValueError("profile arrays contain non-finite values")
    return result


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    prediction64 = np.asarray(prediction, dtype=np.float64)
    truth64 = np.asarray(truth, dtype=np.float64)
    return 100.0 * float(np.linalg.norm(prediction64 - truth64)) / max(
        float(np.linalg.norm(truth64)), 1.0e-30
    )


def _profile_panel(
    axis: plt.Axes,
    profiles: dict[str, np.ndarray],
    endpoint_index: int,
    y_limits: tuple[float, float],
    *,
    show_legend: bool,
) -> dict[str, float]:
    radius = profiles["radial_centers"]
    truth = profiles["comsol_wafer_profiles"][endpoint_index] / 1.0e20
    sdf = profiles["sdf_wafer_profiles"][endpoint_index] / 1.0e20
    dimension = profiles["dimension_wafer_profile"] / 1.0e20

    axis.plot(
        radius, truth, color=BLACK, linewidth=2.5, marker="o", markersize=3.3,
        markerfacecolor=WHITE, markeredgewidth=0.9, label="COMSOL truth", zorder=4,
    )
    axis.plot(
        radius, sdf, color=ORANGE, linewidth=2.3, linestyle="--", marker="s",
        markersize=3.0, markevery=2, label="SDF-UNO", zorder=3,
    )
    axis.plot(
        radius, dimension, color=BLUE, linewidth=2.0, linestyle=":", marker="^",
        markersize=3.0, markevery=(1, 2), label="Dimension-UNO", zorder=2,
    )
    axis.set_xlim(float(radius.min()), float(radius.max()))
    axis.set_ylim(*y_limits)
    axis.set_xlabel("Wafer radius r  (cm)")
    axis.set_ylabel(r"Bohm ion flux  ($10^{20}$ m$^{-2}$ s$^{-1}$)")
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=8.3)

    sdf_error = _relative_l2(sdf, truth)
    dimension_error = _relative_l2(dimension, truth)
    axis.text(
        0.03,
        0.05,
        f"profile error:  SDF {sdf_error:.1f}%  |  Dimension {dimension_error:.1f}%",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.2,
        color=INK,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 2.0},
    )
    if show_legend:
        axis.legend(frameon=False, loc="upper left", fontsize=7.9, ncol=1)
    return {"sdf_profile_relative_l2_pct": sdf_error, "dimension_profile_relative_l2_pct": dimension_error}


def _column_titles(args: argparse.Namespace) -> tuple[tuple[str, str], ...]:
    return (
        ("UNEQUAL SPACING", f"middle coil: +{float(args.radial_shift_cm):.1f} cm in r"),
        ("INDIVIDUAL SIZE", f"middle coil: x{float(args.middle_size_factor):.1f} side length"),
        ("INDIVIDUAL HEIGHT", f"middle coil: +{float(args.axial_shift_cm):.1f} cm in z"),
    )


def _shared_y_limits(profiles: dict[str, np.ndarray]) -> tuple[float, float]:
    values = np.concatenate(
        [
            profiles["comsol_wafer_profiles"][1:].ravel(),
            profiles["sdf_wafer_profiles"][1:].ravel(),
            profiles["dimension_wafer_profile"].ravel(),
        ]
    ) / 1.0e20
    low = float(values.min())
    high = float(values.max())
    pad = max(0.05, 0.08 * (high - low))
    return low - pad, high + pad


def _plot_full(
    out_dir: Path,
    data: dict[str, Any],
    profiles: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> tuple[list[str], dict[str, dict[str, float]]]:
    row_slice, column_slice = v7._crop(data)
    spacing = 0.5 * (float(data["dr"]) + float(data["dz"]))
    base_sdf = np.asarray(data["feature_maps"][0]["part_sdf_union"], dtype=np.float64) * spacing
    deltas = []
    for index in (1, 2, 3):
        endpoint = np.asarray(data["feature_maps"][index]["part_sdf_union"], dtype=np.float64) * spacing
        deltas.append((endpoint - base_sdf)[row_slice, column_slice])
    sdf_limit = max(0.2, float(np.percentile(np.abs(np.stack(deltas)), 99.0)))
    y_limits = _shared_y_limits(profiles)

    fig, axes = plt.subplots(3, 3, figsize=(13.7, 8.8))
    fig.subplots_adjust(left=0.078, right=0.925, top=0.79, bottom=0.12, hspace=0.56, wspace=0.31)
    fig.text(
        0.055,
        0.975,
        "Three coil freedoms: absolute wafer distributions with COMSOL truth",
        fontsize=18.5,
        fontweight="bold",
        va="top",
        color=INK,
    )
    fig.text(
        0.055,
        0.923,
        "Only the middle coil changes. Bottom row compares the same 20 radial bins and the same physical scale in all three cases.",
        fontsize=10.4,
        color=MID,
        va="top",
    )

    metrics: dict[str, dict[str, float]] = {}
    for column, (title, subtitle) in enumerate(_column_titles(args)):
        endpoint_index = column + 1
        axes[0, column].text(
            0.5, 1.30, title, transform=axes[0, column].transAxes, ha="center",
            fontsize=11.2, color=INK, fontweight="bold",
        )
        axes[0, column].text(
            0.5, 1.16, subtitle, transform=axes[0, column].transAxes, ha="center",
            fontsize=8.8, color=MID,
        )
        v7._physical_panel(axes[0, column], data, endpoint_index, row_slice, column_slice)
        v7._sdf_delta_panel(
            axes[1, column], data, endpoint_index, row_slice, column_slice, sdf_limit
        )
        metrics[DEFORMED[column]] = _profile_panel(
            axes[2, column], profiles, endpoint_index, y_limits, show_legend=column == 0
        )

    row_labels = (
        "1  PHYSICAL\n   LAYOUT",
        "2  MODEL\n   INPUT",
        "3  ACTUAL WAFER\n   DISTRIBUTION",
    )
    for row, label in enumerate(row_labels):
        axes[row, 0].text(
            -0.29, 0.5, label, transform=axes[row, 0].transAxes, rotation=90,
            ha="center", va="center", fontsize=9.4, color=MID, fontweight="bold",
        )
    axes[0, 0].text(
        0.02,
        0.04,
        "blue dashed = original middle coil\norange = changed middle coil",
        transform=axes[0, 0].transAxes,
        fontsize=7.7,
        color=MID,
        va="bottom",
    )
    colorbar = fig.colorbar(axes[1, 2].images[0], ax=list(axes[1, :]), fraction=0.023, pad=0.02)
    colorbar.set_label("Change in SDF input  (cm)")
    fig.text(
        0.055,
        0.035,
        "COMSOL = simulation truth. Dimension-UNO has the same seven-number input in all three panels, so its blue profile is identical; SDF-UNO receives each changed structure.",
        fontsize=8.8,
        color=MID,
    )
    return v3._save(fig, out_dir, "00_three_geometry_actual_profiles_with_comsol"), metrics


def _plot_profiles_only(
    out_dir: Path,
    profiles: dict[str, np.ndarray],
    args: argparse.Namespace,
) -> list[str]:
    y_limits = _shared_y_limits(profiles)
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.7), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.73, bottom=0.19, wspace=0.20)
    fig.text(
        0.075,
        0.955,
        "Actual wafer distributions for the three changed structures",
        fontsize=18.0,
        fontweight="bold",
        va="top",
        color=INK,
    )
    fig.text(
        0.075,
        0.875,
        r"Absolute Bohm ion flux; COMSOL truth and both UNO checkpoints, 20 equal-area radial bins",
        fontsize=9.8,
        color=MID,
        va="top",
    )
    for column, (title, subtitle) in enumerate(_column_titles(args)):
        axes[column].set_title(f"{title}\n{subtitle}", fontsize=10.3, fontweight="bold", color=INK, pad=9)
        _profile_panel(
            axes[column], profiles, column + 1, y_limits, show_legend=column == 0
        )
        if column:
            axes[column].set_ylabel("")
    fig.text(
        0.985,
        0.035,
        "Shared axes. The Dimension-UNO curve is identical across cases because all seven scalar inputs are unchanged.",
        ha="right",
        fontsize=8.6,
        color=MID,
    )
    return v3._save(fig, out_dir, "01_actual_wafer_profiles_only")


def _write_report(
    out_dir: Path,
    args: argparse.Namespace,
    metrics: dict[str, dict[str, float]],
    generated: list[str],
) -> None:
    summary = {
        "schema": "icp_uno_three_geometry_truth_overlay_v8",
        "anchor_case": str(args.anchor_case),
        "comparison_source": str(args.comparison.resolve()),
        "radial_bins": 20,
        "displayed_quantity": "absolute Bohm ion flux in 1e20 m^-2 s^-1",
        "profile_relative_l2_error_pct": metrics,
        "generated_files": generated,
    }
    (out_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    readme = f"""# Three geometry cases with COMSOL truth overlay

The requested v7-style three-case figure now uses the absolute wafer Bohm-ion-flux distribution in its bottom row.

- x axis: wafer radius `r` in cm
- y axis: absolute Bohm ion flux in `1e20 m^-2 s^-1`
- black solid line: COMSOL 6.4 truth
- orange dashed line: SDF-UNO
- blue dotted line: Dimension-UNO

All three panels use the same radial bins and y-axis limits. The Dimension-UNO curve is identical because its seven scalar inputs are unchanged.

The source profiles are the validated arrays in:

`{args.comparison.resolve()}`

## Reproduce

```powershell
.\\.venv-torch\\Scripts\\python.exe experiments\\conference\\scripts\\plot_icp_uno_three_geometry_truth_overlay_v8.py
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    v3._style()
    data = _prepare_geometry(args)
    profiles = _load_profiles(args.comparison)
    generated, metrics = _plot_full(out_dir, data, profiles, args)
    generated += _plot_profiles_only(out_dir, profiles, args)
    _write_report(out_dir, args, metrics, generated)
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
