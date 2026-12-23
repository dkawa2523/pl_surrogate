"""Build focused conference figures for one unequal-spacing ICP geometry.

This standalone post-processing script compares two already available cases:

* the original equal-spacing training layout ``case_g023_op03``; and
* the COMSOL-validated layout obtained by shifting only the middle coil
  +2.5 cm in the radial direction.

It reads completed COMSOL-validation and UNO-inference artifacts.  It does not
modify training data, checkpoints, model code, loss definitions, or COMSOL
models.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7
from experiments.conference.scripts import plot_icp_uno_three_geometry_truth_overlay_v8 as v8


DEFAULT_SOURCE = (
    ROOT / "reports/icp_conference_materials/uno_three_geometry_comsol_validation_v1"
)
DEFAULT_OUT = (
    ROOT / "reports/icp_conference_materials/uno_unequal_spacing_direct_comparison_v9"
)

CASE_KEYS = ("anchor", "unequal_spacing")
CASE_TITLES = (
    "Original equal spacing",
    "Unequal spacing: middle coil +2.5 cm in r",
)
FIELD_ORDER = ("ne", "ni", "Te", "phi")
FIELD_LABELS = (r"$n_e$", r"$n_i$", r"$T_e$", r"$\phi$")

BLACK = "#171A1F"
BLUE = v3.BLUE
ORANGE = v3.ORANGE
INK = v3.INK
MID = v3.MID
LIGHT = v3.LIGHT
GRID = v3.GRID
WHITE = v3.WHITE


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--radial-shift-cm", type=float, default=2.5)
    # Required by the shared, already-validated geometry constructor; these
    # auxiliary endpoints are built for its consistency checks but are not
    # plotted or evaluated in this focused comparison.
    parser.add_argument("--middle-size-factor", type=float, default=1.6)
    parser.add_argument("--axial-shift-cm", type=float, default=1.5)
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(truth, dtype=np.float64)
    return 100.0 * float(np.linalg.norm(pred - ref)) / max(
        float(np.linalg.norm(ref)), 1.0e-30
    )


def _load_profiles(path: Path) -> dict[str, np.ndarray]:
    with np.load(path.resolve(), allow_pickle=False) as pack:
        required = (
            "radial_centers",
            "comsol_wafer_profiles",
            "sdf_wafer_profiles",
            "dimension_wafer_profile",
            "comsol_wafer_changes_pct",
            "sdf_wafer_changes_pct",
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
    if result["comsol_wafer_changes_pct"].shape != truth.shape:
        raise ValueError("unexpected COMSOL change-profile shape")
    if result["sdf_wafer_changes_pct"].shape != truth.shape:
        raise ValueError("unexpected SDF change-profile shape")
    if not all(np.all(np.isfinite(values)) for values in result.values()):
        raise ValueError("comparison arrays contain non-finite values")
    return result


def _prepare_geometry(args: argparse.Namespace) -> dict[str, Any]:
    prepared = v8._prepare_geometry(args)
    if prepared["row"]["case_id"] != str(args.anchor_case):
        raise ValueError("unexpected anchor case")
    if len(prepared["active"]) != 3:
        raise ValueError("expected exactly three active coils")
    return prepared


def _profile_metrics(profiles: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    truth = profiles["comsol_wafer_profiles"]
    sdf = profiles["sdf_wafer_profiles"]
    dimension = profiles["dimension_wafer_profile"]
    rows: list[dict[str, Any]] = []
    for index, case in enumerate(CASE_KEYS):
        rows.append(
            {
                "case": case,
                "model": "Dimension-UNO",
                "profile_relative_l2_pct": _relative_l2(dimension, truth[index]),
            }
        )
        rows.append(
            {
                "case": case,
                "model": "SDF-UNO",
                "profile_relative_l2_pct": _relative_l2(sdf[index], truth[index]),
            }
        )
    return rows


def _metric_lookup(rows: list[dict[str, Any]], case: str, model: str) -> float:
    matches = [
        float(row["profile_relative_l2_pct"])
        for row in rows
        if row["case"] == case and row["model"] == model
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one metric for {case} / {model}, got {len(matches)}")
    return matches[0]


def _draw_layout(
    axis: plt.Axes,
    data: dict[str, Any],
    endpoint_index: int,
    row_slice: slice,
    column_slice: slice,
) -> None:
    v7._physical_panel(axis, data, endpoint_index, row_slice, column_slice)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(False)
    if endpoint_index == 0:
        axis.text(
            0.03,
            0.05,
            "All 3 coils are equally spaced",
            transform=axis.transAxes,
            fontsize=8.2,
            color=MID,
            va="bottom",
        )
    else:
        axis.annotate(
            "+2.5 cm",
            xy=(0.66, 0.52),
            xytext=(0.45, 0.78),
            xycoords="axes fraction",
            textcoords="axes fraction",
            arrowprops={"arrowstyle": "->", "color": ORANGE, "linewidth": 1.5},
            color=ORANGE,
            fontsize=9.0,
            fontweight="bold",
        )


def _profile_axis(
    axis: plt.Axes,
    profiles: dict[str, np.ndarray],
    endpoint_index: int,
    y_limits: tuple[float, float],
    errors: list[dict[str, Any]],
    *,
    show_legend: bool,
) -> None:
    radius = profiles["radial_centers"]
    truth = profiles["comsol_wafer_profiles"][endpoint_index] / 1.0e20
    sdf = profiles["sdf_wafer_profiles"][endpoint_index] / 1.0e20
    dimension = profiles["dimension_wafer_profile"] / 1.0e20
    case = CASE_KEYS[endpoint_index]

    axis.plot(
        radius,
        truth,
        color=BLACK,
        linewidth=2.6,
        marker="o",
        markerfacecolor=WHITE,
        markeredgecolor=BLACK,
        markeredgewidth=0.8,
        markersize=3.6,
        label="COMSOL truth",
        zorder=4,
    )
    axis.plot(
        radius,
        dimension,
        color=BLUE,
        linewidth=2.2,
        linestyle=":",
        marker="^",
        markersize=3.2,
        markevery=(1, 2),
        label="Dimension-UNO",
        zorder=2,
    )
    axis.plot(
        radius,
        sdf,
        color=ORANGE,
        linewidth=2.3,
        linestyle="--",
        marker="s",
        markersize=3.1,
        markevery=2,
        label="SDF-UNO",
        zorder=3,
    )
    axis.set_xlim(float(radius.min()), float(radius.max()))
    axis.set_ylim(*y_limits)
    axis.set_xlabel("Wafer radius r  (cm)")
    axis.set_ylabel(r"Bohm ion flux  ($10^{20}$ m$^{-2}$ s$^{-1}$)")
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    dim_error = _metric_lookup(errors, case, "Dimension-UNO")
    sdf_error = _metric_lookup(errors, case, "SDF-UNO")
    axis.text(
        0.03,
        0.05,
        f"profile relative L2 error\nDimension {dim_error:.2f}%   |   SDF {sdf_error:.2f}%",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.4,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 2.2},
    )
    if show_legend:
        axis.legend(frameon=False, loc="upper left", fontsize=8.2)


def _plot_direct_comparison(
    out_dir: Path,
    data: dict[str, Any],
    profiles: dict[str, np.ndarray],
    errors: list[dict[str, Any]],
) -> list[str]:
    row_slice, column_slice = v7._crop(data)
    absolute_values = np.concatenate(
        [
            profiles["comsol_wafer_profiles"][:2].ravel(),
            profiles["sdf_wafer_profiles"][:2].ravel(),
            profiles["dimension_wafer_profile"].ravel(),
        ]
    ) / 1.0e20
    padding = max(0.05, 0.07 * float(np.ptp(absolute_values)))
    y_limits = (float(absolute_values.min() - padding), float(absolute_values.max() + padding))

    fig = plt.figure(figsize=(13.4, 9.4))
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=(0.78, 1.28, 0.86),
        left=0.075,
        right=0.985,
        top=0.82,
        bottom=0.095,
        hspace=0.58,
        wspace=0.25,
    )
    v3._header(
        fig,
        "Direct comparison of the original and unequal-spacing structures",
        "Same operating conditions and axes; COMSOL 6.4 truth versus the completed Dimension-UNO and SDF-UNO checkpoints.",
    )

    for index, title in enumerate(CASE_TITLES):
        geometry_axis = fig.add_subplot(grid[0, index])
        profile_axis = fig.add_subplot(grid[1, index])
        geometry_axis.set_title(title, fontsize=11.4, fontweight="bold", pad=8)
        _draw_layout(geometry_axis, data, index, row_slice, column_slice)
        _profile_axis(
            profile_axis,
            profiles,
            index,
            y_limits,
            errors,
            show_legend=index == 0,
        )
        if index:
            profile_axis.set_ylabel("")

    error_axis = fig.add_subplot(grid[2, :])
    x = np.arange(2, dtype=float)
    width = 0.28
    dimension_errors = np.asarray(
        [_metric_lookup(errors, case, "Dimension-UNO") for case in CASE_KEYS]
    )
    sdf_errors = np.asarray([_metric_lookup(errors, case, "SDF-UNO") for case in CASE_KEYS])
    bars_dim = error_axis.bar(
        x - width / 2,
        dimension_errors,
        width,
        color=BLUE,
        edgecolor=INK,
        linewidth=0.7,
        hatch="//",
        label="Dimension-UNO",
    )
    bars_sdf = error_axis.bar(
        x + width / 2,
        sdf_errors,
        width,
        color=ORANGE,
        edgecolor=INK,
        linewidth=0.7,
        label="SDF-UNO",
    )
    error_axis.bar_label(bars_dim, fmt="%.2f%%", padding=3, fontsize=9.0)
    error_axis.bar_label(bars_sdf, fmt="%.2f%%", padding=3, fontsize=9.0)
    error_axis.set_xticks(x, ("Original equal spacing", "Middle coil shifted right"))
    error_axis.set_ylabel("Profile relative L2 error  (%)\nlower is better")
    error_axis.set_ylim(0.0, 1.22 * float(max(dimension_errors.max(), sdf_errors.max())))
    error_axis.grid(axis="y", color=GRID, linewidth=0.7)
    error_axis.spines[["top", "right"]].set_visible(False)
    error_axis.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.6)
    improvement = 100.0 * (dimension_errors[1] - sdf_errors[1]) / dimension_errors[1]
    error_axis.text(
        0.50,
        0.93,
        f"At the unequal-spacing point:\nSDF error is {improvement:.1f}% lower",
        transform=error_axis.transAxes,
        color=INK,
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="top",
    )
    fig.text(
        0.985,
        0.025,
        "The shifted COMSOL case is validation-only and was not added to training. One point validates this deformation, not the surrounding design space.",
        ha="right",
        fontsize=8.5,
        color=MID,
    )
    return v3._save(fig, out_dir, "00_original_vs_unequal_spacing_direct")


def _schematic_shift(axis: plt.Axes) -> None:
    ll = 0.9982
    rc = 7.949
    pitch = (20.9332 - rc) / 3.0
    z0 = 14.0 + 3.2936
    original = [(rc + index * pitch, z0, ll, ll) for index in range(3)]
    for index, (x, z, width, height) in enumerate(original):
        if index != 1:
            axis.add_patch(
                patches.Rectangle(
                    (x, z), width, height, facecolor=LIGHT, edgecolor=INK, linewidth=0.9
                )
            )
            continue
        axis.add_patch(
            patches.Rectangle(
                (x, z), width, height, fill=False, edgecolor=BLUE,
                linewidth=1.7, linestyle="--",
            )
        )
        shifted_x = x + 2.5
        axis.add_patch(
            patches.Rectangle(
                (shifted_x, z), width, height, facecolor=ORANGE,
                edgecolor=INK, linewidth=0.9,
            )
        )
        axis.annotate(
            "+2.5 cm in r",
            xy=(shifted_x + width / 2, z + height * 1.15),
            xytext=(x + width / 2, z + height * 2.3),
            arrowprops={"arrowstyle": "->", "color": ORANGE, "linewidth": 1.7},
            color=ORANGE,
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    axis.set_xlim(6.8, 19.5)
    axis.set_ylim(16.6, 20.3)
    axis.set_aspect("equal")
    axis.set_xlabel("Radius r  (cm)")
    axis.set_ylabel("Axial position z  (cm)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_title("A. Controlled structure change", loc="left", fontsize=11.5, fontweight="bold")


def _plot_change_response(
    out_dir: Path,
    profiles: dict[str, np.ndarray],
    validation: dict[str, Any],
) -> list[str]:
    radius = profiles["radial_centers"]
    truth_change = profiles["comsol_wafer_changes_pct"][1]
    sdf_change = profiles["sdf_wafer_changes_pct"][1]
    dimension_change = np.zeros_like(truth_change)
    truth_max = float(np.max(np.abs(truth_change)))
    sdf_max = float(np.max(np.abs(sdf_change)))
    correlation = float(np.corrcoef(truth_change, sdf_change)[0, 1])
    ne_cosine = float(
        validation["density_response"]["unequal_spacing"]["sdf_delta_cosine_with_comsol"]
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.7, 5.3))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.76, bottom=0.17, wspace=0.32)
    fig.text(
        0.055, 0.965, "Response to shifting the middle coil right",
        fontsize=19.0, fontweight="bold", va="top", color=INK,
    )
    fig.text(
        0.055, 0.875,
        "All curves and bars show the change from the original equal-spacing structure; operating conditions are fixed.",
        fontsize=9.8, va="top", color=MID,
    )
    _schematic_shift(axes[0])

    change_axis = axes[1]
    change_axis.plot(radius, truth_change, color=BLACK, linewidth=2.6, label="COMSOL truth")
    change_axis.plot(
        radius, sdf_change, color=ORANGE, linewidth=2.4, linestyle="--", label="SDF-UNO"
    )
    change_axis.plot(
        radius, dimension_change, color=BLUE, linewidth=2.1, linestyle=":",
        label="Dimension-UNO",
    )
    limit = 1.12 * max(truth_max, sdf_max, 1.0)
    change_axis.set_ylim(-limit, limit)
    change_axis.set_xlim(float(radius.min()), float(radius.max()))
    change_axis.set_xlabel("Wafer radius r  (cm)")
    change_axis.set_ylabel("Change from original profile  (%)")
    change_axis.set_title("B. Radial Bohm-flux response", loc="left", fontsize=11.5, fontweight="bold")
    change_axis.grid(axis="y", color=GRID, linewidth=0.7)
    change_axis.spines[["top", "right"]].set_visible(False)
    change_axis.legend(frameon=False, loc="lower left", fontsize=8.2)

    magnitude_axis = axes[2]
    labels = ("COMSOL", "SDF-UNO", "Dimension-UNO")
    values = np.asarray((truth_max, sdf_max, 0.0))
    colors = (BLACK, ORANGE, BLUE)
    bars = magnitude_axis.bar(
        np.arange(3), values, color=colors, edgecolor=INK, linewidth=0.8, width=0.62
    )
    magnitude_axis.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9.2)
    magnitude_axis.set_xticks(np.arange(3), labels, rotation=18, ha="right")
    magnitude_axis.set_ylabel("Largest absolute profile change  (%)")
    magnitude_axis.set_ylim(0.0, 1.22 * truth_max)
    magnitude_axis.set_title("C. Response magnitude", loc="left", fontsize=11.5, fontweight="bold")
    magnitude_axis.grid(axis="y", color=GRID, linewidth=0.7)
    magnitude_axis.spines[["top", "right"]].set_visible(False)
    magnitude_axis.text(
        0.97,
        0.95,
        f"radial-profile correlation: {correlation:.3f}\nfull-field $n_e$ direction cosine: {ne_cosine:.3f}",
        transform=magnitude_axis.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        color=INK,
    )
    fig.text(
        0.985,
        0.045,
        "Dimension-UNO receives the same seven scalar inputs before and after the shift; SDF-UNO receives a different spatial structure field.",
        ha="right",
        fontsize=8.5,
        color=MID,
    )
    return v3._save(fig, out_dir, "01_unequal_spacing_response_from_original")


def _load_field_accuracy(path: Path) -> list[dict[str, Any]]:
    raw = _read_csv(path)
    rows: list[dict[str, Any]] = []
    for row in raw:
        if row["case"] not in CASE_KEYS:
            continue
        rows.append(
            {
                "case": row["case"],
                "field": row["field"],
                "model": row["model"],
                "relative_l2_pct": float(row["relative_l2_pct"]),
            }
        )
    expected = len(CASE_KEYS) * len(FIELD_ORDER) * 2
    if len(rows) != expected:
        raise ValueError(f"expected {expected} field-accuracy rows, got {len(rows)}")
    return rows


def _field_value(rows: list[dict[str, Any]], case: str, field: str, model: str) -> float:
    matches = [
        float(row["relative_l2_pct"])
        for row in rows
        if row["case"] == case and row["field"] == field and row["model"] == model
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one field value for {case}/{field}/{model}")
    return matches[0]


def _plot_four_field_accuracy(
    out_dir: Path,
    rows: list[dict[str, Any]],
) -> list[str]:
    categories: list[str] = []
    dimension: list[float] = []
    sdf: list[float] = []
    for case_label, case in zip(("Equal", "Unequal"), CASE_KEYS, strict=True):
        for field_label, field in zip(FIELD_LABELS, FIELD_ORDER, strict=True):
            categories.append(f"{case_label}  {field_label}")
            dimension.append(_field_value(rows, case, field, "Dimension-UNO"))
            sdf.append(_field_value(rows, case, field, "SDF-UNO"))

    y = np.arange(len(categories), dtype=float)
    height = 0.33
    fig, axis = plt.subplots(figsize=(10.4, 6.8))
    fig.subplots_adjust(left=0.19, right=0.98, top=0.80, bottom=0.12)
    v3._header(
        fig,
        "Full-field accuracy for the two structures",
        r"Relative L2 error over 128,000 plasma cells; same physical definition for $n_e$, $n_i$, $T_e$, and $\phi$.",
    )
    bars_dim = axis.barh(
        y - height / 2,
        dimension,
        height,
        color=BLUE,
        edgecolor=INK,
        linewidth=0.7,
        hatch="//",
        label="Dimension-UNO",
    )
    bars_sdf = axis.barh(
        y + height / 2,
        sdf,
        height,
        color=ORANGE,
        edgecolor=INK,
        linewidth=0.7,
        label="SDF-UNO",
    )
    axis.bar_label(bars_dim, fmt="%.2f%%", padding=3, fontsize=8.2)
    axis.bar_label(bars_sdf, fmt="%.2f%%", padding=3, fontsize=8.2)
    axis.set_yticks(y, categories)
    axis.invert_yaxis()
    axis.set_xlabel("Full-field relative L2 error  (%) — lower is better")
    axis.set_xlim(0.0, 1.14 * max(max(dimension), max(sdf)))
    axis.axhline(3.5, color=INK, linewidth=0.9)
    axis.grid(axis="x", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="lower right", fontsize=8.5)
    equal_wins = sum(
        _field_value(rows, "anchor", field, "SDF-UNO")
        < _field_value(rows, "anchor", field, "Dimension-UNO")
        for field in FIELD_ORDER
    )
    unequal_wins = sum(
        _field_value(rows, "unequal_spacing", field, "SDF-UNO")
        < _field_value(rows, "unequal_spacing", field, "Dimension-UNO")
        for field in FIELD_ORDER
    )
    axis.text(
        0.99,
        0.98,
        f"SDF lower error: equal {equal_wins}/4 fields  |  unequal {unequal_wins}/4 fields",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=9.0,
        color=INK,
        fontweight="bold",
    )
    return v3._save(fig, out_dir, "02_two_structure_full_field_accuracy")


def _validate_against_saved_summary(
    profiles: dict[str, np.ndarray],
    validation: dict[str, Any],
    errors: list[dict[str, Any]],
) -> None:
    saved = validation["wafer_response"]["unequal_spacing"]
    checks = {
        "sdf_absolute_profile_error_pct": _metric_lookup(
            errors, "unequal_spacing", "SDF-UNO"
        ),
        "dimension_absolute_profile_error_pct": _metric_lookup(
            errors, "unequal_spacing", "Dimension-UNO"
        ),
        "comsol_largest_abs_bin_change_pct": float(
            np.max(np.abs(profiles["comsol_wafer_changes_pct"][1]))
        ),
        "sdf_largest_abs_bin_change_pct": float(
            np.max(np.abs(profiles["sdf_wafer_changes_pct"][1]))
        ),
    }
    for name, calculated in checks.items():
        expected = float(saved[name])
        if not np.isclose(calculated, expected, rtol=0.0, atol=2.0e-5):
            raise ValueError(
                f"saved-summary mismatch for {name}: calculated={calculated}, expected={expected}"
            )


def _write_report(
    out_dir: Path,
    args: argparse.Namespace,
    profiles: dict[str, np.ndarray],
    validation: dict[str, Any],
    profile_rows: list[dict[str, Any]],
    field_rows: list[dict[str, Any]],
    generated: list[str],
) -> None:
    dim_anchor = _metric_lookup(profile_rows, "anchor", "Dimension-UNO")
    sdf_anchor = _metric_lookup(profile_rows, "anchor", "SDF-UNO")
    dim_shifted = _metric_lookup(profile_rows, "unequal_spacing", "Dimension-UNO")
    sdf_shifted = _metric_lookup(profile_rows, "unequal_spacing", "SDF-UNO")
    truth_change = profiles["comsol_wafer_changes_pct"][1]
    sdf_change = profiles["sdf_wafer_changes_pct"][1]
    equal_wins = sum(
        _field_value(field_rows, "anchor", field, "SDF-UNO")
        < _field_value(field_rows, "anchor", field, "Dimension-UNO")
        for field in FIELD_ORDER
    )
    shifted_wins = sum(
        _field_value(field_rows, "unequal_spacing", field, "SDF-UNO")
        < _field_value(field_rows, "unequal_spacing", field, "Dimension-UNO")
        for field in FIELD_ORDER
    )
    summary = {
        "schema": "icp_uno_unequal_spacing_direct_comparison_v9",
        "anchor_case": str(args.anchor_case),
        "radial_shift_cm": float(args.radial_shift_cm),
        "training_changed": False,
        "comparison_source": str((args.source_dir / "comparison_arrays.npz").resolve()),
        "profile_relative_l2_error_pct": {
            "original_equal_spacing": {
                "dimension_uno": dim_anchor,
                "sdf_uno": sdf_anchor,
            },
            "unequal_spacing_middle_right": {
                "dimension_uno": dim_shifted,
                "sdf_uno": sdf_shifted,
                "sdf_error_reduction_vs_dimension_pct": 100.0
                * (dim_shifted - sdf_shifted)
                / dim_shifted,
            },
        },
        "unequal_spacing_response": {
            "comsol_largest_abs_profile_change_pct": float(np.max(np.abs(truth_change))),
            "sdf_largest_abs_profile_change_pct": float(np.max(np.abs(sdf_change))),
            "dimension_largest_abs_profile_change_pct": 0.0,
            "sdf_profile_change_correlation": float(np.corrcoef(truth_change, sdf_change)[0, 1]),
            "sdf_full_field_ne_direction_cosine": float(
                validation["density_response"]["unequal_spacing"][
                    "sdf_delta_cosine_with_comsol"
                ]
            ),
        },
        "sdf_lower_full_field_error_count": {
            "original_equal_spacing": f"{equal_wins}/4",
            "unequal_spacing_middle_right": f"{shifted_wins}/4",
        },
        "interpretation": (
            "Dimension-UNO is very accurate at the original layout but cannot react to the "
            "unrepresented middle-coil shift. SDF-UNO reacts in the correct broad direction "
            "and has lower absolute error at the validated unequal-spacing point, while "
            "underestimating the response magnitude."
        ),
        "required_caveat": (
            "The shifted layout is one COMSOL validation point and is not training data. "
            "It does not establish accuracy throughout the surrounding SDF design space."
        ),
        "generated_files": generated,
    }
    (out_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    readme = f"""# UNO unequal-spacing direct comparison v9

This package focuses on two structures at identical operating conditions:

1. the original equal-spacing training layout `{args.anchor_case}`;
2. the existing COMSOL-validation layout with only the middle coil shifted
   `{float(args.radial_shift_cm):.1f} cm` to the right.

No COMSOL case was added to training and no model, loss, input channel, split,
or checkpoint was changed.

## Figure meanings

- `00_original_vs_unequal_spacing_direct.svg`: absolute wafer profiles and the
  direct profile-error reversal between the original and shifted structures.
- `01_unequal_spacing_response_from_original.svg`: response from the original
  layout; Dimension is zero, SDF is non-zero but underestimates COMSOL.
- `02_two_structure_full_field_accuracy.svg`: full-field relative L2 errors for
  `ne`, `ni`, `Te`, and `phi` on both structures.

## Reproduce

```powershell
.\\.venv-torch\\Scripts\\python.exe experiments\\conference\\scripts\\plot_icp_uno_unequal_spacing_direct_comparison_v9.py
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = _args()
    source_dir = args.source_dir.resolve()
    out_dir = args.out_dir.resolve()
    comparison_path = source_dir / "comparison_arrays.npz"
    validation_path = source_dir / "validation_summary.json"
    field_accuracy_path = source_dir / "field_accuracy.csv"
    for path in (comparison_path, validation_path, field_accuracy_path):
        if not path.exists():
            raise FileNotFoundError(path)

    out_dir.mkdir(parents=True, exist_ok=True)
    v3._style()
    data = _prepare_geometry(args)
    profiles = _load_profiles(comparison_path)
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    profile_rows = _profile_metrics(profiles)
    field_rows = _load_field_accuracy(field_accuracy_path)
    _validate_against_saved_summary(profiles, validation, profile_rows)

    generated: list[str] = []
    generated += _plot_direct_comparison(out_dir, data, profiles, profile_rows)
    generated += _plot_change_response(out_dir, profiles, validation)
    generated += _plot_four_field_accuracy(out_dir, field_rows)
    _write_csv(out_dir / "profile_accuracy.csv", profile_rows)
    _write_csv(out_dir / "full_field_accuracy.csv", field_rows)
    _write_report(
        out_dir,
        args,
        profiles,
        validation,
        profile_rows,
        field_rows,
        generated,
    )
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
