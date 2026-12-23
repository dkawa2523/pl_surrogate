"""Mechanism-first conference figures for Dimension-UNO versus SDF-UNO.

This v5 suite is independent from the training pipeline and from the earlier
v3/v4 conference suites.  It reuses completed checkpoints and saved feature
packs without modifying either.  One training geometry is subjected to a
controlled middle-coil translation while all seven Dimension-UNO scalar
conditions remain fixed.

The figures deliberately separate three questions that are often conflated:

1. Can the representation distinguish the structures?
2. Is the represented geometry empirically supported by training structures?
3. Does the completed model produce a numerically and physically interpretable
   response?

No simulation truth exists for the deformed layouts.  Support diagnostics and
checkpoint responses are therefore not accuracy certificates.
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
from matplotlib import colors
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3
from experiments.conference.scripts import plot_icp_uno_structural_support_suite_v4 as v4


DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_structural_support_suite_v5"

BLUE = v3.BLUE
ORANGE = v3.ORANGE
GREEN = v3.GREEN
INK = v3.INK
MID = v3.MID
LIGHT = v3.LIGHT
XLIGHT = v3.XLIGHT
GRID = v3.GRID
WHITE = v3.WHITE
RED = v3.RED


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--max-shift-cm", type=float, default=2.5)
    parser.add_argument("--shift-step-px", type=int, default=2)
    parser.add_argument("--support-stride", type=int, default=4)
    parser.add_argument("--support-z-min-cm", type=float, default=13.0)
    parser.add_argument("--near-boundary-cm", type=float, default=5.0)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=20)
    return parser.parse_args()


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.055, 0.975, title, fontsize=19.0, fontweight="bold", va="top", color=INK)
    fig.text(0.055, 0.905, subtitle, fontsize=10.4, va="top", color=MID)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    return v3._save(fig, out_dir, stem)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _training_structure_rows(data: dict[str, Any]) -> list[dict[str, str]]:
    first_by_base: dict[str, dict[str, str]] = {}
    train_ids = set(data["train_case_ids"])
    for row in data["rows"]:
        if row["case_id"] in train_ids:
            first_by_base.setdefault(row["base_case_id"], row)
    selected = list(first_by_base.values())
    if [row["base_case_id"] for row in selected] != list(data["train_labels"]):
        raise ValueError("training-structure order does not match saved SDF matrix")
    return selected


def _load_training_stacks_and_sources(
    data: dict[str, Any],
) -> tuple[list[np.ndarray], np.ndarray, list[dict[str, str]]]:
    selected = _training_structure_rows(data)
    stacks: list[np.ndarray] = []
    for row in selected:
        path = v3.DATASET_ROOT / row["structure_npz"]
        with np.load(path, allow_pickle=False) as pack:
            stacks.append(np.asarray(pack["part_mask_stack"], dtype=np.float32))

    with np.load(v3.CASE_PACK, allow_pickle=False) as pack:
        saved = np.asarray(pack["data"], dtype=np.float32)
        channels = [str(value) for value in pack["channels"]]
        case_ids = [str(value) for value in pack["case_ids"]]
    lookup = {case_id: index for index, case_id in enumerate(case_ids)}
    source_index = channels.index("part_source_mean")
    sources = np.stack([saved[lookup[row["case_id"]], source_index] for row in selected])
    if len(stacks) != 48 or sources.shape[0] != 48:
        raise ValueError("expected 48 unique training structures")
    return stacks, sources.astype(np.float64), selected


def _radial_edge_gaps(stack: np.ndarray, r: np.ndarray) -> tuple[float, float] | None:
    active = [index for index in range(stack.shape[0]) if np.any(stack[index] > 0.5)]
    if len(active) != 3:
        return None
    bounds: list[tuple[float, float, float]] = []
    for index in active:
        _, columns = np.where(stack[index] > 0.5)
        bounds.append((float(np.mean(r[columns])), float(np.min(r[columns])), float(np.max(r[columns]))))
    bounds.sort(key=lambda item: item[0])
    dr = float(np.median(np.diff(r)))
    left = max(0.0, bounds[1][1] - bounds[0][2] - dr)
    right = max(0.0, bounds[2][1] - bounds[1][2] - dr)
    return left, right


def _distance_summary(delta: np.ndarray) -> np.ndarray:
    values = np.abs(np.asarray(delta, dtype=np.float64)).reshape(-1)
    return np.asarray(
        [float(np.mean(values)), float(np.percentile(values, 95.0)), float(np.max(values))],
        dtype=np.float64,
    )


def _multiscale_support(
    train_maps_cm: np.ndarray,
    candidate_maps_cm: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_vectors = np.asarray(train_maps_cm[:, support_mask], dtype=np.float64)
    candidate_vectors = np.asarray(candidate_maps_cm[:, support_mask], dtype=np.float64)
    train_loo = np.full((train_vectors.shape[0], 3), np.inf, dtype=np.float64)
    for left in range(train_vectors.shape[0]):
        for right in range(left + 1, train_vectors.shape[0]):
            metric = _distance_summary(train_vectors[left] - train_vectors[right])
            if metric[0] < train_loo[left, 0]:
                train_loo[left] = metric
            if metric[0] < train_loo[right, 0]:
                train_loo[right] = metric
    candidate_nearest = np.full((candidate_vectors.shape[0], 3), np.inf, dtype=np.float64)
    for index, candidate in enumerate(candidate_vectors):
        for train in train_vectors:
            metric = _distance_summary(candidate - train)
            if metric[0] < candidate_nearest[index, 0]:
                candidate_nearest[index] = metric
    if not np.all(np.isfinite(train_loo)) or not np.all(np.isfinite(candidate_nearest)):
        raise ValueError("non-finite multiscale support metric")
    return train_loo, candidate_nearest


def _coverage(values: np.ndarray, lower: np.ndarray, upper: np.ndarray, mask: np.ndarray) -> float:
    inside = (values >= lower - 1.0e-7) & (values <= upper + 1.0e-7)
    return 100.0 * float(np.mean(inside[mask]))


def _prepare_v5(args: argparse.Namespace) -> dict[str, Any]:
    data = v4._prepare(args)
    train_stacks, train_sources, selected_rows = _load_training_stacks_and_sources(data)
    spacing = float(data["grid_spacing_cm"])
    train_sdf_cm = np.asarray(data["train_sdf_maps"], dtype=np.float64) * spacing
    candidate_sdf_cm = np.stack(
        [np.asarray(maps["part_sdf_union"], dtype=np.float64) * spacing for maps in data["feature_maps"]]
    )
    candidate_sources = np.stack(
        [np.asarray(maps["part_source_mean"], dtype=np.float64) for maps in data["feature_maps"]]
    )

    roi = np.broadcast_to(
        (np.asarray(data["z"], dtype=np.float64) >= float(args.support_z_min_cm))[:, None],
        train_sdf_cm.shape[1:],
    ).copy()
    nearest_boundary = np.min(np.abs(train_sdf_cm), axis=0)
    nearest_boundary = np.minimum(nearest_boundary, np.min(np.abs(candidate_sdf_cm), axis=0))
    near = roi & (nearest_boundary <= float(args.near_boundary_cm))
    if int(np.count_nonzero(near)) < 100:
        raise ValueError("near-boundary support region is unexpectedly small")

    sdf_low = np.min(train_sdf_cm, axis=0)
    sdf_high = np.max(train_sdf_cm, axis=0)
    source_low = np.min(train_sources, axis=0)
    source_high = np.max(train_sources, axis=0)
    coverage_rows: list[dict[str, Any]] = []
    for index, shift in enumerate(data["shifts"]):
        coverage_rows.append(
            {
                "middle_coil_shift_cm": float(shift),
                "sdf_coverage_all_roi_pct": _coverage(candidate_sdf_cm[index], sdf_low, sdf_high, roi),
                "sdf_coverage_near_coil_pct": _coverage(candidate_sdf_cm[index], sdf_low, sdf_high, near),
                "source_coverage_all_roi_pct": _coverage(candidate_sources[index], source_low, source_high, roi),
                "source_coverage_near_coil_pct": _coverage(candidate_sources[index], source_low, source_high, near),
            }
        )

    train_loo, candidate_nearest = _multiscale_support(train_sdf_cm, candidate_sdf_cm, near)
    endpoint = candidate_sdf_cm[-1]
    endpoint_violation_cm = np.maximum(np.maximum(sdf_low - endpoint, endpoint - sdf_high), 0.0)

    train_gaps: list[tuple[float, float, str]] = []
    for stack, row in zip(train_stacks, selected_rows, strict=True):
        gap = _radial_edge_gaps(stack, np.asarray(data["r"], dtype=np.float64))
        if gap is not None:
            train_gaps.append((gap[0], gap[1], row["base_case_id"]))
    candidate_gaps = np.asarray(
        [_radial_edge_gaps(stack, np.asarray(data["r"], dtype=np.float64)) for stack in data["stacks"]],
        dtype=np.float64,
    )
    if len(train_gaps) < 3 or candidate_gaps.shape != (len(data["shifts"]), 2):
        raise ValueError("physical gap coordinates could not be reconstructed")

    data.update(
        {
            "train_sdf_cm": train_sdf_cm,
            "candidate_sdf_cm": candidate_sdf_cm,
            "train_sources": train_sources,
            "candidate_sources": candidate_sources,
            "roi_mask": roi,
            "near_mask": near,
            "coverage_rows": coverage_rows,
            "sdf_low_cm": sdf_low,
            "sdf_high_cm": sdf_high,
            "endpoint_violation_cm": endpoint_violation_cm,
            "multiscale_train_loo": train_loo,
            "multiscale_candidate_nearest": candidate_nearest,
            "train_gaps": train_gaps,
            "candidate_gaps": candidate_gaps,
        }
    )
    return data


def _plot_m_multiscale_novelty(out_dir: Path, data: dict[str, Any]) -> list[str]:
    shifts = np.asarray(data["shifts"], dtype=np.float64)
    train = np.asarray(data["multiscale_train_loo"], dtype=np.float64)
    candidate = np.asarray(data["multiscale_candidate_nearest"], dtype=np.float64)
    labels = ("Mean |SDF difference|", "95th-percentile |SDF difference|", "Maximum |SDF difference|")

    fig, axes = plt.subplots(1, 3, figsize=(13.333, 5.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.72, bottom=0.19, wspace=0.34)
    _header(
        fig,
        "M. SDF structural novelty at three spatial scales",
        "Candidate is compared with one mean-nearest training structure; grey regions end at the largest leave-one-structure-out value among 48 training structures.",
    )
    for index, (axis, label) in enumerate(zip(axes, labels, strict=True)):
        high = float(np.max(train[:, index]))
        median = float(np.median(train[:, index]))
        axis.axhspan(0.0, high, color=LIGHT, alpha=0.70, label="not beyond training LOO maximum")
        axis.axhline(high, color=INK, linewidth=1.2, label="training LOO maximum")
        axis.axhline(median, color=MID, linewidth=1.5, linestyle="--", label="training median")
        axis.plot(shifts, candidate[:, index], color=ORANGE, linewidth=2.6, marker="o", markersize=3.4, label="controlled layouts")
        axis.set_xlabel("Middle-coil shift  (cm)")
        axis.set_ylabel(f"{label}  (cm)")
        axis.set_xlim(float(shifts.min()), float(shifts.max()))
        axis.set_ylim(bottom=0.0)
        axis.grid(axis="y", color=GRID, linewidth=0.7)
        endpoint = float(candidate[-1, index])
        axis.annotate(
            f"endpoint {endpoint:.2f} cm",
            xy=(shifts[-1], endpoint),
            xytext=(-4, 12),
            textcoords="offset points",
            ha="right",
            fontsize=9.2,
            color=ORANGE,
            fontweight="bold",
        )
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.8)
    fig.text(
        0.055,
        0.045,
        "Lower means closer. The endpoint remains below the most novel training structure at mean, 95th-percentile, and maximum spatial differences.",
        fontsize=9.2,
        color=MID,
    )
    return _save(fig, out_dir, "option_m_multiscale_sdf_novelty")


def _plot_n_pointwise_coverage(out_dir: Path, data: dict[str, Any]) -> list[str]:
    rows = data["coverage_rows"]
    shifts = np.asarray([row["middle_coil_shift_cm"] for row in rows], dtype=np.float64)
    specs = (
        ("SDF channel", "sdf_coverage_all_roi_pct", "sdf_coverage_near_coil_pct"),
        ("Source channel", "source_coverage_all_roi_pct", "source_coverage_near_coil_pct"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.333, 5.55))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.72, bottom=0.19, wspace=0.27)
    _header(
        fig,
        "N. Fraction of actual SDF-UNO input cells outside the training envelope",
        "At each fixed (r,z) cell, the candidate is checked against the min–max of 48 training structures. Zero means every cell is pointwise bracketed.",
    )
    for axis, (title, all_key, near_key) in zip(axes, specs, strict=True):
        all_values = 100.0 - np.asarray([row[all_key] for row in rows], dtype=np.float64)
        near_values = 100.0 - np.asarray([row[near_key] for row in rows], dtype=np.float64)
        axis.plot(shifts, near_values, color=BLUE, linewidth=2.8, marker="o", markersize=3.5, label="within 5 cm of a coil boundary")
        axis.plot(shifts, all_values, color=MID, linewidth=1.8, linestyle="--", label="all cells with z ≥ 13 cm")
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Middle-coil shift  (cm)")
        axis.set_ylabel("Cells outside training min–max  (%)")
        maximum = max(float(np.max(all_values)), float(np.max(near_values)))
        axis.set_ylim(0.0, max(0.25, 1.16 * maximum))
        axis.grid(axis="y", color=GRID, linewidth=0.7)
        axis.annotate(
            f"endpoint {near_values[-1]:.2f}%",
            xy=(shifts[-1], near_values[-1]),
            xytext=(-4, -18),
            textcoords="offset points",
            ha="right",
            fontsize=9.2,
            color=BLUE,
            fontweight="bold",
        )
    axes[0].legend(frameon=False, loc="lower left", fontsize=9.0)
    fig.text(
        0.055,
        0.045,
        "Lower is better, but this remains a pointwise marginal check—not proof that the full 2-D field lies on the joint training manifold.",
        fontsize=9.2,
        color=MID,
    )
    return _save(fig, out_dir, "option_n_pointwise_input_coverage")


def _coil_crop(data: dict[str, Any], padding_cm: float = 2.5) -> tuple[slice, slice]:
    union = np.max(np.stack([np.max(stack, axis=0) for stack in data["stacks"]]), axis=0) > 0.5
    rows, columns = np.where(union)
    spacing = float(data["grid_spacing_cm"])
    pad = int(np.ceil(padding_cm / spacing))
    row_slice = slice(max(int(rows.min()) - pad, 0), min(int(rows.max()) + pad + 1, union.shape[0]))
    column_slice = slice(max(int(columns.min()) - pad, 0), min(int(columns.max()) + pad + 1, union.shape[1]))
    return row_slice, column_slice


def _plot_o_envelope_map(out_dir: Path, data: dict[str, Any]) -> list[str]:
    row_slice, column_slice = _coil_crop(data)
    r = np.asarray(data["r"], dtype=np.float64)[column_slice]
    z = np.asarray(data["z"], dtype=np.float64)[row_slice]
    endpoint_sdf = np.asarray(data["candidate_sdf_cm"][-1], dtype=np.float64)[row_slice, column_slice]
    violation = np.asarray(data["endpoint_violation_cm"], dtype=np.float64)[row_slice, column_slice]
    near = np.asarray(data["near_mask"], dtype=bool)[row_slice, column_slice]
    endpoint_mask = np.max(np.asarray(data["stacks"][-1]), axis=0)[row_slice, column_slice] > 0.5
    masked_violation = np.where(near, violation, np.nan)
    outside_fraction = 100.0 * float(np.mean(data["endpoint_violation_cm"][data["near_mask"]] > 1.0e-7))

    fig, axes = plt.subplots(1, 2, figsize=(13.333, 5.75))
    fig.subplots_adjust(left=0.07, right=0.94, top=0.73, bottom=0.16, wspace=0.24)
    _header(
        fig,
        "O. Spatial location of endpoint SDF values outside the training envelope",
        f"Middle coil shifted 2.50 cm. Right panel shows only the excess beyond the pointwise training min–max; {outside_fraction:.1f}% of near-coil cells are outside.",
    )
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    sdf_limit = max(5.0, float(np.percentile(np.abs(endpoint_sdf), 95.0)))
    image0 = axes[0].imshow(
        endpoint_sdf,
        origin="lower",
        extent=extent,
        cmap="coolwarm",
        norm=colors.TwoSlopeNorm(vmin=-sdf_limit, vcenter=0.0, vmax=sdf_limit),
        interpolation="nearest",
        aspect="equal",
    )
    axes[0].contour(r, z, endpoint_mask.astype(float), levels=[0.5], colors=[INK], linewidths=1.4)
    axes[0].set_title("Endpoint union SDF", loc="left", fontweight="bold")
    cbar0 = fig.colorbar(image0, ax=axes[0], fraction=0.046, pad=0.025)
    cbar0.set_label("Signed distance  (cm)")

    vmax = max(0.05, float(np.nanpercentile(masked_violation, 99.0)))
    image1 = axes[1].imshow(
        masked_violation,
        origin="lower",
        extent=extent,
        cmap="Oranges",
        vmin=0.0,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    axes[1].contour(r, z, endpoint_mask.astype(float), levels=[0.5], colors=[INK], linewidths=1.4)
    axes[1].set_title("Excess beyond training envelope", loc="left", fontweight="bold")
    cbar1 = fig.colorbar(image1, ax=axes[1], fraction=0.046, pad=0.025)
    cbar1.set_label("Envelope violation  (cm)")
    for axis in axes:
        axis.set_xlabel("Radius r  (cm)")
        axis.set_ylabel("Axial position z  (cm)")
    fig.text(
        0.055,
        0.045,
        "White regions on the right are outside the fixed near-coil evaluation band; zero-colored cells are bracketed by training values at the same location.",
        fontsize=9.1,
        color=MID,
    )
    return _save(fig, out_dir, "option_o_sdf_envelope_violation_map")


def _convex_hull(points: np.ndarray) -> np.ndarray:
    unique = sorted(set(map(tuple, np.asarray(points, dtype=np.float64))))
    if len(unique) <= 2:
        return np.asarray(unique, dtype=np.float64)

    def cross(origin: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def _plot_p_physical_gap_space(out_dir: Path, data: dict[str, Any]) -> list[str]:
    train = np.asarray([(left, right) for left, right, _ in data["train_gaps"]], dtype=np.float64)
    path = np.asarray(data["candidate_gaps"], dtype=np.float64)
    hull = _convex_hull(train)
    fig, axis = plt.subplots(figsize=(8.0, 6.6))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.76, bottom=0.16)
    _header(
        fig,
        "P. Training range in two physical geometry coordinates",
        f"Each point is a three-coil structure. Axes are radial edge-to-edge gaps in cm, not PCA or a learned latent coordinate (training n={train.shape[0]}).",
    )
    if hull.shape[0] >= 3:
        axis.fill(hull[:, 0], hull[:, 1], color=LIGHT, alpha=0.65, label="training convex hull")
        axis.plot(np.r_[hull[:, 0], hull[0, 0]], np.r_[hull[:, 1], hull[0, 1]], color=MID, linewidth=1.2)
    axis.scatter(train[:, 0], train[:, 1], s=50, color=MID, edgecolor=WHITE, linewidth=0.8, label="training structures", zorder=3)
    axis.plot(path[:, 0], path[:, 1], color=ORANGE, linewidth=2.8, marker="o", markersize=3.5, label="controlled middle-coil path", zorder=4)
    axis.scatter(path[0, 0], path[0, 1], s=85, facecolor=WHITE, edgecolor=BLUE, linewidth=2.0, zorder=5)
    axis.scatter(path[-1, 0], path[-1, 1], s=90, color=ORANGE, edgecolor=INK, linewidth=0.9, zorder=5)
    axis.annotate("anchor", xy=path[0], xytext=(8, 8), textcoords="offset points", fontsize=9.5, color=BLUE, fontweight="bold")
    axis.annotate("2.50 cm shift", xy=path[-1], xytext=(8, -18), textcoords="offset points", fontsize=9.5, color=ORANGE, fontweight="bold")
    axis.set_xlabel("Left coil-to-coil radial gap  (cm)")
    axis.set_ylabel("Right coil-to-coil radial gap  (cm)")
    low = min(float(np.min(train)), float(np.min(path)))
    high = max(float(np.max(train)), float(np.max(path)))
    padding = max(0.4, 0.08 * (high - low))
    axis.set_xlim(low - padding, high + padding)
    axis.set_ylim(low - padding, high + padding)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color=GRID, linewidth=0.7)
    axis.legend(frameon=False, loc="best", fontsize=9.0)
    fig.text(
        0.055,
        0.045,
        "Neither gap is present in the Dimension-UNO input. SDF records both; whether the path is inside the observed cloud remains visible rather than assumed.",
        fontsize=9.1,
        color=MID,
    )
    return _save(fig, out_dir, "option_p_physical_gap_space")


def _safe_log_ratio(after: np.ndarray, before: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask & np.isfinite(before) & np.isfinite(after) & (before > 0.0) & (after > 0.0)
    result = np.full(before.shape, np.nan, dtype=np.float64)
    result[valid] = 100.0 * np.log(after[valid] / before[valid])
    return result


def _plot_q_bohm_decomposition(out_dir: Path, data: dict[str, Any]) -> list[str]:
    fields = data["inference"]["sdf_fields"]
    plasma = np.asarray(data["plasma"], dtype=bool)
    density = _safe_log_ratio(
        np.asarray(fields[-1]["ni"], dtype=np.float64),
        np.asarray(fields[0]["ni"], dtype=np.float64),
        plasma,
    )
    temperature = 0.5 * _safe_log_ratio(
        np.asarray(fields[-1]["Te"], dtype=np.float64),
        np.asarray(fields[0]["Te"], dtype=np.float64),
        plasma,
    )
    total = _safe_log_ratio(
        np.asarray(data["inference"]["sdf_bohm"][-1], dtype=np.float64),
        np.asarray(data["inference"]["sdf_bohm"][0], dtype=np.float64),
        plasma,
    )
    valid = np.isfinite(density) & np.isfinite(temperature) & np.isfinite(total)
    residual = float(np.nanmax(np.abs((density + temperature - total)[valid])))
    maps_full = (density, temperature, total)
    rms = [float(np.sqrt(np.nanmean(values * values))) for values in maps_full]
    titles = (
        f"Ion density: 100 ln(ni₁/ni₀)  |  RMS {rms[0]:.1f}%",
        f"Electron temperature: 50 ln(Te₁/Te₀)  |  RMS {rms[1]:.1f}%",
        f"Total Bohm flux: 100 ln(Γ₁/Γ₀)  |  RMS {rms[2]:.1f}%",
    )
    r = np.asarray(data["r"], dtype=np.float64)
    z = np.asarray(data["z"], dtype=np.float64)
    plasma_rows, plasma_columns = np.where(plasma)
    pad = max(1, int(round(0.4 / float(data["grid_spacing_cm"]))))
    row_slice = slice(max(int(plasma_rows.min()) - pad, 0), min(int(plasma_rows.max()) + pad + 1, plasma.shape[0]))
    column_slice = slice(max(int(plasma_columns.min()) - pad, 0), min(int(plasma_columns.max()) + pad + 1, plasma.shape[1]))
    maps = tuple(values[row_slice, column_slice] for values in maps_full)
    r_crop = r[column_slice]
    z_crop = z[row_slice]
    extent = [float(r_crop.min()), float(r_crop.max()), float(z_crop.min()), float(z_crop.max())]
    limit = max(0.1, float(np.nanpercentile(np.abs(np.stack(maps)), 99.0)))

    fig, axes = plt.subplots(1, 3, figsize=(13.333, 5.75))
    fig.subplots_adjust(left=0.055, right=0.925, top=0.72, bottom=0.15, wspace=0.20)
    _header(
        fig,
        "Q. Physics decomposition of the predicted Bohm-flux response",
        "Endpoint minus anchor for a 2.50 cm middle-coil shift. The pointwise identity Γ ∝ ni√Te separates density and temperature contributions.",
    )
    image = None
    for axis, values, title in zip(axes, maps, titles, strict=True):
        image = axis.imshow(
            values,
            origin="lower",
            extent=extent,
            cmap="coolwarm",
            norm=colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_title(title, loc="left", fontsize=10.2, fontweight="bold")
        axis.set_xlabel("Radius r  (cm)")
        axis.set_ylabel("Axial position z  (cm)")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes, fraction=0.026, pad=0.02)
        cbar.set_label("Logarithmic change  (%)")
    fig.text(
        0.055,
        0.045,
        f"Identity check: maximum pointwise decomposition residual = {residual:.2e} percentage points. Checkpoint prediction only; no deformed-geometry simulation truth.",
        fontsize=9.1,
        color=MID,
    )
    return _save(fig, out_dir, "option_q_bohm_physics_decomposition")


def _plot_r_wafer_regions(out_dir: Path, data: dict[str, Any]) -> list[str]:
    shifts = np.asarray(data["shifts"], dtype=np.float64)
    radii = np.asarray(data["inference"]["radial_centers"], dtype=np.float64)
    profiles = np.asarray(data["inference"]["sdf_profiles"], dtype=np.float64)
    reference = np.maximum(np.abs(profiles[0]), 1.0e-30)
    relative = 100.0 * (profiles - profiles[0][None]) / reference[None]
    one_third = float(np.min(radii) + (np.max(radii) - np.min(radii)) / 3.0)
    two_thirds = float(np.min(radii) + 2.0 * (np.max(radii) - np.min(radii)) / 3.0)
    center = radii <= one_third
    edge = radii >= two_thirds
    center_change = np.mean(relative[:, center], axis=1)
    edge_change = np.mean(relative[:, edge], axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13.333, 5.55))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.72, bottom=0.19, wspace=0.28)
    _header(
        fig,
        "R. Predicted wafer-flux response by radial region",
        "All values are changes from the anchor wafer profile. Dimension-UNO is exactly 0% because every controlled layout has the same seven-scalar input.",
    )
    axes[0].axhline(0.0, color=INK, linewidth=1.1, linestyle="--", label="Dimension-UNO: 0%")
    axes[0].plot(shifts, center_change, color=BLUE, linewidth=2.7, marker="o", markersize=3.4, label=f"center r ≤ {one_third:.1f} cm")
    axes[0].plot(shifts, edge_change, color=ORANGE, linewidth=2.7, marker="s", markersize=3.2, label=f"edge r ≥ {two_thirds:.1f} cm")
    axes[0].set_title("Regional mean response along the path", loc="left", fontweight="bold")
    axes[0].set_xlabel("Middle-coil shift  (cm)")
    axes[0].set_ylabel("Mean radial-bin flux change  (%)")
    axes[0].grid(axis="y", color=GRID, linewidth=0.7)
    axes[0].legend(frameon=False, loc="best", fontsize=8.8)

    axes[1].axhline(0.0, color=INK, linewidth=1.1, linestyle="--")
    axes[1].plot(radii, relative[-1], color=GREEN, linewidth=2.8, marker="o", markersize=4.0)
    axes[1].axvspan(float(radii.min()), one_third, color=BLUE, alpha=0.08)
    axes[1].axvspan(two_thirds, float(radii.max()), color=ORANGE, alpha=0.08)
    axes[1].set_title("Endpoint radial response", loc="left", fontweight="bold")
    axes[1].set_xlabel("Wafer radius r  (cm)")
    axes[1].set_ylabel("Bohm-flux change from anchor  (%)")
    axes[1].grid(axis="y", color=GRID, linewidth=0.7)
    fig.text(
        0.055,
        0.045,
        "The plot reports what the trained checkpoint actually predicts; it does not establish physical accuracy for the unsimulated layouts.",
        fontsize=9.1,
        color=MID,
    )
    return _save(fig, out_dir, "option_r_wafer_regional_response")


def _build_report(out_dir: Path, data: dict[str, Any], generated: list[str], args: argparse.Namespace) -> None:
    coverage = data["coverage_rows"][-1]
    train_gap = np.asarray([(left, right) for left, right, _ in data["train_gaps"]], dtype=np.float64)
    endpoint_gap = np.asarray(data["candidate_gaps"][-1], dtype=np.float64)
    train_loo = np.asarray(data["multiscale_train_loo"], dtype=np.float64)
    candidate = np.asarray(data["multiscale_candidate_nearest"], dtype=np.float64)
    outside_fraction = 100.0 * float(np.mean(data["endpoint_violation_cm"][data["near_mask"]] > 1.0e-7))
    plasma = np.asarray(data["plasma"], dtype=bool)
    fields = data["inference"]["sdf_fields"]
    density_log = _safe_log_ratio(
        np.asarray(fields[-1]["ni"], dtype=np.float64),
        np.asarray(fields[0]["ni"], dtype=np.float64),
        plasma,
    )
    temperature_log = 0.5 * _safe_log_ratio(
        np.asarray(fields[-1]["Te"], dtype=np.float64),
        np.asarray(fields[0]["Te"], dtype=np.float64),
        plasma,
    )
    bohm_log = _safe_log_ratio(
        np.asarray(data["inference"]["sdf_bohm"][-1], dtype=np.float64),
        np.asarray(data["inference"]["sdf_bohm"][0], dtype=np.float64),
        plasma,
    )
    decomposition_valid = np.isfinite(density_log) & np.isfinite(temperature_log) & np.isfinite(bohm_log)
    radii = np.asarray(data["inference"]["radial_centers"], dtype=np.float64)
    profiles = np.asarray(data["inference"]["sdf_profiles"], dtype=np.float64)
    profile_change = 100.0 * (profiles - profiles[0][None]) / np.maximum(np.abs(profiles[0][None]), 1.0e-30)
    one_third = float(np.min(radii) + (np.max(radii) - np.min(radii)) / 3.0)
    two_thirds = float(np.min(radii) + 2.0 * (np.max(radii) - np.min(radii)) / 3.0)
    summary = {
        "scope": {
            "anchor_case": str(args.anchor_case),
            "training_unique_structures": int(train_loo.shape[0]),
            "training_three_coil_structures": int(train_gap.shape[0]),
            "controlled_layouts": int(len(data["shifts"])),
            "maximum_middle_coil_shift_cm": float(data["shifts"][-1]),
            "support_z_min_cm": float(args.support_z_min_cm),
            "near_boundary_cm": float(args.near_boundary_cm),
            "near_boundary_cell_count": int(np.count_nonzero(data["near_mask"])),
        },
        "representation_states": {
            "physical_layouts": int(len(data["shifts"])),
            "dimension_uno_distinct_inputs": 1,
            "sdf_uno_distinct_inputs": int(data["distinct_sdf_states"]),
        },
        "endpoint_multiscale_sdf_distance_cm": {
            "mean": float(candidate[-1, 0]),
            "p95": float(candidate[-1, 1]),
            "maximum": float(candidate[-1, 2]),
            "not_more_novel_than_training_loo_max": [
                bool(candidate[-1, i] <= np.max(train_loo[:, i])) for i in range(3)
            ],
        },
        "endpoint_pointwise_coverage_pct": {
            "sdf_all_roi": float(coverage["sdf_coverage_all_roi_pct"]),
            "sdf_near_coil": float(coverage["sdf_coverage_near_coil_pct"]),
            "source_all_roi": float(coverage["source_coverage_all_roi_pct"]),
            "source_near_coil": float(coverage["source_coverage_near_coil_pct"]),
            "sdf_near_coil_outside_pct": outside_fraction,
        },
        "physical_gap_cm": {
            "training_left_min_max": [float(np.min(train_gap[:, 0])), float(np.max(train_gap[:, 0]))],
            "training_right_min_max": [float(np.min(train_gap[:, 1])), float(np.max(train_gap[:, 1]))],
            "endpoint_left": float(endpoint_gap[0]),
            "endpoint_right": float(endpoint_gap[1]),
        },
        "endpoint_predicted_bohm_decomposition_pct": {
            "ion_density_log_rms": float(np.sqrt(np.nanmean(density_log * density_log))),
            "electron_temperature_half_log_rms": float(np.sqrt(np.nanmean(temperature_log * temperature_log))),
            "bohm_flux_log_rms": float(np.sqrt(np.nanmean(bohm_log * bohm_log))),
            "maximum_identity_residual_percentage_points": float(
                np.max(np.abs((density_log + temperature_log - bohm_log)[decomposition_valid]))
            ),
        },
        "endpoint_predicted_wafer_response_pct": {
            "center_radius_max_cm": one_third,
            "center_mean_radial_bin_change": float(np.mean(profile_change[-1, radii <= one_third])),
            "edge_radius_min_cm": two_thirds,
            "edge_mean_radial_bin_change": float(np.mean(profile_change[-1, radii >= two_thirds])),
            "dimension_uno_all_regions": 0.0,
        },
        "data_quality": data["quality_profile"],
        "anchor_feature_reconstruction_max_abs_error": data["anchor_reconstruction"],
        "required_caveat": "No simulation truth exists for the deformed layouts. Representation support and checkpoint response do not establish accuracy.",
        "generated_files": generated,
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    readme = f"""# UNO structural-support suite v5

This suite is separate from v3/v4 and from all training/model code. It uses saved data and completed checkpoints only.

## The logical claim tested

1. **Dimension-UNO:** the controlled middle-coil coordinate is absent. All {len(data['shifts'])} physical layouts map to one unchanged input, so the actual model cannot define interpolation/extrapolation along that coordinate.
2. **SDF-UNO:** every layout has a distinct spatial input. This establishes representability, not automatically interpolation.
3. **Empirical structural support:** v5 tests support with global/local/worst-case SDF differences, pointwise training envelopes, and two physical gap coordinates.
4. **Inference behavior:** v5 then interprets the checkpoint response through Bohm physics and wafer-region changes.

## What the current case actually says

- The endpoint is no more novel than the most isolated training structure under mean, 95th-percentile, or maximum SDF-field difference.
- {coverage['sdf_coverage_near_coil_pct']:.2f}% of endpoint near-coil SDF cells are inside the pointwise training min-max.
- However, the endpoint right radial gap is {endpoint_gap[1]:.2f} cm, below the observed three-coil training minimum of {np.min(train_gap[:, 1]):.2f} cm. The controlled path leaves the equal-gap training cloud in the physical two-gap plane.
- Therefore the defensible wording is: **SDF removes the unrepresented geometry direction and enables structure-conditioned inference, but this case is not universally interpolation; the verdict depends on the stated structural metric.**

## Figure map

| Figure | Question | Direct axes / quantity | Intended use |
|---|---|---|---|
| M | Is the candidate close only on average, or also locally? | physical shift (cm) vs mean / p95 / max SDF difference (cm) | numerical calculation + data science |
| N | How much of the actual SDF-UNO input falls outside pointwise support? | physical shift (cm) vs cells outside train min-max (%) | representation support |
| O | Where is the endpoint outside the training envelope? | physical r-z space (cm) and envelope excess (cm) | spatial diagnosis |
| P | Is the geometry inside the training cloud in interpretable coordinates? | left and right coil edge gaps (cm) | semiconductor / geometry design |
| Q | Why does predicted Bohm flux change? | r-z maps of density, temperature, and total log response (%) | plasma physics |
| R | What changes at the wafer? | shift or wafer radius (cm) vs predicted flux change (%) | process engineering |

## Essential caveat

SDF makes the hidden deformation **representable**. Calling it **interpolation** requires a stated structural-support definition. Pointwise min-max coverage is marginal, and similarity to training inputs is not a prediction-accuracy certificate. There is no simulation truth for the deformed layouts.

## Reproduce

```powershell
python experiments/conference/scripts/plot_icp_uno_structural_support_suite_v5.py
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    v3._style()
    data = _prepare_v5(args)

    generated: list[str] = []
    generated.extend(_plot_m_multiscale_novelty(out_dir, data))
    generated.extend(_plot_n_pointwise_coverage(out_dir, data))
    generated.extend(_plot_o_envelope_map(out_dir, data))
    generated.extend(_plot_p_physical_gap_space(out_dir, data))
    generated.extend(_plot_q_bohm_decomposition(out_dir, data))
    generated.extend(_plot_r_wafer_regions(out_dir, data))
    _write_csv(out_dir / "pointwise_coverage_path.csv", data["coverage_rows"])

    multiscale_rows = []
    for index, shift in enumerate(data["shifts"]):
        multiscale_rows.append(
            {
                "middle_coil_shift_cm": float(shift),
                "nearest_train_mean_abs_sdf_cm": float(data["multiscale_candidate_nearest"][index, 0]),
                "nearest_train_p95_abs_sdf_cm": float(data["multiscale_candidate_nearest"][index, 1]),
                "nearest_train_max_abs_sdf_cm": float(data["multiscale_candidate_nearest"][index, 2]),
                "left_edge_gap_cm": float(data["candidate_gaps"][index, 0]),
                "right_edge_gap_cm": float(data["candidate_gaps"][index, 1]),
            }
        )
    _write_csv(out_dir / "structural_path_metrics.csv", multiscale_rows)
    _build_report(out_dir, data, generated, args)
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
