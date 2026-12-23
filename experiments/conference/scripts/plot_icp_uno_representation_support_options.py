"""Build conference figure options for ICP UNO Dimension-versus-SDF support.

The figures deliberately separate three questions that are often conflated:

1. Can the representation encode the geometry?
2. Is the candidate inside the observed training support?
3. Has predictive accuracy for that candidate class been validated by ICP?

The output is an exploratory conference package.  It does not replace the
adopted optimization package or claim high-fidelity validation.
"""

from __future__ import annotations

import argparse
import csv
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import TwoSlopeNorm
import numpy as np


ROOT = Path(__file__).resolve().parents[3]

DATASET_INDEX = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1/index_ignited.csv"
SPLIT_JSON = ROOT / (
    "runs/icp_axisymmetric_operator_case_v1/final/union_sdf/u_no/seed_1237/"
    "preprocessing/split/split_structure_holdout_v1.json"
)
CASE_PACK = ROOT / (
    "runs/icp_axisymmetric_operator_case_v1/final/union_sdf/u_no/seed_1237/"
    "preprocessing/features/case_structure_feature_pack.npz"
)
STATIC_PACK = ROOT / (
    "runs/icp_axisymmetric_operator_case_v1/final/union_sdf/u_no/seed_1237/"
    "preprocessing/features/static_spatial_feature_pack.npz"
)
CANDIDATE_SUMMARY = ROOT / (
    "runs/icp_axisymmetric_operator_case_v1/optimization_size_min1_uno_train1237_optseed8191/"
    "union_sdf/summary.json"
)
MODEL_RMSE = ROOT / "reports/icp_conference_materials/model_family_rmse/model_family_rmse.csv"
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_representation_support_options"


BLUE = "#0072B2"
ORANGE = "#D55E00"
GOLD = "#E69F00"
INK = "#172033"
MID = "#657086"
LIGHT = "#D9DEE8"
XLIGHT = "#F3F5F8"
GRID = "#D8DDE6"
WHITE = "#FFFFFF"


@dataclass(frozen=True)
class CoilLayout:
    centers_r: np.ndarray
    centers_z: np.ndarray
    sizes: np.ndarray

    @property
    def count(self) -> int:
        return int(self.centers_r.size)

    @property
    def spacing_std(self) -> float:
        if self.count <= 2:
            return 0.0
        return float(np.std(np.diff(self.centers_r), ddof=0))

    @property
    def height_span(self) -> float:
        return float(np.ptp(self.centers_z)) if self.count else 0.0

    @property
    def size_span(self) -> float:
        return float(np.ptp(self.sizes)) if self.count else 0.0


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 12,
            "axes.titlesize": 17,
            "axes.labelsize": 13,
            "axes.edgecolor": INK,
            "axes.linewidth": 1.1,
            "axes.facecolor": WHITE,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "axes.titlecolor": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    outputs: list[str] = []
    for suffix, kwargs in (
        ("png", {"dpi": 180}),
        ("pdf", {}),
        ("svg", {}),
    ):
        target = out_dir / f"{stem}.{suffix}"
        fig.savefig(target, bbox_inches="tight", **kwargs)
        outputs.append(target.name)
    plt.close(fig)
    return outputs


def _figure_header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.055, 0.955, title, fontsize=23, fontweight="bold", color=INK, va="top")
    fig.text(0.055, 0.905, subtitle, fontsize=12.5, color=MID, va="top")


def _figure_footer(fig: plt.Figure, takeaway: str, limit: str) -> None:
    fig.add_artist(
        patches.FancyBboxPatch(
            (0.055, 0.014),
            0.89,
            0.105,
            boxstyle="round,pad=0.009,rounding_size=0.008",
            transform=fig.transFigure,
            facecolor=XLIGHT,
            edgecolor=LIGHT,
            linewidth=1.0,
        )
    )
    fig.text(0.075, 0.086, "WHAT THIS FIGURE SHOWS", fontsize=9.5, fontweight="bold", color=INK)
    fig.text(
        0.075,
        0.067,
        textwrap.fill(takeaway, width=62),
        fontsize=9.6,
        color=INK,
        va="top",
        linespacing=1.13,
    )
    fig.text(0.56, 0.086, "IT DOES NOT PROVE", fontsize=9.5, fontweight="bold", color=INK)
    fig.text(
        0.56,
        0.067,
        textwrap.fill(limit, width=54),
        fontsize=9.6,
        color=MID,
        va="top",
        linespacing=1.13,
    )


def _training_rows_and_structures() -> tuple[list[dict[str, str]], list[dict[str, str]], set[str]]:
    rows = _load_csv(DATASET_INDEX)
    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    train_ids = {str(value) for value in split["train"]}
    train_rows = [row for row in rows if row["case_id"] in train_ids]
    first_by_group: dict[str, dict[str, str]] = {}
    for row in train_rows:
        first_by_group.setdefault(row["base_case_id"], row)
    return train_rows, list(first_by_group.values()), train_ids


def _regular_layout(row: dict[str, str]) -> CoilLayout:
    count = int(round(float(row["nncoil"])))
    ll = float(row["llcoil"])
    rrc = float(row["rrc"])
    rrce = float(row["rrce"])
    zzc = float(row["zzc"])
    pitch = (rrce - rrc) / float(count)
    centers_r = np.asarray([rrc + i * pitch + 0.5 * ll for i in range(count)], dtype=np.float64)
    centers_z = np.full(count, 14.0 + zzc + 0.5 * ll, dtype=np.float64)
    sizes = np.full(count, ll, dtype=np.float64)
    return CoilLayout(centers_r=centers_r, centers_z=centers_z, sizes=sizes)


def _candidate_layout(summary: dict[str, Any]) -> CoilLayout:
    best = dict(summary["best"])
    count = int(best["nncoil"])
    centers_r = np.asarray([float(best[f"r_center_{i:02d}"]) for i in range(1, count + 1)])
    centers_z = np.asarray([float(best[f"z_center_{i:02d}"]) for i in range(1, count + 1)])
    sizes = np.asarray([float(best[f"coil_size_{i:02d}"]) for i in range(1, count + 1)])
    return CoilLayout(centers_r=centers_r, centers_z=centers_z, sizes=sizes)


def _draw_layout(ax: plt.Axes, layout: CoilLayout, color: str, title: str) -> None:
    for r, z, size in zip(layout.centers_r, layout.centers_z, layout.sizes, strict=True):
        ax.add_patch(
            patches.Rectangle(
                (float(r - 0.5 * size), float(z - 0.5 * size)),
                float(size),
                float(size),
                facecolor=color,
                edgecolor=INK,
                linewidth=1.2,
            )
        )
    ax.set_xlim(0, 22)
    ax.set_ylim(13.5, 21)
    ax.set_aspect("equal")
    ax.set_title(title, loc="left", fontweight="bold", pad=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(LIGHT)


def _plot_input_contract(
    out_dir: Path, regular: CoilLayout, candidate: CoilLayout
) -> list[str]:
    fig = plt.figure(figsize=(13.333, 7.5))
    _figure_header(
        fig,
        "How geometry information enters the two UNO models",
        "Same plasma targets and UNO backbone; the geometry representation changes what the model can distinguish.",
    )

    gs = fig.add_gridspec(2, 4, left=0.055, right=0.945, top=0.84, bottom=0.15, wspace=0.25, hspace=0.42)
    ax_regular_d = fig.add_subplot(gs[0, 0])
    ax_flexible_d = fig.add_subplot(gs[0, 1])
    ax_vector = fig.add_subplot(gs[0, 2])
    ax_uno_d = fig.add_subplot(gs[0, 3])
    ax_regular_s = fig.add_subplot(gs[1, 0])
    ax_flexible_s = fig.add_subplot(gs[1, 1])
    ax_field = fig.add_subplot(gs[1, 2])
    ax_uno_s = fig.add_subplot(gs[1, 3])

    _draw_layout(ax_regular_d, regular, BLUE, "Regular layout")
    _draw_layout(ax_flexible_d, candidate, ORANGE, "Flexible layout")
    _draw_layout(ax_regular_s, regular, BLUE, "Regular layout")
    _draw_layout(ax_flexible_s, candidate, ORANGE, "Flexible layout")

    for ax in (ax_vector, ax_uno_d, ax_field, ax_uno_s):
        ax.axis("off")

    ax_vector.add_patch(
        patches.FancyBboxPatch(
            (0.06, 0.12),
            0.88,
            0.74,
            boxstyle="round,pad=0.03",
            facecolor="#E7F1F8",
            edgecolor=BLUE,
            linewidth=2,
            transform=ax_vector.transAxes,
        )
    )
    ax_vector.text(0.5, 0.73, "Dimension input", ha="center", va="center", fontweight="bold", fontsize=16, color=BLUE, transform=ax_vector.transAxes)
    ax_vector.text(
        0.5,
        0.50,
        "7 broadcast scalars\nllcoil, rrc, nncoil, rrce,\nzzc, pp, pp0",
        ha="center",
        va="center",
        fontsize=11.5,
        transform=ax_vector.transAxes,
    )
    ax_vector.text(
        0.5,
        0.22,
        "No variables for unequal spacing,\nindividual height,\nor individual size",
        ha="center",
        va="center",
        fontsize=9.7,
        color=MID,
        transform=ax_vector.transAxes,
    )

    ax_field.add_patch(
        patches.FancyBboxPatch(
            (0.06, 0.12),
            0.88,
            0.74,
            boxstyle="round,pad=0.03",
            facecolor="#FFF1E8",
            edgecolor=ORANGE,
            linewidth=2,
            transform=ax_field.transAxes,
        )
    )
    grid_x, grid_y, grid_w, grid_h = 0.18, 0.34, 0.64, 0.30
    n_col, n_row = 14, 8
    blocks = {(2, 2), (2, 3), (3, 2), (3, 3), (7, 3), (7, 4), (8, 3), (8, 4), (11, 5), (12, 5)}
    for row in range(n_row):
        for col in range(n_col):
            occupied = (col, row) in blocks
            ax_field.add_patch(
                patches.Rectangle(
                    (grid_x + col * grid_w / n_col, grid_y + row * grid_h / n_row),
                    grid_w / n_col,
                    grid_h / n_row,
                    facecolor=ORANGE if occupied else WHITE,
                    edgecolor="#E8C9B8" if occupied else LIGHT,
                    linewidth=0.35,
                    alpha=0.96 if occupied else 0.88,
                    transform=ax_field.transAxes,
                )
            )
    ax_field.text(0.5, 0.74, "SDF input", ha="center", va="center", fontweight="bold", fontsize=16, color=ORANGE, transform=ax_field.transAxes)
    ax_field.text(
        0.5,
        0.22,
        "2 scalars + 7 spatial channels\nGeometry remains visible\non the grid",
        ha="center",
        va="center",
        fontsize=9.7,
        color=MID,
        transform=ax_field.transAxes,
    )

    for ax, color, label in (
        (ax_uno_d, BLUE, "Dimension UNO"),
        (ax_uno_s, ORANGE, "SDF-UNO"),
    ):
        ax.add_patch(
            patches.FancyBboxPatch(
                (0.13, 0.30), 0.74, 0.42, boxstyle="round,pad=0.04", facecolor=WHITE, edgecolor=color, linewidth=2.5
            )
        )
        ax.text(0.5, 0.57, label, ha="center", va="center", fontsize=17, fontweight="bold", color=color)
        ax.text(0.5, 0.42, "ne / ni / Te / phi", ha="center", va="center", fontsize=11.5, color=INK)

    fig.text(0.055, 0.847, "DIMENSION", color=BLUE, fontsize=13, fontweight="bold")
    fig.text(0.055, 0.502, "SDF", color=ORANGE, fontsize=13, fontweight="bold")
    fig.text(0.425, 0.683, "geometry freedom is collapsed", color=BLUE, fontsize=10.5, ha="center")
    fig.text(0.425, 0.337, "geometry freedom is retained", color=ORANGE, fontsize=10.5, ha="center")

    _figure_footer(
        fig,
        "SDF keeps geometry changes observable without adding hand-designed dimension variables.",
        "That a flexible layout is inside the training distribution or physically accurate.",
    )
    return _save_figure(fig, out_dir, "01_input_information_contract")


def _quantiles(values: Iterable[float]) -> tuple[float, float, float, float]:
    arr = np.asarray(list(values), dtype=np.float64)
    return tuple(float(v) for v in np.quantile(arr, [0.0, 0.05, 0.95, 1.0]))


def _plot_support_audit(
    out_dir: Path,
    train_rows: list[dict[str, str]],
    train_structures: list[dict[str, str]],
    candidate_best: dict[str, Any],
    candidate: CoilLayout,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    variables = ["llcoil", "rrc", "nncoil", "rrce", "zzc", "pp", "pp0"]
    labels = {
        "llcoil": "Common side length",
        "rrc": "Inner radial limit",
        "nncoil": "Coil count",
        "rrce": "Outer radial limit",
        "zzc": "Height parameter",
        "pp": "Process condition pp",
        "pp0": "Process condition pp0",
    }
    range_rows: list[dict[str, Any]] = []
    for variable in variables:
        source_rows = train_rows if variable in {"pp", "pp0"} else train_structures
        values = [float(row[variable]) for row in source_rows]
        minimum, p05, p95, maximum = _quantiles(values)
        value = float(candidate_best[variable]) if variable != "nncoil" else float(candidate_best["nncoil"])
        normalized = (value - minimum) / max(maximum - minimum, 1e-12)
        range_rows.append(
            {
                "variable": variable,
                "label": labels[variable],
                "train_min": minimum,
                "train_p05": p05,
                "train_p95": p95,
                "train_max": maximum,
                "candidate": value,
                "candidate_normalized_to_train_range": normalized,
                "inside_train_marginal_range": bool(minimum <= value <= maximum),
                "grain": "operation" if variable in {"pp", "pp0"} else "base_structure",
            }
        )

    structural_rows = [
        {
            "metric": "spacing_std",
            "label": "Center-spacing standard deviation",
            "train_value": 0.0,
            "candidate_value": candidate.spacing_std,
            "unit": "cm",
            "support_interpretation": "outside: all training layouts use equal spacing",
        },
        {
            "metric": "height_span",
            "label": "Center-height span",
            "train_value": 0.0,
            "candidate_value": candidate.height_span,
            "unit": "cm",
            "support_interpretation": "outside: all training layouts use a common height",
        },
        {
            "metric": "size_span",
            "label": "Coil-size span",
            "train_value": 0.0,
            "candidate_value": candidate.size_span,
            "unit": "cm",
            "support_interpretation": "outside: all training layouts use a common size",
        },
    ]

    fig = plt.figure(figsize=(13.333, 7.5))
    _figure_header(
        fig,
        "Marginal input range and structural training support",
        "Training support: 287 operations and 48 unique training structures. Star = adopted SDF candidate.",
    )
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.945, top=0.79, bottom=0.205, width_ratios=(1.35, 1.0), wspace=0.30)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(-0.08, 1.38)
    ax.set_ylim(-0.8, len(range_rows) - 0.2)
    ax.set_yticks(range(len(range_rows)))
    ax.set_yticklabels([row["label"] for row in range_rows])
    ax.invert_yaxis()
    ax.set_xlabel("Position within the training marginal min–max range")
    ax.set_title("A. Common scalar conditions", loc="left", fontweight="bold")
    ax.axvspan(0, 1, color="#EEF2F6", zorder=0)
    ax.axvline(0, color=MID, linewidth=1)
    ax.axvline(1, color=MID, linewidth=1)
    for index, row in enumerate(range_rows):
        span = max(float(row["train_max"]) - float(row["train_min"]), 1e-12)
        p05 = (float(row["train_p05"]) - float(row["train_min"])) / span
        p95 = (float(row["train_p95"]) - float(row["train_min"])) / span
        x = float(row["candidate_normalized_to_train_range"])
        ax.hlines(index, 0, 1, color=LIGHT, linewidth=6, zorder=1)
        ax.hlines(index, p05, p95, color=BLUE, linewidth=7, alpha=0.45, zorder=2)
        ax.plot(x, index, marker="*", markersize=16, color=ORANGE, markeredgecolor=INK, markeredgewidth=0.8, zorder=3)
        value = float(row["candidate"])
        formatter = f"{value:.4g}"
        ax.text(1.06, index, formatter, va="center", fontsize=10.5, color=INK)
    ax.text(
        0.98,
        0.985,
        "gray: min–max   blue: 5–95%   star: candidate",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.2,
        color=MID,
    )
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    right = gs[0, 1].subgridspec(3, 1, hspace=0.62)
    for index, row in enumerate(structural_rows):
        axis = fig.add_subplot(right[index, 0])
        value = float(row["candidate_value"])
        xmax = max(value * 1.22, 0.05)
        axis.barh([0], [value], height=0.36, color=ORANGE, edgecolor=INK, linewidth=1.0)
        axis.axvline(0, color=BLUE, linewidth=3.0)
        axis.set_xlim(0, xmax)
        axis.set_yticks([])
        axis.set_xlabel("cm", fontsize=10)
        axis.set_title(row["label"], loc="left", fontsize=12.5, fontweight="bold", pad=3)
        axis.text(value, 0, f"  candidate {value:.4g} cm", va="center", fontsize=10.5, color=INK)
        axis.text(
            0.015,
            0.92,
            "training = 0",
            transform=axis.transAxes,
            va="top",
            fontsize=8.8,
            color=BLUE,
            bbox={"facecolor": WHITE, "edgecolor": BLUE, "alpha": 0.92, "pad": 1.5},
        )
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="x", color=GRID, linewidth=0.7)
    fig.text(0.64, 0.825, "B. Geometry freedoms absent from training", fontweight="bold", fontsize=14)

    _figure_footer(
        fig,
        "The candidate is marginally in range for shared variables, but off-support in three layout directions.",
        "Joint multivariate interpolation or predictive accuracy for flexible layouts.",
    )
    return _save_figure(fig, out_dir, "02_marginal_range_vs_structural_support"), range_rows, structural_rows


def _plot_local_vs_global(
    out_dir: Path,
    train_structures: list[dict[str, str]],
    candidate: CoilLayout,
) -> tuple[list[str], list[dict[str, Any]]]:
    train_layouts = [_regular_layout(row) for row in train_structures]
    train_r = np.concatenate([layout.centers_r for layout in train_layouts])
    train_z = np.concatenate([layout.centers_z for layout in train_layouts])
    train_size = np.concatenate([layout.sizes for layout in train_layouts])

    component_rows: list[dict[str, Any]] = []
    for index, (r, z, size) in enumerate(
        zip(candidate.centers_r, candidate.centers_z, candidate.sizes, strict=True), start=1
    ):
        component_rows.append(
            {
                "candidate_coil": index,
                "r_center_cm": float(r),
                "z_center_cm": float(z),
                "side_length_cm": float(size),
                "r_inside_train_part_range": bool(train_r.min() <= r <= train_r.max()),
                "z_inside_train_part_range": bool(train_z.min() <= z <= train_z.max()),
                "size_inside_train_part_range": bool(train_size.min() <= size <= train_size.max()),
            }
        )

    fig = plt.figure(figsize=(13.333, 7.5))
    _figure_header(
        fig,
        "Local coil components are familiar; the joint layout is new",
        f"Gray circles: {train_r.size} coils from 48 training structures. Orange stars: adopted {candidate.count}-coil SDF candidate.",
    )
    gs = fig.add_gridspec(1, 2, left=0.065, right=0.945, top=0.83, bottom=0.16, width_ratios=(1.28, 1.0), wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    sizes = 30.0 + 75.0 * np.square(train_size)
    ax.scatter(train_r, train_z, s=sizes, c="#AEB6C5", edgecolors=WHITE, linewidths=0.45, alpha=0.72, label="Training coil components")
    ax.scatter(
        candidate.centers_r,
        candidate.centers_z,
        s=170.0 + 95.0 * np.square(candidate.sizes),
        c=ORANGE,
        marker="*",
        edgecolors=INK,
        linewidths=1.1,
        label="Candidate coils",
        zorder=5,
    )
    for index, (r, z) in enumerate(zip(candidate.centers_r, candidate.centers_z, strict=True), start=1):
        ax.annotate(f"C{index}", (r, z), xytext=(7, 7), textcoords="offset points", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Coil center r (cm)")
    ax.set_ylabel("Coil center z (cm)")
    ax.set_xlim(0, 30)
    ax.set_ylim(14, 22)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_title("A. Component-level coverage", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, edgecolor=LIGHT)

    right = gs[0, 1].subgridspec(2, 1, height_ratios=(1.15, 1.0), hspace=0.36)
    range_ax = fig.add_subplot(right[0, 0])
    component_metrics = [
        ("Center r", train_r, candidate.centers_r, "cm"),
        ("Center z", train_z, candidate.centers_z, "cm"),
        ("Side length", train_size, candidate.sizes, "cm"),
    ]
    range_ax.set_xlim(-0.05, 1.35)
    range_ax.set_ylim(-0.6, 2.6)
    range_ax.set_yticks(range(3), labels=[item[0] for item in component_metrics])
    range_ax.invert_yaxis()
    range_ax.set_title("B. Candidate parts within training marginal ranges", loc="left", fontsize=13, fontweight="bold")
    for idx, (_, train_values, candidate_values, _) in enumerate(component_metrics):
        lo = float(train_values.min())
        hi = float(train_values.max())
        normalized = (candidate_values - lo) / max(hi - lo, 1e-12)
        range_ax.hlines(idx, 0, 1, color=LIGHT, linewidth=7)
        range_ax.hlines(idx, float(normalized.min()), float(normalized.max()), color=ORANGE, linewidth=7)
        range_ax.scatter(normalized, np.full_like(normalized, idx), color=ORANGE, edgecolor=INK, s=45, zorder=3)
        range_ax.text(1.04, idx, f"train [{lo:.3g}, {hi:.3g}]", va="center", fontsize=9.5, color=MID)
    range_ax.set_xlabel("Normalized training component range")
    range_ax.grid(axis="x", color=GRID, linewidth=0.7)
    range_ax.spines[["top", "right", "left"]].set_visible(False)
    range_ax.tick_params(axis="y", length=0)

    novelty_ax = fig.add_subplot(right[1, 0])
    novelty_ax.axis("off")
    novelty_ax.set_title("C. But the combination is off the training manifold", loc="left", fontsize=13, fontweight="bold")
    novelty_items = [
        ("spacing std", candidate.spacing_std),
        ("height span", candidate.height_span),
        ("size span", candidate.size_span),
    ]
    for idx, (label, value) in enumerate(novelty_items):
        y = 0.73 - 0.28 * idx
        novelty_ax.add_patch(
            patches.FancyBboxPatch((0.02, y - 0.09), 0.94, 0.18, boxstyle="round,pad=0.015", facecolor=XLIGHT, edgecolor=LIGHT)
        )
        novelty_ax.text(0.06, y, label, va="center", fontsize=11.5, color=INK)
        novelty_ax.text(0.64, y, "train\n0", va="center", ha="center", fontsize=9.2, color=BLUE, linespacing=1.0)
        novelty_ax.text(
            0.86,
            y,
            f"candidate\n{value:.4g} cm",
            va="center",
            ha="center",
            fontsize=9.1,
            color=ORANGE,
            fontweight="bold",
            linespacing=1.0,
        )

    _figure_footer(
        fig,
        "SDF can recombine familiar local coil motifs into a layout that the Dimension input cannot describe.",
        "That UNO learned independent parts or that the new global arrangement is in-distribution.",
    )
    return _save_figure(fig, out_dir, "03_local_components_vs_global_layout"), component_rows


def _continuous_sdf_and_source(
    layout: CoilLayout, r: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    dr = float(np.median(np.diff(r[0, :])))
    dz = float(np.median(np.diff(z[:, 0])))
    union_sdf = np.full(r.shape, 1.0e6, dtype=np.float64)
    source = np.zeros(r.shape, dtype=np.float64)
    for center_r, center_z, size in zip(
        layout.centers_r, layout.centers_z, layout.sizes, strict=True
    ):
        q_r = np.abs(r - center_r) / dr - 0.5 * size / dr
        q_z = np.abs(z - center_z) / dz - 0.5 * size / dz
        rectangle = np.maximum(q_r, 0.0) + np.maximum(q_z, 0.0) + np.minimum(
            np.maximum(q_r, q_z), 0.0
        )
        union_sdf = np.minimum(union_sdf, rectangle)
        outside = np.sqrt(np.square(np.maximum(q_r, 0.0)) + np.square(np.maximum(q_z, 0.0)) + 1.0e-12)
        source += np.exp(-outside / 4.0)
    return (union_sdf + 1.0).astype(np.float32), (source / float(layout.count)).astype(np.float32)


def _plot_nearest_sdf(
    out_dir: Path,
    train_structures: list[dict[str, str]],
    train_ids: set[str],
    candidate: CoilLayout,
) -> tuple[list[str], list[dict[str, Any]]]:
    with np.load(CASE_PACK, allow_pickle=False) as pack:
        case_data = np.asarray(pack["data"], dtype=np.float32)
        case_channels = [str(value) for value in pack["channels"]]
        case_ids = [str(value) for value in pack["case_ids"]]
    with np.load(STATIC_PACK, allow_pickle=False) as pack:
        static_data = np.asarray(pack["data"], dtype=np.float32)
        static_channels = [str(value) for value in pack["channels"]]

    sdf_index = case_channels.index("part_sdf_union")
    source_index = case_channels.index("part_source_mean")
    r = static_data[static_channels.index("x")]
    z = static_data[static_channels.index("y")]
    candidate_sdf, candidate_source = _continuous_sdf_and_source(candidate, r, z)

    dataset_rows = _load_csv(DATASET_INDEX)
    row_by_case = {row["case_id"]: row for row in dataset_rows}
    first_train_case_by_group: dict[str, str] = {}
    for case_id in case_ids:
        if case_id not in train_ids:
            continue
        row = row_by_case[case_id]
        if int(round(float(row["nncoil"]))) != candidate.count:
            continue
        first_train_case_by_group.setdefault(row["base_case_id"], case_id)

    case_index = {case_id: index for index, case_id in enumerate(case_ids)}
    roi = z >= 13.5
    candidate_boundary = np.exp(-np.abs(candidate_sdf) / 4.0)
    distance_rows: list[dict[str, Any]] = []
    for group_id, case_id in first_train_case_by_group.items():
        index = case_index[case_id]
        train_sdf = case_data[index, sdf_index]
        train_source = case_data[index, source_index]
        train_boundary = np.exp(-np.abs(train_sdf) / 4.0)
        boundary_rmse = float(np.sqrt(np.mean(np.square(candidate_boundary[roi] - train_boundary[roi]))))
        source_rmse = float(np.sqrt(np.mean(np.square(candidate_source[roi] - train_source[roi]))))
        combined = 0.5 * (boundary_rmse + source_rmse)
        distance_rows.append(
            {
                "base_case_id": group_id,
                "case_id": case_id,
                "coil_count": candidate.count,
                "boundary_proximity_rmse": boundary_rmse,
                "source_mean_rmse": source_rmse,
                "combined_comparison_distance": combined,
            }
        )
    distance_rows.sort(key=lambda row: float(row["combined_comparison_distance"]))
    if not distance_rows:
        raise RuntimeError("no same-count training structure available for SDF nearest-neighbor comparison")
    nearest = distance_rows[0]
    nearest_index = case_index[str(nearest["case_id"])]
    nearest_sdf = case_data[nearest_index, sdf_index]
    nearest_source = case_data[nearest_index, source_index]

    crop = z[:, 0] >= 13.0
    r_crop = r[crop]
    z_crop = z[crop]
    candidate_view = np.tanh(candidate_sdf[crop] / 8.0)
    nearest_view = np.tanh(nearest_sdf[crop] / 8.0)
    difference = candidate_view - nearest_view
    source_difference = candidate_source[crop] - nearest_source[crop]
    extent = [float(r_crop.min()), float(r_crop.max()), float(z_crop.min()), float(z_crop.max())]

    fig = plt.figure(figsize=(13.333, 7.5))
    _figure_header(
        fig,
        "Adopted SDF candidate versus its nearest same-count training structure",
        "Nearest neighbor uses boundary-proximity and source-field RMSE in the coil region; this is a comparison aid, not a calibrated OOD score.",
    )
    gs = fig.add_gridspec(1, 4, left=0.055, right=0.955, top=0.82, bottom=0.17, wspace=0.20)
    axes = [fig.add_subplot(gs[0, index]) for index in range(4)]
    views = [candidate_view, nearest_view, difference, source_difference]
    titles = [
        "A. Candidate\ntanh(SDF / 8)",
        f"B. Nearest train: {nearest['base_case_id']}\ntanh(SDF / 8)",
        "C. Candidate − nearest\ntanh(SDF / 8)",
        "D. Candidate − nearest\nsource mean",
    ]
    cmaps = ["coolwarm", "coolwarm", "PuOr", "PuOr"]
    limits = [(-1, 1), (-1, 1), (-1.0, 1.0), (-0.5, 0.5)]
    for index, (ax, view, title, cmap, (vmin, vmax)) in enumerate(
        zip(axes, views, titles, cmaps, limits, strict=True)
    ):
        if index < 2:
            norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
            image = ax.imshow(view, origin="lower", extent=extent, cmap=cmap, norm=norm, aspect="auto")
            raw_sdf = candidate_sdf[crop] if index == 0 else nearest_sdf[crop]
            ax.contour(r_crop, z_crop, raw_sdf, levels=[0], colors=[INK], linewidths=1.0)
        else:
            image = ax.imshow(view, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.text(
            0.97,
            0.02,
            "r (cm)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9.2,
            color=MID,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.82, "pad": 1.5},
        )
        if index == 0:
            ax.set_ylabel("z (cm)")
        else:
            ax.set_yticklabels([])
        fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.055, pad=0.08)
    fig.text(
        0.5,
        0.135,
        (
            f"nearest comparison distance = {float(nearest['combined_comparison_distance']):.4f}  "
            f"(boundary RMSE {float(nearest['boundary_proximity_rmse']):.4f}, "
            f"source RMSE {float(nearest['source_mean_rmse']):.4f})"
        ),
        ha="center",
        fontsize=10.5,
        color=MID,
    )
    _figure_footer(
        fig,
        "The candidate is built from familiar SDF motifs but differs materially in their global placement.",
        "That the candidate lies inside the learned UNO manifold or has low ICP error.",
    )
    return _save_figure(fig, out_dir, "04_candidate_vs_nearest_training_sdf"), distance_rows


def _uno_rmse_values() -> tuple[float, float]:
    rows = _load_csv(MODEL_RMSE)
    result: dict[str, float] = {}
    fields = [
        "case_macro_relative_rmse_ne_pct",
        "case_macro_relative_rmse_ni_pct",
        "case_macro_relative_rmse_Te_pct",
        "case_macro_relative_rmse_phi_pct",
    ]
    for row in rows:
        if row.get("model_id") != "u_no":
            continue
        result[row["representation"]] = float(np.mean([float(row[field]) for field in fields]))
    return result["dimension"], result["union_sdf"]


def _plot_evidence_boundary(
    out_dir: Path,
    dimension_rmse: float,
    sdf_rmse: float,
    candidate_best: dict[str, Any],
) -> list[str]:
    fig = plt.figure(figsize=(13.333, 7.5))
    _figure_header(
        fig,
        "What the current evidence establishes—and what remains pending",
        "Validated test evidence comes from regular-layout structure holdout; the flexible optimum is currently surrogate-only.",
    )
    ax = fig.add_axes([0.055, 0.18, 0.89, 0.65])
    ax.axis("off")

    stages = [
        {
            "x": 0.01,
            "width": 0.21,
            "title": "1  Input contract",
            "body": "Verified\nSDF receives union geometry\nand source fields",
            "color": ORANGE,
            "status": "ESTABLISHED",
        },
        {
            "x": 0.265,
            "width": 0.21,
            "title": "2  Regular-layout test",
            "body": f"Measured on 36 holdout cases\nDimension UNO  {dimension_rmse:.1f}%\nSDF-UNO  {sdf_rmse:.1f}%",
            "color": BLUE,
            "status": "ESTABLISHED",
        },
        {
            "x": 0.52,
            "width": 0.21,
            "title": "3  Flexible inference",
            "body": f"Executed by SDF-UNO\nBest surrogate Dmax\n{100.0 * float(candidate_best['bohm_max_deviation']):.3f}%",
            "color": ORANGE,
            "status": "SURROGATE RESULT",
        },
        {
            "x": 0.775,
            "width": 0.21,
            "title": "4  Flexible-layout accuracy",
            "body": "High-fidelity ICP\nerror and optimization regret\nnot yet available",
            "color": MID,
            "status": "PENDING",
        },
    ]
    for index, stage in enumerate(stages):
        face = WHITE if index < 3 else XLIGHT
        hatch = None if index < 3 else "///"
        ax.add_patch(
            patches.FancyBboxPatch(
                (stage["x"], 0.25),
                stage["width"],
                0.55,
                boxstyle="round,pad=0.015,rounding_size=0.012",
                transform=ax.transAxes,
                facecolor=face,
                edgecolor=stage["color"],
                linewidth=2.5,
                hatch=hatch,
            )
        )
        ax.text(stage["x"] + 0.02, 0.725, stage["title"], transform=ax.transAxes, fontsize=13, fontweight="bold", color=stage["color"])
        ax.text(stage["x"] + stage["width"] / 2, 0.50, stage["body"], transform=ax.transAxes, ha="center", va="center", fontsize=11.5, linespacing=1.45)
        ax.text(
            stage["x"] + stage["width"] / 2,
            0.30,
            stage["status"],
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color=stage["color"],
        )
        if index < len(stages) - 1:
            ax.annotate(
                "",
                xy=(stages[index + 1]["x"] - 0.012, 0.525),
                xytext=(stage["x"] + stage["width"] + 0.012, 0.525),
                xycoords=ax.transAxes,
                textcoords=ax.transAxes,
                arrowprops={"arrowstyle": "-|>", "color": MID, "lw": 1.8},
            )
    ax.text(
        0.5,
        0.10,
        "Representation capability  →  surrogate evidence  →  physical validation",
        transform=ax.transAxes,
        ha="center",
        fontsize=13,
        color=MID,
    )
    _figure_footer(
        fig,
        "The evidence supports broader representation and completed surrogate inference on flexible layouts.",
        "Physical superiority or flexible-layout prediction accuracy before ICP reanalysis.",
    )
    return _save_figure(fig, out_dir, "05_evidence_boundary_and_validation_status")


def _write_index(out_dir: Path, catalog: list[dict[str, Any]]) -> None:
    lines = [
        "# ICP UNO Dimension / SDF：表現範囲・学習支持範囲の説明図案",
        "",
        "DimensionとSDFの違いを、`記述可能性`、`学習支持範囲`、`予測精度の検証状態`に分けて説明するための比較用図版です。",
        "正式採用前の方向性検討用であり、既存の正式採用図は置き換えていません。",
        "",
        "## 図案一覧",
        "",
        "| ID | 図 | この図で伝えること | この図だけでは言えないこと |",
        "|---|---|---|---|",
    ]
    for row in catalog:
        lines.append(
            f"| {row['id']} | [{row['title']}]({row['png']}) | {row['takeaway']} | {row['limit']} |"
        )
    lines += [
        "",
        "## 推奨する使い分け",
        "",
        "- 最初に直感を伝える：図01",
        "- 現行データに即して内挿／外挿を説明する：図02",
        "- 『局所部品は既知、全体配置は新規』を説明する：図03",
        "- 実際のSDF差を見せる：図04",
        "- 発表上の主張境界を明確にする：図05",
        "",
        "## 根拠データ",
        "",
        "- `input_support_ranges.csv`: 共通入力7変数のtrain範囲と採用候補",
        "- `structural_novelty.csv`: 間隔・高さ・サイズの構造自由度",
        "- `candidate_coil_component_coverage.csv`: 候補コイル単位の周辺範囲判定",
        "- `sdf_nearest_training_structures.csv`: 同一コイル数train構造とのSDF/source比較距離",
        "- `metadata.json`: 入力、式、生成物、解釈境界",
        "",
        "## 解釈上の必須注意",
        "",
        "- SDFが構造を記述できることと、その構造が学習分布内であることは別です。",
        "- `part_sdf_union`はコイル和集合であり、個別コイルIDを保持していません。",
        "- 図04の最近傍距離は比較用であり、校正済みOOD確率ではありません。",
        "- 柔軟配置候補の高忠実度ICP検証は未完了です。",
        "",
        "## 再生成",
        "",
        "```powershell",
        "$env:PYTHONPATH='src'",
        ".\\.venv-torch\\Scripts\\python.exe experiments\\conference\\scripts\\plot_icp_uno_representation_support_options.py",
        "```",
    ]
    (out_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = _args()
    out_dir = args.out_dir.resolve() if args.out_dir.is_absolute() else (ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _style()

    train_rows, train_structures, train_ids = _training_rows_and_structures()
    summary = json.loads(CANDIDATE_SUMMARY.read_text(encoding="utf-8"))
    candidate_best = dict(summary["best"])
    candidate = _candidate_layout(summary)
    regular_reference = _regular_layout(
        min(
            [row for row in train_structures if int(round(float(row["nncoil"]))) == candidate.count],
            key=lambda row: abs(float(row["llcoil"]) - float(candidate_best["llcoil"])),
        )
    )

    catalog: list[dict[str, Any]] = []
    outputs = _plot_input_contract(out_dir, regular_reference, candidate)
    catalog.append(
        {
            "id": "01",
            "title": "入力情報の保持と欠落",
            "png": outputs[0],
            "outputs": outputs,
            "takeaway": "SDFは、寸法変数として未定義の構造差も異なる空間入力として保持する。",
            "limit": "柔軟構造が学習分布内、または高精度であること。",
        }
    )

    outputs, range_rows, structural_rows = _plot_support_audit(
        out_dir, train_rows, train_structures, candidate_best, candidate
    )
    _write_csv(out_dir / "input_support_ranges.csv", range_rows)
    _write_csv(out_dir / "structural_novelty.csv", structural_rows)
    catalog.append(
        {
            "id": "02",
            "title": "周辺入力範囲と構造支持範囲",
            "png": outputs[0],
            "outputs": outputs,
            "takeaway": "共通7変数はtrain周辺範囲内だが、間隔差・高さ差・サイズ差は学習支持外。",
            "limit": "多変量同時分布内、またはSDF全体が内挿であること。",
        }
    )

    outputs, component_rows = _plot_local_vs_global(out_dir, train_structures, candidate)
    _write_csv(out_dir / "candidate_coil_component_coverage.csv", component_rows)
    catalog.append(
        {
            "id": "03",
            "title": "局所部品の既知性と全体配置の新規性",
            "png": outputs[0],
            "outputs": outputs,
            "takeaway": "候補の各コイルはtrainの位置・高さ・サイズ範囲内だが、その組合せは新しい。",
            "limit": "UNOが個別部品を独立学習したこと、または全体構造が分布内であること。",
        }
    )

    outputs, nearest_rows = _plot_nearest_sdf(out_dir, train_structures, train_ids, candidate)
    _write_csv(out_dir / "sdf_nearest_training_structures.csv", nearest_rows)
    catalog.append(
        {
            "id": "04",
            "title": "採用候補と最近傍train SDF",
            "png": outputs[0],
            "outputs": outputs,
            "takeaway": "局所SDFモチーフを再利用しながら、全体配置は最近傍train構造と異なる。",
            "limit": "校正済みOOD判定、UNO内部表現での近さ、またはICP精度。",
        }
    )

    dimension_rmse, sdf_rmse = _uno_rmse_values()
    outputs = _plot_evidence_boundary(out_dir, dimension_rmse, sdf_rmse, candidate_best)
    catalog.append(
        {
            "id": "05",
            "title": "エビデンス境界と検証状態",
            "png": outputs[0],
            "outputs": outputs,
            "takeaway": "表現能力とサロゲート推論は確認済みだが、柔軟構造の物理精度は未検証。",
            "limit": "ICP検証前の物理的優位性。",
        }
    )

    metadata = {
        "purpose": "conference direction options for Dimension-versus-SDF representation and support",
        "status": "exploratory_not_adopted",
        "training_counts": {
            "operations": len(train_rows),
            "unique_structures": len(train_structures),
            "test_operations": 36,
            "test_unique_structures": 6,
        },
        "candidate": {
            "source": str(CANDIDATE_SUMMARY.relative_to(ROOT)).replace("\\", "/"),
            "representation": "union_sdf",
            "nncoil": candidate.count,
            "spacing_std_cm": candidate.spacing_std,
            "height_span_cm": candidate.height_span,
            "size_span_cm": candidate.size_span,
            "validation_status": summary.get("icp_validation_status", "unknown"),
        },
        "nearest_sdf_metric": {
            "comparison_population": "unique training structures with the same coil count",
            "roi": "z >= 13.5 cm",
            "boundary_transform": "exp(-abs(part_sdf_union) / 4)",
            "distance": "0.5 * boundary-proximity RMSE + 0.5 * part_source_mean RMSE",
            "interpretation": "visual comparison aid; not a calibrated OOD probability",
        },
        "uno_regular_holdout_four_field_relative_rmse_percent": {
            "dimension": dimension_rmse,
            "union_sdf": sdf_rmse,
        },
        "figures": catalog,
        "sources": [
            str(DATASET_INDEX.relative_to(ROOT)).replace("\\", "/"),
            str(SPLIT_JSON.relative_to(ROOT)).replace("\\", "/"),
            str(CASE_PACK.relative_to(ROOT)).replace("\\", "/"),
            str(STATIC_PACK.relative_to(ROOT)).replace("\\", "/"),
            str(CANDIDATE_SUMMARY.relative_to(ROOT)).replace("\\", "/"),
            str(MODEL_RMSE.relative_to(ROOT)).replace("\\", "/"),
        ],
        "generator": str(Path(__file__).resolve().relative_to(ROOT)).replace("\\", "/"),
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(
        out_dir / "figure_catalog.csv",
        [
            {
                "figure_id": row["id"],
                "title": row["title"],
                "png": row["png"],
                "takeaway": row["takeaway"],
                "limit": row["limit"],
                "status": "exploratory_not_adopted",
            }
            for row in catalog
        ],
    )
    _write_index(out_dir, catalog)
    print(json.dumps({"out_dir": str(out_dir), "figures": len(catalog)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
