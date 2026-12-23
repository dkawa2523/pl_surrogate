"""Create slide-ready explanatory figures for the adopted ICP optimization."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = (
    ROOT
    / "runs"
    / "icp_axisymmetric_operator_case_v1"
    / "optimization_size_min1_uno_train1237_optseed8191"
)
OUT = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "adopted_optimization"
    / "problem_explanation"
)
GEOMETRY = (
    ROOT
    / "data"
    / "outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1"
    / "geometry"
)
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
GRAY = "#666666"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            OUT / f"{stem}.{suffix}",
            dpi=240,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _summary(representation: str) -> dict:
    return json.loads(
        (RUN / representation / "summary.json").read_text(encoding="utf-8")
    )


def _profile(representation: str) -> tuple[np.ndarray, np.ndarray]:
    with (RUN / representation / "best_wafer_bohm_profile.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    radius = np.asarray([float(row["radius"]) for row in rows])
    deviation = 100.0 * (
        np.asarray([float(row["normalized_bohm_flux"]) for row in rows]) - 1.0
    )
    return radius, deviation


def _box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    body: str,
    color: str,
) -> None:
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.015,rounding_size=0.025",
            facecolor=color,
            edgecolor="white",
            linewidth=1.5,
            alpha=0.13,
        )
    )
    ax.text(
        x + width / 2,
        y + 0.72 * height,
        title,
        ha="center",
        va="center",
        fontsize=13,
        weight="bold",
        color=color,
    )
    ax.text(
        x + width / 2,
        y + 0.34 * height,
        body,
        ha="center",
        va="center",
        fontsize=10.5,
        linespacing=1.35,
    )


def _flow() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 5.3), constrained_layout=True)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    boxes = [
        ((0.02, 0.27), 0.17, 0.48, "Design variables", "coil count 2–6\npositions, heights, sizes\npp, pp0", BLUE),
        ((0.225, 0.27), 0.17, 0.48, "Geometry encoding", "Dimension: regular layout\nSDF: flexible layout\nside >= 1.0", ORANGE),
        ((0.43, 0.27), 0.17, 0.48, "Frozen UNO", "predict 2D fields\nne, ni, Te, phi\n440 x 600 grid", "#7B3294"),
        ((0.635, 0.27), 0.15, 0.48, "Bohm flux", r"$\Gamma_B=n_i\sqrt{eT_e/m_{Ar^+}}$" "\nwafer-near 10 layers", GREEN),
        ((0.82, 0.27), 0.16, 0.48, "Optimization", "minimize Dmax\nsubject to density\nand geometry constraints", "#C44E52"),
    ]
    for xy, width, height, title, body, color in boxes:
        _box(ax, xy, width, height, title, body, color)
    for index in range(len(boxes) - 1):
        x0 = boxes[index][0][0] + boxes[index][1]
        x1 = boxes[index + 1][0][0]
        ax.add_patch(
            FancyArrowPatch(
                (x0 + 0.005, 0.51),
                (x1 - 0.005, 0.51),
                arrowstyle="-|>",
                mutation_scale=18,
                linewidth=1.7,
                color="#444444",
            )
        )
    ax.text(
        0.5,
        0.93,
        "Adopted ICP surrogate optimization problem",
        ha="center",
        fontsize=18,
        weight="bold",
    )
    ax.text(
        0.5,
        0.10,
        "CMA-ES global search  →  L-BFGS polish  →  best density-feasible design",
        ha="center",
        fontsize=12,
        color="#333333",
    )
    _save(fig, "optimization_problem_flow")


def _design_variables() -> None:
    dim = _summary("dimension")["best"]
    sdf = _summary("union_sdf")["best"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), constrained_layout=True)
    for ax, best, title, color, flexible in (
        (axes[0], dim, "Dimension representation", BLUE, False),
        (axes[1], sdf, "Flexible SDF representation", ORANGE, True),
    ):
        ax.set(xlim=(0, 22), ylim=(13, 21), xlabel="Radial position r", ylabel="Height z")
        ax.axhspan(13.0, 14.0, color="#D9D9D9", label="chamber / wafer side")
        count = int(best["nncoil"])
        centers = []
        for slot in range(1, count + 1):
            r = float(best[f"r_center_{slot:02d}"])
            z = float(best[f"z_center_{slot:02d}"])
            size = float(best[f"coil_size_{slot:02d}"])
            centers.append((r, z))
            ax.add_patch(
                Rectangle(
                    (r - size / 2, z - size / 2),
                    size,
                    size,
                    facecolor=color,
                    edgecolor="black",
                    linewidth=1.1,
                    alpha=0.82,
                )
            )
            ax.text(r, z + 0.85, f"s{slot}={size:.2f}", ha="center", fontsize=9)
        centers_array = np.asarray(centers)
        ax.plot(centers_array[:, 0], centers_array[:, 1], "--", color=color, alpha=0.8)
        body = (
            "equal spacing / equal height / common size"
            if not flexible
            else "unequal spacing / height slope / size slope"
        )
        ax.set_title(f"{title}\n{body}", color=color, weight="bold")
        ax.grid(alpha=0.2)
        ax.text(
            0.03,
            0.05,
            f"N = {count}\npp = {float(best['pp']):.0f}\npp0 = {float(best['pp0']):.4f}",
            transform=ax.transAxes,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor=color),
        )
    fig.suptitle(
        "Optimization targets: process conditions and coil geometry", fontsize=17
    )
    _save(fig, "optimization_design_variables")


def _evaluation_region() -> None:
    r = np.load(GEOMETRY / "r_coords.npy")
    z = np.load(GEOMETRY / "z_coords.npy")
    plasma = np.load(GEOMETRY / "mask_plasma.npy") > 0.5
    r_grid, z_grid = np.meshgrid(r, z)
    first = np.asarray(
        [np.flatnonzero(plasma[:, column])[0] for column in range(plasma.shape[1])]
    )
    surface_row = int(np.max(first))
    wafer_columns = first == surface_row
    radial_mask = wafer_columns & (r >= 0.0) & (r <= 20.0)
    band = np.zeros_like(plasma, dtype=bool)
    band[surface_row : surface_row + 10, radial_mask] = True
    fig, ax = plt.subplots(figsize=(10.5, 6.0), constrained_layout=True)
    ax.contourf(r_grid, z_grid, plasma.astype(float), levels=[-0.5, 0.5, 1.5], colors=["white", "#C6DBEF"])
    ax.contour(r_grid, z_grid, plasma.astype(float), levels=[0.5], colors="#444444", linewidths=1.0)
    ax.contourf(
        r_grid,
        z_grid,
        band.astype(float),
        levels=[0.5, 1.5],
        colors=["#FFB000"],
        alpha=0.9,
    )
    ax.plot([0, 20], [z[surface_row], z[surface_row]], color="black", linewidth=3, label="wafer r=0–20")
    edges = np.linspace(0.0, 20.0, 201)
    for edge in edges[::20]:
        ax.plot([edge, edge], [z[surface_row], z[surface_row + 9]], color="white", linewidth=0.7, alpha=0.8)
    ax.annotate(
        "10 grid layers",
        xy=(18.5, z[surface_row + 9]),
        xytext=(23.0, z[surface_row + 6]),
        arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=1.8),
        color=ORANGE,
        fontsize=12,
        weight="bold",
    )
    ax.annotate(
        "200 uniform-radius bins",
        xy=(10.0, z[surface_row]),
        xytext=(6.0, z[surface_row] - 1.6),
        arrowprops=dict(arrowstyle="->", color=BLUE, linewidth=1.8),
        color=BLUE,
        fontsize=12,
        weight="bold",
    )
    ax.set(
        xlim=(0, 29),
        ylim=(0, 13),
        xlabel="Radial coordinate r",
        ylabel="Axial coordinate z",
        title="Where is the objective evaluated?",
    )
    ax.set_aspect("equal")
    ax.grid(alpha=0.15)
    _save(fig, "objective_evaluation_region")


def _objective_definition() -> None:
    radius_dim, dev_dim = _profile("dimension")
    radius_sdf, dev_sdf = _profile("union_sdf")
    fig, ax = plt.subplots(figsize=(10.5, 6.0), constrained_layout=True)
    ax.plot(radius_dim, dev_dim, color=BLUE, linewidth=2.3, label="Dimension optimum")
    ax.plot(radius_sdf, dev_sdf, color=ORANGE, linewidth=2.7, label="SDF optimum")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="area-weighted mean = 0%")
    for dev, color, label, x_text in (
        (dev_dim, BLUE, "Dmax = 8.28%", 12.8),
        (dev_sdf, ORANGE, "Dmax = 5.12%", 14.8),
    ):
        index = int(np.argmax(np.abs(dev)))
        ax.scatter(radius_sdf[index] if color == ORANGE else radius_dim[index], dev[index], s=70, color=color, zorder=4)
        ax.annotate(
            label,
            xy=(radius_sdf[index] if color == ORANGE else radius_dim[index], dev[index]),
            xytext=(x_text, 13.5 if color == BLUE else 8.5),
            arrowprops=dict(arrowstyle="->", color=color, linewidth=1.5),
            color=color,
            weight="bold",
        )
    ax.fill_between(radius_sdf, -5, 5, color=GREEN, alpha=0.08, label="±5% reference band")
    ax.set(
        xlim=(0, 20),
        ylim=(-15, 15),
        xlabel="Wafer radius r",
        ylabel="Deviation from area-weighted mean [%]",
        title=(
            r"Objective:  $D_{max}[\%]=100\max_r "
            r"|\Gamma_B(r)/\overline{\Gamma}_{B,A}-1|$"
        ),
    )
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=2)
    _save(fig, "bohm_dmax_objective_definition")


def _constraints() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
    ax = axes[0]
    sizes = (1.2, 1.0)
    centers = (2.0, 4.0)
    for center, size, color in zip(centers, sizes, (BLUE, ORANGE), strict=True):
        ax.add_patch(
            Rectangle(
                (center - size / 2, 1.3),
                size,
                size,
                facecolor=color,
                edgecolor="black",
                alpha=0.8,
            )
        )
    edge_left = centers[0] + sizes[0] / 2
    edge_right = centers[1] - sizes[1] / 2
    ax.annotate("", xy=(edge_left, 1.05), xytext=(edge_right, 1.05), arrowprops=dict(arrowstyle="<->", linewidth=2, color=GREEN))
    ax.text((edge_left + edge_right) / 2, 0.82, r"gap $\geq 0.5\max(s_i,s_{i+1})$", ha="center", color=GREEN, weight="bold")
    ax.text(2.0, 2.8, r"$1.0\leq s_i\leq1.44492$", ha="center", color=BLUE, weight="bold")
    ax.set(xlim=(0.5, 5.5), ylim=(0.4, 3.4), title="Hard geometry constraints")
    ax.axis("off")

    ax = axes[1]
    ax.bar(["Density threshold", "SDF optimum"], [1.0, 2.888], color=["#999999", ORANGE], width=0.58)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.3)
    ax.text(0, 1.08, r"$1.0\times10^{17}$", ha="center")
    ax.text(1, 2.95, r"$2.888\times10^{17}$", ha="center", color=ORANGE, weight="bold")
    ax.set(
        ylabel=r"Mean density [$10^{17}$ m$^{-3}$]",
        title="Density feasibility constraint",
        ylim=(0, 3.4),
    )
    ax.grid(axis="y", alpha=0.2)
    fig.suptitle("A candidate is feasible only when all constraints are satisfied", fontsize=16)
    _save(fig, "optimization_constraints")


def _adopted_scorecard() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 6.4), constrained_layout=True)
    ax.axis("off")
    ax.text(0.5, 0.94, "Conference-adopted optimization case", ha="center", fontsize=20, weight="bold")
    cards = [
        (0.04, 0.57, 0.28, 0.25, "Search space", "2–6 coils\nside: 1.0–1.44492\nflexible SDF geometry", BLUE),
        (0.36, 0.57, 0.28, 0.25, "Objective", "minimize Dmax\nr=0–20\n200 bins / 10 layers", GREEN),
        (0.68, 0.57, 0.28, 0.25, "Feasibility", "mean density >= 1e17\ngap constraint\ntraining-support bounds", "#7B3294"),
        (0.20, 0.20, 0.27, 0.23, "Dimension result", "N=2\nDmax=8.282%\n7,040 trials", BLUE),
        (0.53, 0.20, 0.27, 0.23, "SDF result", "N=3\nDmax=5.118%\n56,320 trials", ORANGE),
    ]
    for x, y, w, h, title, body, color in cards:
        _box(ax, (x, y), w, h, title, body, color)
    ax.add_patch(
        FancyArrowPatch(
            (0.47, 0.315),
            (0.53, 0.315),
            arrowstyle="-|>",
            mutation_scale=20,
            linewidth=2,
            color="#444444",
        )
    )
    ax.text(0.5, 0.09, "SDF relative Dmax reduction vs Dimension: 38.2%", ha="center", fontsize=15, color=ORANGE, weight="bold")
    _save(fig, "adopted_case_scorecard")


def main() -> int:
    _style()
    _flow()
    _design_variables()
    _evaluation_region()
    _objective_definition()
    _constraints()
    _adopted_scorecard()
    metadata = {
        "case_id": "ICP-UNO-Bohm-Conference-Adopted-v1",
        "source_run": str(RUN.relative_to(ROOT)).replace("\\", "/"),
        "figures": [
            "optimization_problem_flow",
            "optimization_design_variables",
            "objective_evaluation_region",
            "bohm_dmax_objective_definition",
            "optimization_constraints",
            "adopted_case_scorecard",
        ],
        "formats": ["png", "pdf", "svg"],
        "validation_status": "surrogate_only_pending_high_fidelity_icp",
    }
    (OUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
