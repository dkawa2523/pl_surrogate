"""Create intuitive Japanese slide diagrams for the adopted ICP problem."""

from __future__ import annotations

from pathlib import Path
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "adopted_optimization"
    / "problem_explanation_intuitive"
)
CASE_ASSETS = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "uno_train1237_sdf8x_conference"
    / "seed8191_size_min1"
)
RUN = (
    ROOT
    / "runs"
    / "icp_axisymmetric_operator_case_v1"
    / "optimization_size_min1_uno_train1237_optseed8191"
)
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
RED = "#CC3311"
GRAY = "#777777"
LIGHT_BLUE = "#DCEFF7"
LIGHT_ORANGE = "#FCE7D7"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "axes.titlesize": 22,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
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


def _rounded(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    color: str,
    alpha: float = 0.12,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.035",
            facecolor=color,
            edgecolor=color,
            linewidth=2,
            alpha=alpha,
        )
    )


def _coil(
    ax: plt.Axes,
    r: float,
    z: float,
    size: float,
    color: str = ORANGE,
) -> None:
    ax.add_patch(
        Rectangle(
            (r - size / 2, z - size / 2),
            size,
            size,
            facecolor=color,
            edgecolor="black",
            linewidth=1.2,
        )
    )


def _one_picture() -> None:
    fig, ax = plt.subplots(figsize=(14, 7), constrained_layout=True)
    ax.set(xlim=(0, 14), ylim=(0, 8))
    ax.axis("off")

    _rounded(ax, (0.25, 1.05), 3.1, 5.6, BLUE, 0.09)
    ax.text(1.8, 6.2, "Design variables", ha="center", fontsize=21, weight="bold", color=BLUE)
    ax.text(
        1.8,
        4.1,
        "Coil count\nposition / height\nside length\n\nProcess conditions\npp / pp0",
        ha="center",
        va="center",
        fontsize=19,
        linespacing=1.35,
    )

    ax.add_patch(FancyArrowPatch((3.45, 3.85), (4.2, 3.85), arrowstyle="-|>", mutation_scale=28, linewidth=3, color=GRAY))

    _rounded(ax, (4.25, 0.55), 5.2, 6.6, "#6A51A3", 0.07)
    ax.text(6.85, 6.65, "ICP device and surrogate", ha="center", fontsize=20, weight="bold")
    ax.add_patch(Rectangle((4.85, 1.25), 4.0, 3.7, facecolor=LIGHT_BLUE, edgecolor="#333333", linewidth=2))
    ax.add_patch(Rectangle((4.85, 1.25), 3.0, 0.30, facecolor="#555555", edgecolor="black"))
    ax.text(6.35, 0.88, "Wafer  r = 0–20", ha="center", fontsize=15, weight="bold")
    ax.add_patch(Rectangle((4.85, 1.55), 3.0, 0.35, facecolor="#FFB000", edgecolor="none", alpha=0.85))
    for r, z, size in ((5.5, 5.55, 0.65), (7.55, 5.72, 0.9), (8.35, 5.62, 0.72)):
        _coil(ax, r, z, size)
    ax.text(8.70, 5.7, "coils", va="center", fontsize=14, color=ORANGE, weight="bold")
    ax.text(6.35, 3.25, "UNO predicts the plasma fields", ha="center", fontsize=17, weight="bold", color="#6A51A3")
    ax.text(6.35, 2.55, r"$n_e,\ n_i,\ T_e,\ \phi$", ha="center", fontsize=19)

    ax.add_patch(FancyArrowPatch((9.55, 3.85), (10.25, 3.85), arrowstyle="-|>", mutation_scale=28, linewidth=3, color=GRAY))
    _rounded(ax, (10.30, 1.05), 3.35, 5.6, GREEN, 0.09)
    ax.text(11.98, 6.2, "Goal", ha="center", fontsize=22, weight="bold", color=GREEN)
    x = np.linspace(10.75, 13.2, 150)
    y = 3.9 + 0.08 * np.sin(5 * x)
    ax.plot(x, y, color=GREEN, linewidth=4)
    ax.axhline(3.9, xmin=0.77, xmax=0.95, color="black", linestyle="--", linewidth=1.5)
    ax.text(11.98, 4.65, "Across the wafer", ha="center", fontsize=17)
    ax.text(11.98, 3.15, "Make the Bohm flux\nas flat as possible", ha="center", fontsize=19, weight="bold", color=GREEN)
    ax.text(11.98, 1.55, "while satisfying all constraints", ha="center", fontsize=14)

    ax.text(7.0, 7.65, "What does this optimization do?", ha="center", fontsize=28, weight="bold")
    _save(fig, "01_problem_in_one_picture")


def _change_and_fixed() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.7), constrained_layout=True)
    sections = [
        (
            axes[0],
            "Optimized",
            BLUE,
            [
                ("Coil count", "2–6 active coils"),
                ("Coil geometry", "radial position, height, side length"),
                ("SDF flexibility", "unequal spacing, height and size trends"),
                ("Process conditions", "pp and pp0"),
            ],
        ),
        (
            axes[1],
            "Held fixed",
            GRAY,
            [
                ("Frozen surrogate", "UNO, training seed 1237"),
                ("Evaluation region", "wafer r=0–20, nearest 10 layers"),
                ("Objective metric", "maximum Bohm-flux deviation Dmax"),
                ("Feasibility rules", "density, side length and coil gap"),
            ],
        ),
    ]
    for ax, title, color, rows in sections:
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        _rounded(ax, (0.03, 0.03), 0.94, 0.92, color, 0.07)
        ax.text(0.5, 0.88, title, ha="center", fontsize=25, weight="bold", color=color)
        y_values = (0.70, 0.52, 0.34, 0.16)
        for (head, body), y in zip(rows, y_values, strict=True):
            ax.add_patch(Circle((0.12, y), 0.035, facecolor=color, edgecolor="none"))
            ax.text(0.19, y + 0.025, head, fontsize=17, weight="bold", va="center")
            ax.text(0.19, y - 0.045, body, fontsize=14, va="center", color="#333333")
    fig.suptitle("What changes, and what stays fixed?", fontsize=27, weight="bold")
    _save(fig, "02_what_changes_and_what_is_fixed")


def _uniformity_goal() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), constrained_layout=True, sharey=True)
    r = np.linspace(0, 20, 300)
    bad = 13 * np.sin(0.52 * r) + 7 * np.sin(1.25 * r + 0.6)
    good = 2.7 * np.sin(0.55 * r) + 1.5 * np.sin(1.3 * r + 0.5)
    for ax, profile, title, color, message in (
        (axes[0], bad, "Poor uniformity", RED, "Large spatial variation"),
        (axes[1], good, "Good uniformity", GREEN, "Close to the mean everywhere"),
    ):
        ax.plot(r, profile, color=color, linewidth=4)
        ax.axhline(0, color="black", linestyle="--", linewidth=1.5)
        maximum = float(np.max(np.abs(profile)))
        index = int(np.argmax(np.abs(profile)))
        ax.annotate(
            "",
            xy=(r[index], profile[index]),
            xytext=(r[index], 0),
            arrowprops=dict(arrowstyle="<->", color=color, linewidth=3),
        )
        ax.text(r[index] + 0.6, 0.5 * profile[index], "Dmax", color=color, fontsize=18, weight="bold")
        ax.set(
            xlim=(0, 20),
            ylim=(-25, 25),
            xlabel="Wafer radius r",
            title=title,
        )
        ax.grid(alpha=0.18)
        ax.text(0.5, 0.08, message, transform=ax.transAxes, ha="center", fontsize=17, weight="bold", color=color)
    axes[0].set_ylabel("Bohm-flux deviation from the wafer mean [%]")
    fig.suptitle("Objective: minimize the worst deviation, Dmax", fontsize=27, weight="bold")
    axes[1].text(
        0.5,
        0.93,
        "0% = area-weighted wafer mean",
        transform=axes[1].transAxes,
        ha="center",
        fontsize=14,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#777777", alpha=0.9),
    )
    _save(fig, "03_uniformity_objective_intuitive")


def _constraint_panel(
    ax: plt.Axes,
    title: str,
    accepted: bool,
    kind: str,
) -> None:
    ax.set(xlim=(0, 6), ylim=(0, 4))
    ax.axis("off")
    color = GREEN if accepted else RED
    _rounded(ax, (0.15, 0.20), 5.7, 3.5, color, 0.06)
    ax.text(3.0, 3.42, title, ha="center", fontsize=17, weight="bold")
    if kind == "small":
        _coil(ax, 2.2, 1.8, 0.65)
        _coil(ax, 4.0, 1.8, 1.15)
        ax.text(2.2, 0.82, "side < 1.0", ha="center", color=RED, weight="bold")
    elif kind == "gap":
        _coil(ax, 2.65, 1.8, 1.2)
        _coil(ax, 3.45, 1.8, 1.2)
        ax.text(3.0, 0.72, "gap too small", ha="center", color=RED, weight="bold")
    elif kind == "density":
        ax.add_patch(Rectangle((1.75, 0.75), 0.9, 0.65, facecolor=RED, edgecolor="none"))
        ax.add_patch(Rectangle((3.55, 0.75), 0.9, 1.65, facecolor="#BBBBBB", edgecolor="none"))
        ax.plot([1.2, 4.9], [1.75, 1.75], color="black", linestyle="--", linewidth=1.5)
        ax.text(3.0, 0.48, "mean density < threshold", ha="center", color=RED, weight="bold")
    else:
        _coil(ax, 2.0, 1.8, 1.1, GREEN)
        _coil(ax, 4.1, 1.8, 1.2, GREEN)
        ax.text(3.0, 0.72, "all constraints satisfied", ha="center", color=GREEN, weight="bold")
    ax.text(
        5.35,
        3.25,
        "✓" if accepted else "×",
        ha="center",
        va="center",
        fontsize=34,
        weight="bold",
        color=color,
    )


def _constraints_intuitive() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), constrained_layout=True)
    _constraint_panel(axes[0, 0], "Coil is too small", False, "small")
    _constraint_panel(axes[0, 1], "Coils are too close", False, "gap")
    _constraint_panel(axes[1, 0], "Plasma density is too low", False, "density")
    _constraint_panel(axes[1, 1], "Feasible candidate", True, "ok")
    fig.suptitle("A uniform but infeasible design is rejected", fontsize=27, weight="bold")
    _save(fig, "04_feasible_and_infeasible_designs")


def _representation_difference() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.5), constrained_layout=True)
    for ax in axes:
        ax.set(xlim=(0, 20), ylim=(13, 21))
        ax.axhspan(13, 14, color="#D9D9D9")
        ax.set_xlabel("Radial position r")
        ax.set_ylabel("Height z")
        ax.grid(alpha=0.15)
    for r in (4.0, 10.0, 16.0):
        _coil(axes[0], r, 18.0, 1.2, BLUE)
    axes[0].plot([4, 16], [18, 18], "--", color=BLUE)
    axes[0].set_title("Dimension\nregular layouts only", color=BLUE, weight="bold")
    axes[0].text(10, 15.1, "equal spacing / height / size", ha="center", fontsize=16)

    flexible = ((3.8, 18.3, 1.35), (12.7, 18.8, 1.15), (15.4, 18.95, 1.0))
    for r, z, size in flexible:
        _coil(axes[1], r, z, size, ORANGE)
    axes[1].plot([x[0] for x in flexible], [x[1] for x in flexible], "--", color=ORANGE)
    axes[1].set_title("SDF\nflexible layouts", color=ORANGE, weight="bold")
    axes[1].text(10, 15.1, "unequal spacing / height / size", ha="center", fontsize=16)
    fig.suptitle("The representations explore different geometry spaces", fontsize=27, weight="bold")
    fig.text(0.5, 0.02, "Held fixed: UNO, evaluation region, objective and feasibility constraints", ha="center", fontsize=15)
    _save(fig, "05_dimension_vs_sdf_search_space")


def _gec_ccp_style_problem_setup() -> None:
    with np.load(CASE_ASSETS / "best_2d_field_data.npz") as stored:
        r_grid = np.asarray(stored["r"], dtype=float)
        z_grid = np.asarray(stored["z"], dtype=float)
        bohm = np.asarray(stored["union_sdf_bohm"], dtype=float) / 1.0e20
        plasma = np.asarray(stored["plasma_mask"], dtype=float) > 0.5
        band = np.asarray(stored["wafer_band"], dtype=float) > 0.5
    with (RUN / "union_sdf" / "best_wafer_bohm_profile.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    radius = np.asarray([float(row["radius"]) for row in rows])
    deviation = 100.0 * (
        np.asarray([float(row["normalized_bohm_flux"]) for row in rows]) - 1.0
    )
    best = json.loads(
        (RUN / "union_sdf" / "summary.json").read_text(encoding="utf-8")
    )["best"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.5, 6.9),
        gridspec_kw={"width_ratios": [1.03, 1.0]},
        constrained_layout=True,
    )
    ax_field, ax_profile = axes
    masked = np.ma.masked_where(~plasma, bohm)
    image = ax_field.pcolormesh(
        r_grid,
        z_grid,
        masked,
        shading="auto",
        cmap="magma",
        rasterized=True,
    )
    ax_field.contour(
        r_grid,
        z_grid,
        band.astype(float),
        levels=[0.5],
        colors="#00E5A8",
        linewidths=2.6,
    )
    for slot in range(1, int(best["nncoil"]) + 1):
        r = float(best[f"r_center_{slot:02d}"])
        z = float(best[f"z_center_{slot:02d}"])
        size = float(best[f"coil_size_{slot:02d}"])
        _coil(ax_field, r, z, size, "#F04A3A")
    ax_field.set(
        xlim=(0, 29),
        ylim=(0, 22),
        xlabel="Radial position r",
        ylabel="Axial position z",
        title="Predicted 2D Bohm flux and evaluation band",
    )
    colorbar = fig.colorbar(image, ax=ax_field, fraction=0.046, pad=0.03)
    colorbar.set_label(r"Bohm flux [$10^{20}$ m$^{-2}$ s$^{-1}$]")
    ax_field.text(
        0.03,
        0.96,
        "red: optimized coils\ngreen: wafer-near 10-layer band",
        transform=ax_field.transAxes,
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="#777777", alpha=0.92),
    )

    ax_profile.plot(radius, deviation, color=ORANGE, linewidth=3.2)
    ax_profile.axhline(0.0, color="black", linestyle="--", linewidth=1.4)
    ax_profile.fill_between(radius, -5.0, 5.0, color=GREEN, alpha=0.10)
    index = int(np.argmax(np.abs(deviation)))
    ax_profile.scatter([radius[index]], [deviation[index]], s=90, color=ORANGE, zorder=5)
    ax_profile.annotate(
        "Dmax = 5.12%",
        xy=(radius[index], deviation[index]),
        xytext=(0.56, 0.88),
        textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color=ORANGE, linewidth=2),
        color=ORANGE,
        fontsize=16,
        weight="bold",
    )
    ax_profile.set(
        xlim=(0, 20),
        ylim=(-10, 10),
        xlabel="Wafer radius r",
        ylabel="Deviation from the area-weighted mean [%]",
        title="Objective evaluated along the wafer",
    )
    ax_profile.grid(alpha=0.22)
    ax_profile.text(
        0.04,
        0.08,
        "Goal: minimize the largest absolute deviation",
        transform=ax_profile.transAxes,
        fontsize=12,
        weight="bold",
        color=GREEN,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor=GREEN, alpha=0.92),
    )
    fig.suptitle(
        "ICP coil-geometry optimization problem",
        fontsize=26,
        weight="bold",
    )
    fig.text(
        0.5,
        -0.01,
        "Find coil count, positions, heights, sizes, pp and pp0 that minimize Dmax, "
        "subject to density, side-length and coil-gap constraints.",
        ha="center",
        fontsize=14,
    )
    _save(fig, "06_gec_ccp_style_problem_setup")


def main() -> int:
    _style()
    _one_picture()
    _change_and_fixed()
    _uniformity_goal()
    _constraints_intuitive()
    _representation_difference()
    _gec_ccp_style_problem_setup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
