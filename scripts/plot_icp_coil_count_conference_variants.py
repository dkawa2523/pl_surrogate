"""Build conference-ready alternatives for the coil-count comparison."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"dimension": "#0072B2", "union_sdf": "#D55E00"}
LABELS = {"dimension": "Dimension UNO", "union_sdf": "SDF-UNO"}
REPRESENTATIONS = ("dimension", "union_sdf")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=Path(
            "runs/icp_axisymmetric_operator_case_v1/"
            "optimization_fair_uno_train1237_optseed4099_halfsize_gap"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "reports/icp_conference_materials/"
            "uno_train1237_optseed4099_halfsize_gap"
        ),
    )
    return parser.parse_args()


def _read(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {
        "count": np.asarray([int(row["nncoil"]) for row in rows]),
        "dmax": 100.0
        * np.asarray([float(row["bohm_max_deviation"]) for row in rows]),
        "density": 1.0e-17
        * np.asarray([float(row["mean_density"]) for row in rows]),
        "flux": 1.0e-20
        * np.asarray([float(row["mean_bohm_flux"]) for row in rows]),
    }


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            stem.with_suffix(f".{suffix}"),
            dpi=240,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _grouped_bars(data: dict[str, dict[str, np.ndarray]], out_dir: Path) -> None:
    counts = data["dimension"]["count"]
    x = np.arange(counts.size)
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.4, 5.8), constrained_layout=True)
    for offset, representation in ((-0.5, "dimension"), (0.5, "union_sdf")):
        positions = x + offset * width
        values = data[representation]["dmax"]
        bars = ax.bar(
            positions,
            values,
            width,
            color=COLORS[representation],
            alpha=0.78,
            label=LABELS[representation],
            zorder=2,
        )
        ax.plot(
            positions,
            values,
            color=COLORS[representation],
            linewidth=2.5,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=0.9,
            zorder=4,
        )
        ax.bar_label(bars, fmt="%.2f", padding=6, fontsize=11)

    ax.set(
        xlabel="Active coil count N",
        ylabel=r"Maximum Bohm-flux deviation $D_{max}$ [%]",
        title="Optimized Bohm-flux uniformity by active coil count",
        xticks=x,
        xticklabels=counts,
        ylim=(0.0, 15.0),
    )
    ax.grid(axis="y", alpha=0.22, zorder=0)
    ax.legend(frameon=False, ncol=2, fontsize=12, loc="upper left")
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(17)
    _save(fig, out_dir / "coil_count_grouped_bars_conference")


def _dumbbell(data: dict[str, dict[str, np.ndarray]], out_dir: Path) -> None:
    counts = data["dimension"]["count"]
    dim = data["dimension"]["dmax"]
    sdf = data["union_sdf"]["dmax"]
    y = np.arange(counts.size)
    fig, ax = plt.subplots(figsize=(9.0, 5.8), constrained_layout=True)
    for index in range(counts.size):
        better = "#009E73" if sdf[index] < dim[index] else "#777777"
        ax.plot(
            [dim[index], sdf[index]],
            [y[index], y[index]],
            color=better,
            linewidth=3.0,
            alpha=0.72,
            zorder=1,
        )
    ax.scatter(dim, y, s=95, color=COLORS["dimension"], label=LABELS["dimension"], zorder=3)
    ax.scatter(sdf, y, s=95, color=COLORS["union_sdf"], label=LABELS["union_sdf"], zorder=3)
    for index in range(counts.size):
        ax.text(dim[index] - 0.15, y[index] - 0.18, f"{dim[index]:.2f}", ha="right", fontsize=10)
        ax.text(sdf[index] + 0.15, y[index] - 0.18, f"{sdf[index]:.2f}", ha="left", fontsize=10)
    best_representation, best_index = min(
        (("dimension", int(np.argmin(dim))), ("union_sdf", int(np.argmin(sdf)))),
        key=lambda item: data[item[0]]["dmax"][item[1]],
    )
    best_value = data[best_representation]["dmax"][best_index]
    ax.scatter(
        [best_value],
        [best_index],
        marker="*",
        s=260,
        color="#F0C419",
        edgecolor="black",
        linewidth=0.8,
        zorder=4,
    )
    ax.set(
        xlabel=r"Maximum Bohm-flux deviation $D_{max}$ [%]  (lower is better)",
        ylabel="Active coil count N",
        yticks=y,
        yticklabels=counts,
        xlim=(5.0, 14.0),
        ylim=(counts.size - 0.65, -0.35),
        title="Direct model comparison at the same active coil count",
    )
    ax.grid(axis="x", alpha=0.22)
    ax.legend(
        frameon=False,
        fontsize=12,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
    )
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(16)
    _save(fig, out_dir / "coil_count_dumbbell_uniformity")


def _performance_map(data: dict[str, dict[str, np.ndarray]], out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 6.2), constrained_layout=True)
    ax.axhspan(1.0, 4.4, color="#009E73", alpha=0.055, zorder=0)
    for representation in REPRESENTATIONS:
        values = data[representation]
        ax.scatter(
            values["dmax"],
            values["density"],
            s=130,
            color=COLORS[representation],
            edgecolor="white",
            linewidth=0.9,
            label=LABELS[representation],
            zorder=3,
        )
        for count, dmax, density in zip(
            values["count"], values["dmax"], values["density"], strict=True
        ):
            ax.annotate(
                f"N={count}",
                (dmax, density),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=10,
                color=COLORS[representation],
                fontweight="bold",
            )
    ax.axhline(
        1.0,
        color="#009E73",
        linestyle="--",
        linewidth=1.3,
        label="Density threshold",
    )
    ax.annotate(
        "After satisfying density: lower $D_{max}$ is preferred",
        xy=(6.1, 4.22),
        xytext=(9.3, 4.22),
        arrowprops=dict(arrowstyle="->", linewidth=1.5, color="#333333"),
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.set(
        xlabel=r"Maximum Bohm-flux deviation $D_{max}$ [%]  (lower is better)",
        ylabel=r"Mean density [$10^{17}$ m$^{-3}$]",
        title="Uniformity–density performance map",
        xlim=(5.0, 14.0),
        ylim=(0.7, 4.4),
    )
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=11, loc="lower right")
    ax.tick_params(labelsize=12)
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(16)
    _save(fig, out_dir / "coil_count_uniformity_density_map")


def _heatmap(data: dict[str, dict[str, np.ndarray]], out_dir: Path) -> None:
    matrix = np.stack([data[key]["dmax"] for key in REPRESENTATIONS])
    counts = data["dimension"]["count"]
    fig, ax = plt.subplots(figsize=(8.8, 3.6), constrained_layout=True)
    image = ax.imshow(matrix, cmap="YlOrRd", aspect="auto", vmin=6.0, vmax=13.0)
    best_flat = int(np.argmin(matrix))
    best_row, best_column = np.unravel_index(best_flat, matrix.shape)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            color = "white" if matrix[row, column] >= 10.0 else "black"
            label = f"{matrix[row, column]:.2f}%"
            if (row, column) == (best_row, best_column):
                label += "\n★ best"
            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=11,
                color=color,
                fontweight="bold",
            )
    ax.set(
        xlabel="Active coil count N",
        ylabel="Model",
        xticks=np.arange(counts.size),
        xticklabels=counts,
        yticks=np.arange(2),
        yticklabels=[LABELS[key] for key in REPRESENTATIONS],
        title=r"Maximum Bohm-flux deviation $D_{max}$ [%] — lower is better",
    )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label(r"$D_{max}$ [%]", fontsize=11)
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)
    ax.title.set_size(15)
    _save(fig, out_dir / "coil_count_uniformity_heatmap")


def main() -> int:
    args = _args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = {
        representation: _read(args.run / representation / "best_by_coil_count.csv")
        for representation in REPRESENTATIONS
    }
    _grouped_bars(data, args.out_dir)
    _dumbbell(data, args.out_dir)
    _performance_map(data, args.out_dir)
    _heatmap(data, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
