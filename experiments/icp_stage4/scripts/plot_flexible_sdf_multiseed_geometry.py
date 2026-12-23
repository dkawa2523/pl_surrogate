"""Plot coil-count performance and the selected flexible-SDF geometry."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = _read(args.run_dir / "best_by_coil_count.csv")
    summary = json.loads((args.run_dir / "summary.json").read_text(encoding="utf-8"))
    representation = str(summary["representation"])
    model_label = "Dimension" if representation == "dimension" else "Flexible SDF"
    radial_min, radial_max = (
        float(value) for value in summary["objective_radial_range"]
    )
    radial_suffix = f"r{radial_min:g}_{radial_max:g}".replace(".", "p")
    rows.sort(key=lambda row: int(float(row["nncoil"])))
    best = min(rows, key=lambda row: float(row["bohm_max_deviation"]))
    count = int(float(best["nncoil"]))

    coil_counts = np.asarray([int(float(row["nncoil"])) for row in rows])
    deviations = 100.0 * np.asarray(
        [float(row["bohm_max_deviation"]) for row in rows]
    )

    plt.rcParams.update({"font.size": 10.5, "svg.fonttype": "none"})
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.4, 5.0),
        gridspec_kw={"width_ratios": [0.9, 1.45]},
        constrained_layout=True,
    )

    axes[0].plot(coil_counts, deviations, "o-", color="#155E9B", linewidth=2.2)
    best_index = int(np.argmin(deviations))
    axes[0].scatter(
        coil_counts[best_index],
        deviations[best_index],
        s=105,
        color="#D1495B",
        edgecolor="white",
        linewidth=1.3,
        zorder=4,
        label=f"best: {count} coils, {deviations[best_index]:.2f}%",
    )
    axes[0].set(
        xlabel="Number of coils",
        ylabel="Maximum Bohm-flux deviation [%]",
        title=(
            "Best result by exact coil count\n"
            f"(objective range: r = {radial_min:g}–{radial_max:g})"
        ),
        xticks=coil_counts,
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    ax = axes[1]
    ax.add_patch(
        Rectangle((0, 0), 30, 22, facecolor="#F5F7FA", edgecolor="#2F3B46", linewidth=1.3)
    )
    ax.add_patch(
        Rectangle((0, 2), 30, 10, facecolor="#D9ECF5", edgecolor="#4A90A4", linewidth=1.1)
    )
    ax.add_patch(
        Rectangle((0, 0), 15, 2, facecolor="#B7BCC5", edgecolor="#50545A", linewidth=1.1)
    )
    ax.add_patch(
        Rectangle((15, 0), 5, 2, facecolor="#D6C9A8", edgecolor="#746A50", linewidth=1.1)
    )
    ax.add_patch(
        Rectangle((0, 12), 30, 2, facecolor="#E8DDBD", edgecolor="#877B5A", linewidth=1.1)
    )

    centers: list[float] = []
    heights: list[float] = []
    for index in range(1, count + 1):
        r = float(best[f"r_center_{index:02d}"])
        z = float(best[f"z_center_{index:02d}"])
        size = float(best[f"coil_size_{index:02d}"])
        centers.append(r)
        heights.append(z)
        ax.add_patch(
            Rectangle(
                (r - 0.5 * size, z - 0.5 * size),
                size,
                size,
                facecolor="#E45756",
                edgecolor="#7A1F1F",
                linewidth=1.2,
                zorder=5,
            )
        )
        ax.annotate(
            f"C{index}\n{size:.3f}",
            (r, z),
            xytext=(0, 9 if index % 2 else -24),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.4,
            color="#6A1717",
            zorder=6,
        )
    ax.plot(centers, heights, "--", color="#9E2A2B", linewidth=1.2, zorder=4)
    ax.axvspan(radial_min, radial_max, color="#2A9D8F", alpha=0.06, zorder=1)
    ax.axvline(radial_max, color="#2A9D8F", linestyle=":", linewidth=1.3)
    ax.text(
        0.5 * (radial_min + radial_max),
        0.45,
        f"optimization radius r = {radial_min:g}–{radial_max:g}",
        ha="center",
        color="#176B61",
    )
    ax.set(
        xlim=(-0.5, 30.5),
        ylim=(-0.5, 22.7),
        xlabel="r [cm]",
        ylabel="z [cm]",
        title=f"Selected {model_label} layout ({count} coils)\n"
        f"Dmax={100.0 * float(best['bohm_max_deviation']):.2f}%, "
        f"mean ne={float(best['mean_density']):.3e} m⁻³",
        aspect="equal",
    )
    ax.set_xticks(np.arange(0, 31, 5))
    ax.set_yticks(np.arange(0, 23, 2))
    ax.grid(alpha=0.16)
    ax.legend(
        handles=[
            Patch(facecolor="#E45756", edgecolor="#7A1F1F", label="optimized coil (label: side length)"),
            Patch(facecolor="#D9ECF5", edgecolor="#4A90A4", label="plasma domain"),
            Patch(facecolor="#E8DDBD", edgecolor="#877B5A", label="dielectric window"),
        ],
        loc="lower right",
        fontsize=8.5,
    )

    for suffix in ("png", "svg"):
        fig.savefig(args.run_dir / f"optimized_coil_structure.{suffix}", dpi=220)
    plt.close(fig)

    profile_rows = _read(args.run_dir / "best_wafer_bohm_profile.csv")
    radius = np.asarray([float(row["radius"]) for row in profile_rows])
    normalized_flux = np.asarray(
        [float(row["normalized_bohm_flux"]) for row in profile_rows]
    )
    max_deviation = float(best["bohm_max_deviation"])
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    ax.plot(radius, 100.0 * (normalized_flux - 1.0), color="#155E9B", linewidth=2.2)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.1)
    ax.axhline(100.0 * max_deviation, color="#D1495B", linestyle=":", linewidth=1.1)
    ax.axhline(-100.0 * max_deviation, color="#D1495B", linestyle=":", linewidth=1.1)
    ax.set(
        xlim=(radial_min, radial_max),
        xlabel="r [cm]",
        ylabel="Bohm-flux deviation from radial mean [%]",
        title=f"Best {model_label} Bohm profile ({count} coils, Dmax={100.0 * max_deviation:.2f}%)",
    )
    ax.set_xticks(np.linspace(radial_min, radial_max, 9))
    ax.grid(alpha=0.25)
    for suffix in ("png", "svg"):
        fig.savefig(args.run_dir / f"best_bohm_profile_{radial_suffix}.{suffix}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
