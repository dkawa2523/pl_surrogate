"""Create simple conference figures from GEC-CCP validation summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("reports/gec_conference_materials/uncertainty_physics_validation")
FIELD_LABELS = {"ne": r"$n_e$", "ni": r"$n_i$", "Te": r"$T_e$", "phi": r"$\phi$"}
BLUE = "#0072B2"
ORANGE = "#D55E00"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(ROOT / f"{stem}.{suffix}", dpi=240)
    plt.close(fig)


def label_bars(ax: plt.Axes, bars, fmt: str, *, dy: float = 0.0) -> None:
    for bar in bars:
        value = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + dy,
            fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=10,
        )


def main() -> None:
    calibration = read_csv(ROOT / "uncertainty_calibration_summary.csv")
    fields = [row["field"] for row in calibration]
    labels = [FIELD_LABELS[key] for key in fields]
    coverage = 100 * np.asarray([float(row["coverage_2sigma"]) for row in calibration])
    multiplier = np.asarray(
        [float(row["multiplier_for_95p45pct_coverage"]) for row in calibration]
    )
    x = np.arange(len(fields))

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), constrained_layout=True)
    bars = axes[0].bar(x, coverage, color=BLUE, width=0.62)
    axes[0].axhline(95.45, color="black", linestyle="--", linewidth=1.5, label="nominal 95.45%")
    axes[0].set(
        xticks=x,
        xticklabels=labels,
        ylim=(0, 105),
        ylabel=r"True values inside mean $\pm2\sigma$ [%]",
        title="Actual coverage of the nominal 95% interval",
    )
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, loc="lower right")
    label_bars(axes[0], bars, "{:.1f}%", dy=1.5)

    bars = axes[1].bar(x, multiplier, color=ORANGE, width=0.62)
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.5, label="no correction")
    axes[1].set(
        xticks=x,
        xticklabels=labels,
        ylim=(0, max(7.5, 1.15 * float(multiplier.max()))),
        ylabel=r"Multiplier on seed standard deviation",
        title="Correction required for 95% coverage",
    )
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].legend(frameon=False, loc="upper left")
    label_bars(axes[1], bars, r"$\times${:.2f}", dy=0.12)
    fig.suptitle(
        "Three-seed spread underestimates FFNO predictive uncertainty",
        fontsize=14.5,
        fontweight="bold",
    )
    save(fig, "ffno_uncertainty_simple_takeaway")

    physics = read_csv(ROOT / "physics_residual_case_metrics.csv")
    quasi = np.asarray(
        [
            100
            * abs(
                float(row["prediction_quasineutrality_rms"])
                - float(row["truth_quasineutrality_rms"])
            )
            for row in physics
        ]
    )
    particle = 100 * np.asarray(
        [float(row["prediction_particle_inventory_rel_error"]) for row in physics]
    )
    charge = 100 * np.asarray(
        [
            float(row["prediction_net_charge_inventory_abs_error_normalized"])
            for row in physics
        ]
    )
    negative = 100 * np.asarray(
        [float(row["prediction_negative_ne_fraction"]) for row in physics]
    )

    def median_max(values: np.ndarray) -> tuple[float, float]:
        return float(np.median(values)), float(np.max(values))

    good = [median_max(quasi), median_max(particle)]
    issues = [median_max(charge), median_max(negative)]
    rows = [
        {
            "metric": "Quasi-neutrality mismatch",
            "group": "well_preserved",
            "median_percent": good[0][0],
            "worst_percent": good[0][1],
        },
        {
            "metric": "Particle inventory error",
            "group": "well_preserved",
            "median_percent": good[1][0],
            "worst_percent": good[1][1],
        },
        {
            "metric": "Net-charge inventory error",
            "group": "remaining_issue",
            "median_percent": issues[0][0],
            "worst_percent": issues[0][1],
        },
        {
            "metric": "Negative electron-density pixels",
            "group": "remaining_issue",
            "median_percent": issues[1][0],
            "worst_percent": issues[1][1],
        },
    ]
    with (ROOT / "simple_physics_takeaway_data.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), constrained_layout=True)
    width = 0.34
    for ax, values, labels_local, title, ylim in (
        (
            axes[0],
            good,
            ["Quasi-neutrality\nmismatch", "Particle inventory\nerror"],
            "Well preserved",
            0.85,
        ),
        (
            axes[1],
            issues,
            ["Net-charge inventory\nerror", "Negative $n_e$\npixels"],
            "Remaining issues",
            10.8,
        ),
    ):
        xx = np.arange(2)
        med = np.asarray([item[0] for item in values])
        worst = np.asarray([item[1] for item in values])
        b1 = ax.bar(xx - width / 2, med, width, color=BLUE, label="median")
        b2 = ax.bar(xx + width / 2, worst, width, color=ORANGE, label="worst case")
        ax.set(
            xticks=xx,
            xticklabels=labels_local,
            ylim=(0, ylim),
            ylabel="Error or violation [%]",
            title=title,
        )
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)
        label_bars(ax, b1, "{:.2f}%", dy=0.02 if ylim < 1 else 0.14)
        label_bars(ax, b2, "{:.2f}%", dy=0.02 if ylim < 1 else 0.14)
    fig.suptitle(
        "FFNO preserves global plasma quantities but violates local positivity",
        fontsize=14.5,
        fontweight="bold",
    )
    save(fig, "ffno_physics_simple_takeaway")

    metadata = {
        "source": "FFNO seeds 411, 412, 413; fixed 13 held-out interpolation test cases",
        "uncertainty_message": "Raw three-seed standard deviation is too small for a nominal 95% interval.",
        "physics_message": "Quasi-neutrality pattern and total particle inventory are preserved; net charge and negative electron-density pixels remain limitations.",
        "uncertainty_fields": fields,
        "physics_summary": rows,
    }
    (ROOT / "simple_takeaway_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
