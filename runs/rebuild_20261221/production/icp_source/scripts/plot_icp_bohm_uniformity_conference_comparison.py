"""Build publication-ready Dimension-vs-SDF Bohm-uniformity comparisons."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"dimension": "#0072B2", "sdf": "#D55E00"}
LABELS = {"dimension": "Dimension UNO", "sdf": "SDF-UNO"}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile-csv",
        type=Path,
        default=Path(
            "runs/icp_axisymmetric_operator_case_v1/"
            "optimization_fair_uno_train1237_optseed4099_halfsize_gap/"
            "best_1d_bohm_profile_comparison.csv"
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
        "radius": np.asarray([float(row["radius"]) for row in rows]),
        "dimension": np.asarray(
            [float(row["dimension_deviation_percent"]) for row in rows]
        ),
        "sdf": np.asarray([float(row["sdf_deviation_percent"]) for row in rows]),
    }


def _annular_weights(radius: np.ndarray) -> np.ndarray:
    """Return normalized axisymmetric annular-area weights for radial centers."""

    edges = np.empty(radius.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (radius[:-1] + radius[1:])
    edges[0] = max(0.0, radius[0] - 0.5 * (radius[1] - radius[0]))
    edges[-1] = radius[-1] + 0.5 * (radius[-1] - radius[-2])
    weights = edges[1:] ** 2 - edges[:-1] ** 2
    return weights / weights.sum()


def _weighted_quantile(
    values: np.ndarray, weights: np.ndarray, quantile: float
) -> float:
    order = np.argsort(values)
    ordered = values[order]
    cumulative = np.cumsum(weights[order])
    return float(np.interp(float(quantile), cumulative, ordered))


def _metrics(
    deviation: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    absolute = np.abs(deviation)
    return {
        "Dmax": float(absolute.max()),
        "P95": _weighted_quantile(absolute, weights, 0.95),
        "WRMS": float(np.sqrt(np.sum(weights * deviation**2))),
        "WMAE": float(np.sum(weights * absolute)),
        "coverage_2pct": float(100.0 * np.sum(weights[absolute <= 2.0])),
        "coverage_3pct": float(100.0 * np.sum(weights[absolute <= 3.0])),
        "coverage_5pct": float(100.0 * np.sum(weights[absolute <= 5.0])),
    }


def _coverage(
    deviation: np.ndarray, weights: np.ndarray, thresholds: np.ndarray
) -> np.ndarray:
    absolute = np.abs(deviation)
    return np.asarray(
        [100.0 * np.sum(weights[absolute <= threshold]) for threshold in thresholds]
    )


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            stem.with_suffix(f".{suffix}"),
            dpi=240,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _profile_panel(
    ax: plt.Axes,
    radius: np.ndarray,
    data: dict[str, np.ndarray],
    metrics: dict[str, dict[str, float]],
) -> None:
    ax.axhspan(-5.0, 5.0, color="#009E73", alpha=0.10, label=r"$\pm5\%$ band")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    for key in ("dimension", "sdf"):
        ax.plot(
            radius,
            data[key],
            color=COLORS[key],
            linewidth=2.4,
            label=f"{LABELS[key]} ($D_{{max}}$={metrics[key]['Dmax']:.2f}%)",
        )
    ax.set(
        xlim=(0.0, 20.0),
        ylim=(-30.0, 30.0),
        yticks=np.arange(-30.0, 30.1, 10.0),
        xlabel="Wafer radius r",
        ylabel="Deviation from area-weighted mean [%]",
        title="(a) Radial uniformity profile",
    )
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=8)


def _absolute_panel(
    ax: plt.Axes, radius: np.ndarray, data: dict[str, np.ndarray]
) -> None:
    ax.axhspan(0.0, 5.0, color="#009E73", alpha=0.10)
    ax.axhline(5.0, color="#009E73", linestyle="--", linewidth=1.1, label="5% limit")
    for key in ("dimension", "sdf"):
        ax.plot(
            radius,
            np.abs(data[key]),
            color=COLORS[key],
            linewidth=2.4,
            label=LABELS[key],
        )
    ax.set(
        xlim=(0.0, 20.0),
        ylim=(0.0, 12.0),
        xlabel="Wafer radius r",
        ylabel="Absolute deviation [%]",
        title="(b) Local non-uniformity magnitude",
    )
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=8)


def _coverage_panel(
    ax: plt.Axes,
    data: dict[str, np.ndarray],
    weights: np.ndarray,
    *,
    large_text: bool = False,
) -> None:
    annotation_size = 11 if large_text else 8
    legend_size = 13 if large_text else 8
    thresholds = np.linspace(0.0, 12.0, 481)
    for key in ("dimension", "sdf"):
        coverage = _coverage(data[key], weights, thresholds)
        ax.plot(
            thresholds,
            coverage,
            color=COLORS[key],
            linewidth=2.4,
            label=LABELS[key],
        )
        coverage_at_five = float(
            100.0 * np.sum(weights[np.abs(data[key]) <= 5.0])
        )
        ax.scatter(
            [5.0],
            [coverage_at_five],
            color=COLORS[key],
            edgecolor="white",
            linewidth=0.8,
            s=42,
            zorder=4,
        )
        ax.annotate(
            f"{coverage_at_five:.1f}%",
            (5.0, coverage_at_five),
            xytext=(-48, 16) if key == "sdf" else (18, -28),
            textcoords="offset points",
            color=COLORS[key],
            fontsize=annotation_size,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor=COLORS[key],
                linewidth=0.8,
                alpha=0.94,
            ),
            arrowprops=dict(
                arrowstyle="-",
                color=COLORS[key],
                linewidth=1.0,
            ),
        )
    ax.axvline(5.0, color="#009E73", linestyle="--", linewidth=1.1)
    ax.text(
        5.08,
        4.0,
        r"Example criterion: within $\pm5\%$",
        color="#007A58",
        fontsize=annotation_size,
        rotation=90,
        va="bottom",
    )
    ax.set(
        xlim=(0.0, 12.0),
        ylim=(0.0, 102.0),
        xlabel=r"Allowed deviation from mean Bohm flux, $\pm T$ [%]",
        ylabel=r"Wafer area with Bohm flux within $\pm T$ of mean [%]",
        title="(c) Wafer area meeting each uniformity tolerance",
    )
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, fontsize=legend_size)
    if large_text:
        ax.tick_params(axis="both", labelsize=12)
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)
        ax.title.set_size(17)


def _metric_panel(
    ax: plt.Axes, metrics: dict[str, dict[str, float]]
) -> None:
    names = ("Dmax", "P95", "WRMS", "WMAE")
    labels = (r"$D_{max}$", r"$P_{95}(|D|)$", "weighted RMS", "weighted MAE")
    x = np.arange(len(names))
    width = 0.36
    for offset, key in ((-0.5, "dimension"), (0.5, "sdf")):
        values = [metrics[key][name] for name in names]
        bars = ax.bar(
            x + offset * width,
            values,
            width,
            color=COLORS[key],
            label=LABELS[key],
        )
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7)
    ax.set(
        xticks=x,
        xticklabels=labels,
        ylim=(0.0, 10.0),
        ylabel="Deviation metric [%]",
        title="(d) Area-aware summary metrics",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=8)


def _simple_key_result(
    metrics: dict[str, dict[str, float]], out_dir: Path
) -> None:
    keys = ("dimension", "sdf")
    achieved = np.asarray([metrics[key]["coverage_5pct"] for key in keys])
    outside = 100.0 - achieved
    y = np.arange(2)

    fig, ax = plt.subplots(figsize=(9.2, 4.8), constrained_layout=True)
    ax.barh(
        y,
        achieved,
        color="#009E73",
        height=0.56,
        label=r"Within $\pm5\%$ of mean",
    )
    ax.barh(
        y,
        outside,
        left=achieved,
        color="#D9D9D9",
        edgecolor="#777777",
        linewidth=0.6,
        height=0.56,
        label=r"Outside $\pm5\%$",
    )
    for index, value in enumerate(achieved):
        ax.text(
            0.5 * value,
            index,
            f"{value:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=16,
            fontweight="bold",
        )

    improvement = achieved[1] - achieved[0]
    ax.annotate(
        "",
        xy=(achieved[1], 0.5),
        xytext=(achieved[0], 0.5),
        arrowprops=dict(arrowstyle="<->", color=COLORS["sdf"], linewidth=1.8),
    )
    ax.text(
        0.5 * (achieved[0] + achieved[1]),
        0.43,
        f"SDF: +{improvement:.1f} percentage points",
        ha="center",
        va="bottom",
        color=COLORS["sdf"],
        fontsize=10,
        fontweight="bold",
    )
    ax.set(
        xlim=(0.0, 100.0),
        xlabel=r"Fraction of wafer area [%]",
        yticks=y,
        yticklabels=[
            f"{LABELS[key]}\n$D_{{max}}$={metrics[key]['Dmax']:.2f}%"
            for key in keys
        ],
        title=r"Wafer area meeting the $\pm5\%$ Bohm-flux uniformity criterion",
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.20)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.34),
        ncol=2,
    )
    _save(fig, out_dir / "bohm_uniformity_5pct_area_simple")


def main() -> int:
    args = _args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = _read(args.profile_csv)
    radius = data["radius"]
    weights = _annular_weights(radius)
    metrics = {
        key: _metrics(data[key], weights) for key in ("dimension", "sdf")
    }

    with (args.out_dir / "bohm_uniformity_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["representation", *metrics["dimension"].keys()]
        )
        writer.writeheader()
        for key in ("dimension", "sdf"):
            writer.writerow({"representation": key, **metrics[key]})

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.3), constrained_layout=True)
    _profile_panel(axes[0, 0], radius, data, metrics)
    _absolute_panel(axes[0, 1], radius, data)
    _coverage_panel(axes[1, 0], data, weights)
    _metric_panel(axes[1, 1], metrics)
    fig.suptitle(
        "Predicted wafer-near Bohm-flux uniformity: Dimension UNO vs SDF-UNO",
        fontsize=15,
    )
    _save(fig, args.out_dir / "bohm_uniformity_conference_comparison")

    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    _coverage_panel(ax, data, weights, large_text=True)
    ax.set_title("Wafer area satisfying the selected Bohm-flux uniformity tolerance")
    _save(fig, args.out_dir / "bohm_uniformity_tolerance_coverage")

    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    _metric_panel(ax, metrics)
    ax.set_title("Bohm-flux uniformity metrics")
    _save(fig, args.out_dir / "bohm_uniformity_metric_summary")

    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    _profile_panel(ax, radius, data, metrics)
    ax.set_title("Predicted wafer-near Bohm-flux uniformity")
    _save(fig, args.out_dir / "bohm_uniformity_profile_with_tolerance")
    _simple_key_result(metrics, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
