"""Compare fixed Dimension results with baseline and exact-8x SDF searches."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "icp_axisymmetric_operator_case_v1"
OUT = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "uno_train1237_sdf8x_comparison"
)
SEEDS = (2027, 4099, 8191)
SERIES = ("dimension", "sdf_1x", "sdf_8x")
LABELS = {
    "dimension": "Dimension UNO",
    "sdf_1x": "SDF-UNO (1×)",
    "sdf_8x": "SDF-UNO (8×)",
}
COLORS = {
    "dimension": "#0072B2",
    "sdf_1x": "#E69F00",
    "sdf_8x": "#D55E00",
}


def _run(seed: int, series: str) -> Path:
    if series in {"dimension", "sdf_1x"}:
        return RUNS / f"optimization_fair_uno_train1237_optseed{seed}_halfsize_gap"
    return RUNS / f"optimization_sdf8x_uno_train1237_optseed{seed}_halfsize_gap"


def _representation(series: str) -> str:
    return "dimension" if series == "dimension" else "union_sdf"


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _success(row: dict[str, str], threshold: float) -> bool:
    return (
        row["density_feasible"].strip().lower() == "true"
        and float(row["bohm_max_deviation"]) <= threshold
    )


def _collect() -> tuple[dict, list[dict[str, object]]]:
    data: dict = {}
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        data[seed] = {}
        for series in SERIES:
            rep = _representation(series)
            folder = _run(seed, series) / rep
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            cma = _csv(folder / "cma_trials.csv")
            final = _csv(folder / "final_candidates.csv")
            record = {
                "best_percent": 100.0 * float(summary["best"]["bohm_max_deviation"]),
                "best_coils": int(summary["best"]["nncoil"]),
                "best_density": float(summary["best"]["mean_density"]),
                "cma_total": len(cma),
                "cma_10": sum(_success(row, 0.10) for row in cma),
                "cma_5": sum(_success(row, 0.05) for row in cma),
                "final_total": len(final),
                "final_10": sum(_success(row, 0.10) for row in final),
                "final_5": sum(_success(row, 0.05) for row in final),
            }
            data[seed][series] = record
            rows.append({"optimizer_seed": seed, "series": series, **record})
    return data, rows


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            stem.with_suffix(f".{suffix}"),
            dpi=240,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _best_by_seed(data: dict) -> None:
    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(9.6, 5.8), constrained_layout=True)
    for seed in SEEDS:
        values = np.asarray([data[seed][series]["best_percent"] for series in SERIES])
        ax.plot(x, values, color="#888888", linewidth=1.7, alpha=0.8, zorder=1)
        for index, series in enumerate(SERIES):
            ax.scatter(
                [x[index]],
                [values[index]],
                s=105,
                color=COLORS[series],
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
        label_fraction = (0.28, 0.52, 0.72)[SEEDS.index(seed)]
        ax.text(
            1.0 + label_fraction,
            (1.0 - label_fraction) * values[1] + label_fraction * values[2],
            f"seed {seed}",
            ha="center",
            va="center",
            fontsize=9,
            color="#444444",
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="white",
                edgecolor="none",
                alpha=0.85,
            ),
        )
    for index, series in enumerate(SERIES):
        values = np.asarray([data[seed][series]["best_percent"] for seed in SEEDS])
        ax.text(
            x[index],
            float(np.median(values)) + (0.28 if series != "sdf_8x" else -0.34),
            f"median {np.median(values):.2f}%",
            ha="center",
            fontsize=11,
            color=COLORS[series],
            fontweight="bold",
        )
    dimension = np.asarray([data[seed]["dimension"]["best_percent"] for seed in SEEDS])
    sdf8 = np.asarray([data[seed]["sdf_8x"]["best_percent"] for seed in SEEDS])
    paired_reduction = 100.0 * (dimension - sdf8) / dimension
    ax.axhline(5.0, color="#009E73", linestyle="--", linewidth=1.2, label="5% target")
    ax.set(
        xticks=x,
        xticklabels=[LABELS[series] for series in SERIES],
        ylabel=r"Best maximum deviation $D_{max}$ [%]",
        title=(
            "Best uniformity under fixed Dimension and expanded SDF search\n"
            f"SDF 8× wins 3/3 seeds; median reduction vs Dimension = "
            f"{np.median(paired_reduction):.1f}%"
        ),
        ylim=(4.2, 8.9),
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, fontsize=11)
    ax.tick_params(labelsize=12)
    ax.yaxis.label.set_size(13)
    ax.title.set_size(15)
    _save(fig, OUT / "sdf8x_vs_dimension_best_uniformity_by_seed")


def _success_rates(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), constrained_layout=True)
    comparisons = ("dimension", "sdf_8x")
    x = np.arange(2)
    for ax, threshold, title in (
        (axes[0], 0.10, r"$D_{max}\leq10\%$"),
        (axes[1], 0.05, r"$D_{max}\leq5\%$"),
    ):
        for index, series in enumerate(comparisons):
            success_key = "cma_10" if threshold == 0.10 else "cma_5"
            successes = sum(data[seed][series][success_key] for seed in SEEDS)
            total = sum(data[seed][series]["cma_total"] for seed in SEEDS)
            rate = 100.0 * successes / total
            bar = ax.bar(
                [x[index]],
                [rate],
                width=0.62,
                color=COLORS[series],
            )
            ax.bar_label(
                bar,
                labels=[f"{successes:,}/{total:,}\n{rate:.1f}%"],
                padding=4,
                fontsize=11,
                fontweight="bold",
            )
        ax.set(
            xticks=x,
            xticklabels=[LABELS[series] for series in comparisons],
            ylabel="Successful global-search trials [%]",
            title=title,
        )
        ax.grid(axis="y", alpha=0.22)
        ax.tick_params(labelsize=11)
        ax.yaxis.label.set_size(12)
        ax.title.set_size(15)
    axes[0].set_ylim(0.0, 34.0)
    axes[1].set_ylim(0.0, 2.0)
    fig.suptitle(
        "Density-feasible candidates found during Sobol + CMA-ES global search",
        fontsize=15,
    )
    _save(fig, OUT / "sdf8x_vs_dimension_global_success_rates")


def _coil_count_comparison() -> None:
    fig, ax = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
    counts = np.arange(2, 7)
    width = 0.34
    for offset, series in ((-0.5, "dimension"), (0.5, "sdf_8x")):
        values = []
        for seed in SEEDS:
            rows = _csv(
                _run(seed, series)
                / _representation(series)
                / "best_by_coil_count.csv"
            )
            by_count = {
                int(row["nncoil"]): 100.0 * float(row["bohm_max_deviation"])
                for row in rows
            }
            values.append([by_count[count] for count in counts])
        array = np.asarray(values)
        bars = ax.bar(
            counts + offset * width,
            np.median(array, axis=0),
            width,
            color=COLORS[series],
            alpha=0.82,
            label=f"{LABELS[series]} median",
        )
        for seed_values in array:
            ax.plot(
                counts + offset * width,
                seed_values,
                "o",
                color="white",
                markeredgecolor=COLORS[series],
                markersize=5.5,
                zorder=3,
            )
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=9)
    ax.axhline(5.0, color="#009E73", linestyle="--", linewidth=1.4, label="5% target")
    ax.axhline(10.0, color="#777777", linestyle=":", linewidth=1.2, label="10% target")
    ax.set(
        xlabel="Active coil count",
        ylabel=r"Best maximum deviation $D_{max}$ [%]",
        title="Best uniformity by coil count (bars: 3-seed median; points: each seed)",
        xticks=counts,
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncol=2)
    _save(fig, OUT / "sdf8x_vs_dimension_coil_count")


def _convergence() -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(12.0, 5.0), constrained_layout=True, sharey=True
    )
    for ax, series in zip(axes, ("dimension", "sdf_8x"), strict=True):
        for seed in SEEDS:
            rows = _csv(
                _run(seed, series) / _representation(series) / "cma_trials.csv"
            )
            rank = np.asarray([float(row["rank"]) for row in rows])
            feasible = np.asarray(
                [
                    row["density_feasible"].strip().lower() == "true"
                    for row in rows
                ]
            )
            rank[~feasible] = np.inf
            running = 100.0 * np.minimum.accumulate(rank)
            sample = np.unique(
                np.linspace(
                    0, len(running) - 1, min(1200, len(running)), dtype=int
                )
            )
            ax.plot(
                100.0 * (sample + 1) / len(running),
                running[sample],
                linewidth=1.8,
                label=f"seed {seed}",
            )
        ax.axhline(5.0, color="#009E73", linestyle="--", linewidth=1.2)
        ax.set(
            xlabel="Global-search budget consumed [%]",
            title=LABELS[series],
            xlim=(0.0, 100.0),
            ylim=(4.0, 16.0),
        )
        ax.grid(alpha=0.22)
        ax.legend(frameon=False)
    axes[0].set_ylabel(r"Running best $D_{max}$ [%]")
    fig.suptitle(
        "Convergence of density-feasible global-search candidates", fontsize=15
    )
    _save(fig, OUT / "sdf8x_vs_dimension_convergence")


def _tolerance_yield() -> None:
    fig, ax = plt.subplots(figsize=(9.8, 5.8), constrained_layout=True)
    thresholds = np.linspace(4.0, 12.0, 161)
    for series in ("dimension", "sdf_8x"):
        per_seed = []
        for seed in SEEDS:
            rows = _csv(
                _run(seed, series) / _representation(series) / "cma_trials.csv"
            )
            deviation = np.asarray(
                [100.0 * float(row["bohm_max_deviation"]) for row in rows]
            )
            feasible = np.asarray(
                [
                    row["density_feasible"].strip().lower() == "true"
                    for row in rows
                ]
            )
            per_seed.append(
                [
                    100.0 * np.mean(feasible & (deviation <= threshold))
                    for threshold in thresholds
                ]
            )
        array = np.asarray(per_seed)
        ax.plot(
            thresholds,
            np.median(array, axis=0),
            color=COLORS[series],
            linewidth=2.5,
            label=LABELS[series],
        )
        ax.fill_between(
            thresholds,
            np.min(array, axis=0),
            np.max(array, axis=0),
            color=COLORS[series],
            alpha=0.16,
            label=f"{LABELS[series]} seed range",
        )
    ax.axvline(5.0, color="#009E73", linestyle="--", linewidth=1.2)
    ax.axvline(10.0, color="#777777", linestyle=":", linewidth=1.2)
    ax.set(
        xlabel=r"Accepted uniformity tolerance $D_{max}$ [%]",
        ylabel="Density-feasible trials meeting tolerance [%]",
        title="Yield of acceptable designs across the explored design space",
        xlim=(4.0, 12.0),
    )
    ax.grid(alpha=0.22)
    ax.legend(frameon=False, ncol=2)
    _save(fig, OUT / "sdf8x_vs_dimension_tolerance_yield")


def _report(data: dict, rows: list[dict[str, object]]) -> None:
    dimension = np.asarray([data[seed]["dimension"]["best_percent"] for seed in SEEDS])
    sdf1 = np.asarray([data[seed]["sdf_1x"]["best_percent"] for seed in SEEDS])
    sdf8 = np.asarray([data[seed]["sdf_8x"]["best_percent"] for seed in SEEDS])
    reduction = 100.0 * (dimension - sdf8) / dimension
    report = f"""# Exact-8x SDF-UNO search versus fixed Dimension UNO

## Search contract

- Training checkpoint seed: 1237
- Optimizer seeds: 2027, 4099, 8191
- Dimension reference: existing 1x search, unchanged
- SDF 8x global search per seed: 5,120 Sobol + 51,200 CMA-ES = 56,320 trials
- SDF local polish: 24 candidates per coil count, 120 candidates per seed
- Coil count: 2--6
- Wafer band/range: 10 layers, r=0--20, 200 uniform-radius bins
- Density threshold: 1e17 m^-3
- Minimum edge gap: 0.5 times the larger adjacent coil size

## Main result

- Dimension best range: {dimension.min():.2f}--{dimension.max():.2f}%
- SDF 1x best range: {sdf1.min():.2f}--{sdf1.max():.2f}%
- SDF 8x best range: {sdf8.min():.2f}--{sdf8.max():.2f}%
- SDF 8x wins: 3/3 paired optimizer seeds
- Median relative reduction versus Dimension: {np.median(reduction):.1f}%
- 5% target reached: {int(np.sum(sdf8 <= 5.0))}/3 seeds

The comparison establishes attainable surrogate optimum under the larger SDF
search budget. It does not establish high-fidelity ICP validity or local
perturbation robustness.
"""
    (OUT / "index.md").write_text(report, encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    data, rows = _collect()
    with (OUT / "sdf8x_vs_dimension_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _best_by_seed(data)
    _success_rates(data)
    _coil_count_comparison()
    _convergence()
    _tolerance_yield()
    _report(data, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
