"""Build conference diagnostics for one optimizer seed and a coil-count subset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COLORS = {"dimension": "#0072B2", "union_sdf": "#D55E00"}
LABELS = {"dimension": "Dimension UNO", "union_sdf": "SDF-UNO (8x)"}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension-run", type=Path, required=True)
    parser.add_argument("--sdf-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--min-coils", type=int, default=4)
    parser.add_argument("--max-coils", type=int, default=6)
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = _args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem_prefix = (
        f"coil{args.min_coils}"
        if args.min_coils == args.max_coils
        else f"coil{args.min_coils}to{args.max_coils}"
    )
    folders = {
        "dimension": args.dimension_run / "dimension",
        "union_sdf": args.sdf_run / "union_sdf",
    }
    counts = np.arange(args.min_coils, args.max_coils + 1)
    best_by_count: dict[str, dict[int, float]] = {}
    trials: dict[str, list[dict[str, str]]] = {}
    summaries: dict[str, dict] = {}
    for representation, folder in folders.items():
        summaries[representation] = json.loads(
            (folder / "summary.json").read_text(encoding="utf-8")
        )
        best_by_count[representation] = {
            int(row["nncoil"]): 100.0 * float(row["bohm_max_deviation"])
            for row in _read_csv(folder / "best_by_coil_count.csv")
            if args.min_coils <= int(row["nncoil"]) <= args.max_coils
        }
        trials[representation] = [
            row
            for row in _read_csv(folder / "cma_trials.csv")
            if args.min_coils <= int(row["nncoil"]) <= args.max_coils
        ]

    fig, ax = plt.subplots(figsize=(9.2, 5.5), constrained_layout=True)
    width = 0.34
    for offset, representation in ((-0.5, "dimension"), (0.5, "union_sdf")):
        values = [best_by_count[representation][int(count)] for count in counts]
        bars = ax.bar(
            counts + offset * width,
            values,
            width,
            color=COLORS[representation],
            label=LABELS[representation],
        )
        ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=10)
    ax.axhline(5.0, color="#009E73", linestyle="--", label="5% target")
    ax.axhline(10.0, color="#666666", linestyle=":", label="10% target")
    ax.set(
        xlabel="Active coil count",
        ylabel=r"Best maximum deviation $D_{max}$ [%]",
        title=f"Uniformity for {args.min_coils}–{args.max_coils} coils (optimizer seed {args.seed})",
        xticks=counts,
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, ncol=2)
    _save(fig, args.out_dir / f"{stem_prefix}_best_uniformity")

    thresholds = np.linspace(4.5, 12.0, 151)
    fig, ax = plt.subplots(figsize=(9.2, 5.5), constrained_layout=True)
    for representation in ("dimension", "union_sdf"):
        rows = trials[representation]
        deviation = np.asarray(
            [100.0 * float(row["bohm_max_deviation"]) for row in rows]
        )
        feasible = np.asarray(
            [row["density_feasible"].strip().lower() == "true" for row in rows]
        )
        rate = [
            100.0 * np.mean(feasible & (deviation <= threshold))
            for threshold in thresholds
        ]
        ax.plot(
            thresholds,
            rate,
            linewidth=2.6,
            color=COLORS[representation],
            label=LABELS[representation],
        )
    ax.axvline(5.0, color="#009E73", linestyle="--")
    ax.axvline(10.0, color="#666666", linestyle=":")
    ax.set(
        xlabel=r"Accepted uniformity tolerance $D_{max}$ [%]",
        ylabel="Density-feasible trials meeting tolerance [%]",
        title=f"Acceptable-design yield for {args.min_coils}–{args.max_coils} coils",
        xlim=(4.5, 12.0),
    )
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    _save(fig, args.out_dir / f"{stem_prefix}_tolerance_yield")

    thresholds_bar = (5.0, 7.5, 10.0)
    fig, ax = plt.subplots(figsize=(9.2, 5.5), constrained_layout=True)
    x = np.arange(len(thresholds_bar))
    rows_out = []
    for offset, representation in ((-0.5, "dimension"), (0.5, "union_sdf")):
        rows = trials[representation]
        values = []
        for threshold in thresholds_bar:
            success = sum(
                row["density_feasible"].strip().lower() == "true"
                and 100.0 * float(row["bohm_max_deviation"]) <= threshold
                for row in rows
            )
            rate = 100.0 * success / len(rows)
            values.append(rate)
            rows_out.append(
                {
                    "optimizer_seed": args.seed,
                    "representation": representation,
                    "min_coils": args.min_coils,
                    "max_coils": args.max_coils,
                    "tolerance_percent": threshold,
                    "successful_trials": success,
                    "total_trials": len(rows),
                    "success_rate_percent": rate,
                }
            )
        bars = ax.bar(
            x + offset * width,
            values,
            width,
            color=COLORS[representation],
            label=LABELS[representation],
        )
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=10)
    ax.set(
        xlabel=r"Uniformity tolerance $D_{max}$",
        ylabel="Density-feasible successful trials [%]",
        title=f"Good-condition discovery rate for {args.min_coils}–{args.max_coils} coils",
        xticks=x,
        xticklabels=[f"≤ {value:g}%" for value in thresholds_bar],
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    _save(fig, args.out_dir / f"{stem_prefix}_success_rate")

    with (args.out_dir / f"{stem_prefix}_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
