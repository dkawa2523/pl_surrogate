"""Plot feasible best-so-far convergence for a completed Bohm optimization."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    selected = _rows(args.run_dir / "best_by_coil_count.csv")
    fig, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    for best_row in selected:
        count = int(best_row["nncoil"])
        seed = int(best_row["seed"])
        trials = _rows(args.run_dir / f"coil_{count}/seed_{seed}/stage1_trials.csv")
        x_values: list[int] = []
        y_values: list[float] = []
        incumbent = float("inf")
        for index, row in enumerate(trials, start=1):
            if row["density_feasible"].strip().lower() == "true":
                incumbent = min(incumbent, float(row["bohm_max_deviation"]))
            if incumbent < float("inf"):
                x_values.append(index)
                y_values.append(100.0 * incumbent)
        axis.plot(x_values, y_values, label=f"{count} coils")
        final_value = 100.0 * float(best_row["bohm_max_deviation"])
        axis.scatter([len(trials)], [final_value], s=38, zorder=3)

    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set(
        xlabel="Evaluated CMA-ES candidates (log scale)",
        ylabel="Best feasible maximum deviation [%]",
        title="Bohm-flux optimization convergence",
    )
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    fig.savefig(args.run_dir / "optimization_convergence.png", dpi=200)
    fig.savefig(args.run_dir / "optimization_convergence.svg")


if __name__ == "__main__":
    main()
