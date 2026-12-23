"""Evaluate seed-8191 coil-size-min=1 optimization against the prior bounds."""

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
    / "uno_train1237_sdf8x_conference"
    / "seed8191_size_min1"
)
RUNS_BY_CASE = {
    "prior": {
        "dimension": RUNS / "optimization_fair_uno_train1237_optseed8191_halfsize_gap",
        "union_sdf": RUNS / "optimization_sdf8x_uno_train1237_optseed8191_halfsize_gap",
    },
    "size_min1": {
        "dimension": RUNS / "optimization_size_min1_uno_train1237_optseed8191",
        "union_sdf": RUNS / "optimization_size_min1_uno_train1237_optseed8191",
    },
}
COLORS = {"prior": "#999999", "size_min1": "#D55E00"}


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _save(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    by_count: dict[tuple[str, str], dict[int, float]] = {}
    for case, roots in RUNS_BY_CASE.items():
        for representation, root in roots.items():
            folder = root / representation
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            rows = _csv(folder / "cma_trials.csv")
            feasible = np.asarray(
                [row["density_feasible"].strip().lower() == "true" for row in rows]
            )
            deviation = np.asarray(
                [float(row["bohm_max_deviation"]) for row in rows]
            )
            best = summary["best"]
            records.append(
                {
                    "case": case,
                    "representation": representation,
                    "best_coils": int(best["nncoil"]),
                    "best_dmax_percent": 100.0
                    * float(best["bohm_max_deviation"]),
                    "mean_bohm_flux": float(best["mean_bohm_flux"]),
                    "mean_density": float(best["mean_density"]),
                    "rate_le_7p5_percent": 100.0
                    * np.mean(feasible & (deviation <= 0.075)),
                    "rate_le_10_percent": 100.0
                    * np.mean(feasible & (deviation <= 0.10)),
                }
            )
            by_count[(case, representation)] = {
                int(row["nncoil"]): 100.0 * float(row["bohm_max_deviation"])
                for row in _csv(folder / "best_by_coil_count.csv")
            }
    with (OUT / "size_min1_evaluation.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.0), constrained_layout=True)
    counts = np.arange(2, 7)
    width = 0.34
    for ax, representation, title in (
        (axes[0], "dimension", "Dimension UNO"),
        (axes[1], "union_sdf", "SDF-UNO"),
    ):
        for offset, case, label in (
            (-0.5, "prior", "Previous size bound"),
            (0.5, "size_min1", "Minimum side = 1.0"),
        ):
            values = [by_count[(case, representation)][int(n)] for n in counts]
            bars = ax.bar(
                counts + offset * width,
                values,
                width,
                color=COLORS[case],
                label=label,
            )
            ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        ax.axhline(5.0, color="#009E73", linestyle="--", linewidth=1.1)
        ax.axhline(10.0, color="#666666", linestyle=":", linewidth=1.1)
        ax.set(
            title=title,
            xlabel="Active coil count",
            ylabel=r"Best $D_{max}$ [%]",
            xticks=counts,
        )
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Effect of enforcing every coil side length >= 1.0", fontsize=15)
    _save(fig, "size_min1_best_by_coil_count")

    fig, ax = plt.subplots(figsize=(9.2, 5.3), constrained_layout=True)
    x = np.arange(2)
    width = 0.36
    for offset, case, label in (
        (-0.5, "prior", "Previous size bound"),
        (0.5, "size_min1", "Minimum side = 1.0"),
    ):
        values = [
            next(
                row["best_dmax_percent"]
                for row in records
                if row["case"] == case and row["representation"] == representation
            )
            for representation in ("dimension", "union_sdf")
        ]
        bars = ax.bar(x + offset * width, values, width, color=COLORS[case], label=label)
        ax.bar_label(bars, fmt="%.3f%%", padding=3)
    ax.axhline(5.0, color="#009E73", linestyle="--")
    ax.set(
        xticks=x,
        xticklabels=["Dimension UNO", "SDF-UNO"],
        ylabel=r"Overall best $D_{max}$ [%]",
        title="Best result before and after the minimum-size constraint",
    )
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    _save(fig, "size_min1_overall_best")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
