"""Compare matched dimension and SDF axisymmetric U-Net evaluations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


VARS = ("ne", "ni", "Te", "phi")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _resolve_model_id(run_dir: Path, model_id: str | None) -> str:
    if model_id:
        return str(model_id).strip().lower()
    found = [
        name for name in ("unet", "unetpp", "unetpp_attn")
        if (run_dir / "models" / name / "eval_protocol" / "structure_holdout").is_dir()
    ]
    if len(found) != 1:
        raise RuntimeError(f"Expected one U-Net-family model in {run_dir}, found {found}")
    return found[0]


def _row_by_var(run_dir: Path, model_id: str | None = None) -> dict[str, dict[str, str]]:
    model_id = _resolve_model_id(run_dir, model_id)
    path = (
        run_dir
        / f"models/{model_id}/eval_protocol/structure_holdout/eval"
        / "spatial_distribution_summary.csv"
    )
    return {row["var"]: row for row in _rows(path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimension-run", type=Path, required=True)
    parser.add_argument("--sdf-run", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-id", choices=("unet", "unetpp", "unetpp_attn"), default=None)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summaries = {
        "Dimension": _row_by_var(args.dimension_run, args.model_id),
        "SDF": _row_by_var(args.sdf_run, args.model_id),
    }
    leaderboards = {
        "Dimension": _rows(args.dimension_run / "leaderboard.csv")[0],
        "SDF": _rows(args.sdf_run / "leaderboard.csv")[0],
    }
    output_rows: list[dict[str, object]] = []
    for name in summaries:
        for var in VARS:
            row = summaries[name][var]
            output_rows.append(
                {
                    "representation": name.lower(),
                    "var": var,
                    "plasma_r2": float(leaderboards[name][f"test_r2_{var}_plasma"]),
                    "physical_rel_l2_median": float(row["physical_rel_l2_median"]),
                    "physical_rel_l2_p90": float(row["physical_rel_l2_p90"]),
                    "physical_rel_l2_worst": float(row["physical_rel_l2_max"]),
                    "gradient_rel_l2_median": float(row["gradient_rel_l2_median"]),
                }
            )
    with (args.out_dir / "fieldwise_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    x = np.arange(len(VARS), dtype=float)
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for offset, name in ((-0.5, "Dimension"), (0.5, "SDF")):
        lookup = {row["var"]: row for row in output_rows if row["representation"] == name.lower()}
        axes[0].bar(
            x + offset * width,
            [float(lookup[var]["plasma_r2"]) for var in VARS],
            width,
            label=name,
        )
        axes[1].bar(
            x + offset * width,
            [100.0 * float(lookup[var]["physical_rel_l2_median"]) for var in VARS],
            width,
            label=name,
        )
    axes[0].set(title="Structure-holdout plasma R2", ylabel="R2", xticks=x, xticklabels=VARS)
    axes[0].set_ylim(0.88, 1.0)
    axes[1].set(
        title="Case-median physical relative L2",
        ylabel="Relative L2 [%]",
        xticks=x,
        xticklabels=VARS,
    )
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    fig.savefig(args.out_dir / "representation_accuracy_comparison.png", dpi=200)
    fig.savefig(args.out_dir / "representation_accuracy_comparison.svg")


if __name__ == "__main__":
    main()
