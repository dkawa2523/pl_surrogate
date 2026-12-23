"""Summarize absolute uniformity quality of optimized ICP conditions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (
    DEFAULT_RUNS,
    RepresentationSurrogate,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import (
    Bounds,
    _decode,
    _encode,
    _write_csv,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/icp_stage4_regular_layout_representation_v1_uniformity_threshold"),
    )
    parser.add_argument("--density-threshold", type=float, default=1.0e17)
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    args = _args()
    run_dir = args.run_dir.resolve()
    representations = ("dimension", "union_sdf")

    by_count: list[dict[str, object]] = []
    all_candidates: dict[str, list[dict[str, str]]] = {}
    for representation in representations:
        all_candidates[representation] = _read_csv(run_dir / representation / "final_candidates.csv")
        for row in _read_csv(run_dir / representation / "best_by_coil_count.csv"):
            by_count.append(
                {
                    "representation": representation,
                    "nncoil": int(float(row["nncoil"])),
                    "mean_density": float(row["mean_density"]),
                    "density_cv": float(row["density_cv"]),
                    "minimum_density": float(row["minimum_density"]),
                    "density_feasible": str(row["density_feasible"]).lower() == "true",
                }
            )
    _write_csv(run_dir / "absolute_uniformity_by_coil_count.csv", by_count)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    for representation in representations:
        rows = sorted(
            (row for row in by_count if row["representation"] == representation),
            key=lambda row: int(row["nncoil"]),
        )
        axes[0].plot(
            [int(row["nncoil"]) for row in rows],
            [float(row["density_cv"]) for row in rows],
            marker="o",
            label=representation,
        )
        feasible = [
            row
            for row in all_candidates[representation]
            if str(row["density_feasible"]).lower() == "true"
        ]
        axes[1].scatter(
            [float(row["mean_density"]) / 1.0e17 for row in feasible],
            [float(row["density_cv"]) for row in feasible],
            s=22,
            alpha=0.65,
            label=representation,
        )
    axes[0].set(
        xlabel="coil count",
        ylabel="best feasible density CV",
        title="Absolute best uniformity by coil count",
        xticks=range(2, 7),
    )
    axes[1].axvline(float(args.density_threshold) / 1.0e17, color="black", linestyle="--", label="threshold")
    axes[1].set(
        xlabel="predicted mean density [1e17 m^-3]",
        ylabel="density CV",
        title="All feasible optimized conditions",
    )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(run_dir / "absolute_uniformity_condition_comparison.png", dpi=180)
    plt.close(fig)

    cfg = yaml.safe_load((DEFAULT_RUNS["dimension"] / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset_root = Path(cfg["dataset"]["root"]).resolve()
    candidates = {
        representation: json.loads((run_dir / representation / "summary.json").read_text(encoding="utf-8"))["best"]
        for representation in representations
    }
    bounds = Bounds()
    cross_rows: list[dict[str, object]] = []
    for evaluator in representations:
        surrogate = RepresentationSurrogate(
            representation=evaluator,
            run_dir=DEFAULT_RUNS[evaluator].resolve(),
            dataset_root=dataset_root,
            protocol="structure_holdout",
            wafer_layers=3,
        )
        for source, row in candidates.items():
            count = int(float(row["nncoil"]))
            logits = torch.from_numpy(_encode(row, count=count, bounds=bounds))[None].to(surrogate.device)
            decoded = _decode(logits, count=count, bounds=bounds)
            with torch.no_grad():
                fields, _, _ = surrogate.predict(decoded, count=count)
                metrics = surrogate.density_metrics(fields)
            mean = float(metrics["mean"][0].cpu())
            cross_rows.append(
                {
                    "candidate_source": source,
                    "evaluator": evaluator,
                    "nncoil": count,
                    "mean_density": mean,
                    "density_cv": float(metrics["cv"][0].cpu()),
                    "minimum_density": float(metrics["minimum"][0].cpu()),
                    "density_feasible": mean >= float(args.density_threshold),
                }
            )
    _write_csv(run_dir / "cross_model_candidate_evaluation.csv", cross_rows)

    lines = [
        "# Absolute uniformity comparison",
        "",
        f"Density feasibility threshold: `{float(args.density_threshold):.4e} m^-3` (area-weighted mean).",
        "Initial-to-final improvement is intentionally excluded from the decision.",
        "",
        "## Best condition found by each representation",
        "",
        "| representation | coils | mean density | CV | minimum density |",
        "|---|---:|---:|---:|---:|",
    ]
    for representation in representations:
        own = next(
            row
            for row in cross_rows
            if row["candidate_source"] == representation and row["evaluator"] == representation
        )
        lines.append(
            f"| {representation} | {own['nncoil']} | {float(own['mean_density']):.4e} | "
            f"{float(own['density_cv']):.6f} | {float(own['minimum_density']):.4e} |"
        )
    lines += [
        "",
        "The dimension model found the global lower predicted absolute CV (six coils). By fixed coil count, union SDF is lower for two to four coils, while dimension is lower for five and six coils.",
        "Cross-model evaluation disagrees on density feasibility, so this is not yet a model-independent physical ranking.",
        "",
        "## Outputs",
        "",
        "- [Absolute CV comparison](absolute_uniformity_condition_comparison.png)",
        "- [Best CV by coil count](absolute_uniformity_by_coil_count.csv)",
        "- [Cross-model candidate evaluation](cross_model_candidate_evaluation.csv)",
    ]
    (run_dir / "uniformity_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
