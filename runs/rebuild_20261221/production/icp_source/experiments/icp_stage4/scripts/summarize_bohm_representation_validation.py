"""Summarize matched dimension and SDF Bohm-flux optimization results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension-run", type=Path, required=True)
    parser.add_argument("--sdf-run", type=Path, required=True)
    parser.add_argument("--dimension-eval", type=Path, required=True)
    parser.add_argument("--sdf-eval", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _best_sdf_profile(sdf_run: Path, sdf_rows: list[dict[str, str]]) -> Path:
    best = min(sdf_rows, key=lambda row: float(row["bohm_max_deviation"]))
    return sdf_run / f"coil_{int(float(best['nncoil']))}" / f"seed_{int(float(best['seed']))}" / "best_profile.csv"


def main() -> int:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dimension_rows = _read(args.dimension_run / "dimension" / "best_by_coil_count.csv")
    sdf_rows = _read(args.sdf_run / "best_by_coil_count.csv")
    dimension_by_count = {int(float(row["nncoil"])): row for row in dimension_rows}
    sdf_by_count = {int(float(row["nncoil"])): row for row in sdf_rows}
    counts = sorted(set(dimension_by_count) & set(sdf_by_count))

    optimization_rows = []
    for count in counts:
        dimension = float(dimension_by_count[count]["bohm_max_deviation"])
        sdf = float(sdf_by_count[count]["bohm_max_deviation"])
        optimization_rows.append({
            "nncoil": count,
            "dimension_max_deviation": dimension,
            "sdf_max_deviation": sdf,
            "sdf_improvement_percent": 100.0 * (dimension - sdf) / dimension,
            "dimension_mean_density": float(dimension_by_count[count]["mean_density"]),
            "sdf_mean_density": float(sdf_by_count[count]["mean_density"]),
        })
    _write(out_dir / "optimization_comparison.csv", optimization_rows)

    eval_rows: list[dict[str, Any]] = []
    eval_by_representation = {
        "dimension": _read(args.dimension_eval),
        "union_sdf": _read(args.sdf_eval),
    }
    for representation, rows in eval_by_representation.items():
        for row in rows:
            eval_rows.append({
                "representation": representation,
                "var": row["var"],
                "physical_rel_l2_median": float(row["physical_rel_l2_median"]),
                "physical_rel_l2_p90": float(row["physical_rel_l2_p90"]),
                "gradient_rel_l2_median": float(row["gradient_rel_l2_median"]),
            })
    _write(out_dir / "heldout_icp_error_comparison.csv", eval_rows)

    validation_rows = []
    for representation, rows in (("dimension", dimension_rows), ("union_sdf", sdf_rows)):
        source_manifest = (
            args.dimension_run / "dimension" / "icp_validation_manifest.csv"
            if representation == "dimension"
            else args.sdf_run / "icp_validation_candidates.csv"
        )
        for row in rows:
            validation_rows.append({
                "representation": representation,
                "nncoil": int(float(row["nncoil"])),
                "surrogate_max_deviation": float(row["bohm_max_deviation"]),
                "surrogate_mean_density": float(row["mean_density"]),
                "source_candidate_manifest": str(source_manifest.resolve()),
                "optimized_candidate_icp_status": "pending_external_solver",
                "optimized_candidate_icp_max_deviation": "",
                "absolute_validation_error": "",
                "optimization_regret": "",
            })
    _write(out_dir / "optimized_candidate_icp_validation_manifest.csv", validation_rows)

    dimension_profile = _read(args.dimension_run / "dimension" / "best_wafer_bohm_profile.csv")
    sdf_profile = _read(_best_sdf_profile(args.sdf_run, sdf_rows))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), constrained_layout=True)
    axes[0].plot(counts, [row["dimension_max_deviation"] for row in optimization_rows], "o-", label="Dimension")
    axes[0].plot(counts, [row["sdf_max_deviation"] for row in optimization_rows], "o-", label="Union SDF")
    axes[0].set(title="Surrogate optimization", xlabel="coil count", ylabel="maximum local deviation", xticks=counts)

    variables = ["ne", "ni", "Te", "phi"]
    x = np.arange(len(variables))
    width = 0.36
    for offset, representation in ((-0.5, "dimension"), (0.5, "union_sdf")):
        lookup = {row["var"]: row for row in eval_rows if row["representation"] == representation}
        axes[1].bar(
            x + offset * width,
            [lookup[var]["physical_rel_l2_median"] for var in variables],
            width,
            label="Dimension" if representation == "dimension" else "Union SDF",
        )
    axes[1].set(title="Held-out ICP field error", ylabel="median physical relative L2", xticks=x, xticklabels=variables)

    for rows, label in ((dimension_profile, "Dimension best"), (sdf_profile, "Union SDF best")):
        axes[2].plot(
            [float(row["radius"]) for row in rows],
            [float(row["normalized_bohm_flux"]) for row in rows],
            linewidth=2.3,
            label=label,
        )
    axes[2].axhline(1.0, color="black", linestyle="--", label="perfectly uniform")
    axes[2].set(title="Best surrogate profiles", xlabel="radius r", ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(out_dir / "representation_validation_summary.png", dpi=220)
    fig.savefig(out_dir / "representation_validation_summary.svg")
    plt.close(fig)

    macro = {}
    for representation in ("dimension", "union_sdf"):
        subset = [row for row in eval_rows if row["representation"] == representation]
        macro[representation] = {
            "median": float(np.mean([row["physical_rel_l2_median"] for row in subset])),
            "p90": float(np.mean([row["physical_rel_l2_p90"] for row in subset])),
        }
    best_dimension = min(optimization_rows, key=lambda row: row["dimension_max_deviation"])
    best_sdf = min(optimization_rows, key=lambda row: row["sdf_max_deviation"])
    report = [
        "# Dimension vs union-SDF validation", "",
        "Both representations were optimized independently for coil counts 2--6 over r=0--15 with the same density threshold.", "",
        "## Result", "",
        f"- Best dimension surrogate objective: {best_dimension['dimension_max_deviation']:.6f} ({int(best_dimension['nncoil'])} coils).",
        f"- Best union-SDF surrogate objective: {best_sdf['sdf_max_deviation']:.6f} ({int(best_sdf['nncoil'])} coils).",
        f"- Held-out ICP macro median physical relative L2: dimension {macro['dimension']['median']:.6f}, union SDF {macro['union_sdf']['median']:.6f}.",
        f"- Held-out ICP macro p90 physical relative L2: dimension {macro['dimension']['p90']:.6f}, union SDF {macro['union_sdf']['p90']:.6f}.", "",
        "The SDF surrogate finds a lower predicted optimization objective for every coil count, but it has higher held-out ICP field error for every target. Therefore the combined claim that SDF already achieves both lower ICP validation error and better optimization is not supported.", "",
        "Held-out error is measured on existing ICP/COMSOL cases. The new optimized geometries have not been run through a callable high-fidelity solver, so candidate-specific validation error and optimization regret remain pending.", "",
        "- [Summary figure](representation_validation_summary.png)",
        "- [Optimization comparison](optimization_comparison.csv)",
        "- [Held-out ICP error comparison](heldout_icp_error_comparison.csv)",
        "- [Optimized-candidate validation manifest](optimized_candidate_icp_validation_manifest.csv)",
    ]
    (out_dir / "index.md").write_text("\n".join(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
