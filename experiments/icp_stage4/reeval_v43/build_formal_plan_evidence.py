#!/usr/bin/env python3
"""Build compact, source-backed evidence tables for the formal v43 plan."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "data/designs/icp_v43_structure_600/design_manifest.csv"
REEVAL = ROOT / "runs/icp_stage4_reeval_v43/legacy_common_height_v1"
OUTPUT = ROOT / "reports/icp_conference_materials/icp_sdf_dimension_training_optimization_plan_v43/evidence"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    layouts = _read_csv(MANIFEST)
    coverage: list[dict[str, Any]] = []
    for stage in ("G1", "G2", "G3", "G4", "all"):
        rows = layouts if stage == "all" else [row for row in layouts if row["stage"] == stage]
        dimension = sum(int(row["legacy_dimension_representable"]) for row in rows)
        coverage.extend(
            [
                {
                    "cohort": stage,
                    "representation": "Current dimension manifold",
                    "representable_layouts": dimension,
                    "total_layouts": len(rows),
                    "coverage_fraction": dimension / len(rows),
                },
                {
                    "cohort": stage,
                    "representation": "Per-coil SDF",
                    "representable_layouts": len(rows),
                    "total_layouts": len(rows),
                    "coverage_fraction": 1.0,
                },
            ]
        )

    coil_coverage: list[dict[str, Any]] = []
    for coil_count in range(2, 7):
        rows = [row for row in layouts if int(row["coil_count"]) == coil_count]
        dimension = sum(int(row["legacy_dimension_representable"]) for row in rows)
        coil_coverage.append(
            {
                "coil_count": coil_count,
                "layouts": len(rows),
                "dimension_exact": dimension,
                "sdf_exact": len(rows),
                "dimension_coverage_fraction": dimension / len(rows),
                "sdf_coverage_fraction": 1.0,
            }
        )

    dataset_rows = [
        {"dataset": "legacy ignited", "train": 287, "validation": 36, "test": 36, "separate_off_state": 1, "total_ignited": 359},
        {"dataset": "v43 ignited", "train": 398, "validation": 100, "test": 100, "separate_off_state": 2, "total_ignited": 598},
        {"dataset": "combined formal", "train": 685, "validation": 136, "test": 136, "separate_off_state": 3, "total_ignited": 957},
    ]

    models = [
        {
            "model": "D0 Dimension-manifold UNO",
            "role": "formal constrained-search baseline",
            "geometry_input": "nncoil,llcoil,rrc,rrce,zzc",
            "training_scope": "exactly representable layouts only",
            "headline_use": "regular/equal-spacing optimization",
        },
        {
            "model": "D1 Explicit-dimension set UNO",
            "role": "scientific control, not headline optimizer",
            "geometry_input": "six masked [r,z,width,height] coil objects",
            "training_scope": "all 957 ignited cases",
            "headline_use": "tests whether gains come from SDF or merely extra variables",
        },
        {
            "model": "SDF-F Per-coil SDF+EM UNO",
            "role": "formal flexible-structure model",
            "geometry_input": "six masked per-coil SDFs + analytic unit Aphi/Br/Bz",
            "training_scope": "all 957 ignited cases",
            "headline_use": "irregular/count-varying structure prediction and optimization",
        },
    ]

    gates = [
        {"level": "primary", "metric": "structural response error", "definition": "relative error of the predicted field change for matched-operation layout pairs", "G4_gate": "SDF-F at least 10% lower than D1 in layout-macro median; paired 95% bootstrap interval reported"},
        {"level": "primary", "metric": "Bohm Dmax absolute error", "definition": "absolute surrogate-COMSOL difference in Dmax, percentage points", "G4_gate": "median <= 1.5 pp and p90 <= 4.0 pp"},
        {"level": "primary", "metric": "offline optimization regret", "definition": "true Dmax of surrogate-selected layout minus best true Dmax in sealed G4 pool", "G4_gate": "<= 1.5 pp at center operation"},
        {"level": "guardrail", "metric": "constraint violations", "definition": "selected candidates failing COMSOL mean-density or geometry constraints", "G4_gate": "0 among selected top 5"},
        {"level": "guardrail", "metric": "seed stability", "definition": "spread across seeds 411/823/1237", "G4_gate": "regret range <= 1.0 pp"},
        {"level": "guardrail", "metric": "coverage/abstention", "definition": "neutral geometry support distance calibrated only on train and G3", "G4_gate": "all low-support selections reported or rejected; never silently scored as in-range"},
    ]

    _write_csv(OUTPUT / "representation_coverage.csv", coverage)
    _write_csv(OUTPUT / "coverage_by_coil_count.csv", coil_coverage)
    _write_csv(OUTPUT / "dataset_split_summary.csv", dataset_rows)
    _write_csv(OUTPUT / "formal_model_suite.csv", models)
    _write_csv(OUTPUT / "formal_evaluation_gates.csv", gates)

    summary = {
        "schema": "icp_v43_formal_plan_evidence_v1",
        "layout_count": len(layouts),
        "dimension_exact_layouts": sum(int(row["legacy_dimension_representable"]) for row in layouts),
        "sdf_exact_layouts": len(layouts),
        "dimension_exact_coverage": sum(int(row["legacy_dimension_representable"]) for row in layouts) / len(layouts),
        "sdf_exact_coverage": 1.0,
        "v43_quality_recheck": "runs/icp_stage4_reeval_v43/v43_compact_quality_recheck.json",
        "legacy_reevaluation": str((REEVAL / "common_summary.json").relative_to(ROOT)).replace("\\", "/"),
    }
    (OUTPUT / "plan_evidence_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
