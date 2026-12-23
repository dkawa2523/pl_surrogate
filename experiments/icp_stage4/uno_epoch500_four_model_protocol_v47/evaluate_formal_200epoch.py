#!/usr/bin/env python
"""Evaluate the two isolated 200-epoch formal checkpoints on frozen G4 cases."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "experiments/icp_stage4/conference_continuity_v45/evaluate_unknown_structures.py"


def main() -> int:
    spec = importlib.util.spec_from_file_location("icp_v45_unknown_eval", SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import evaluator: {SOURCE}")
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator.RUN_ROOT = ROOT / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch"
    evaluator.OUT_ROOT = (
        ROOT
        / "reports/icp_conference_materials/icp_uno_epoch500_four_model_v47/formal_200epoch/unknown_structure_eval"
    )
    evaluator.VARIANTS = ("formal_dimension", "formal_sdf")
    return_code = int(evaluator.main())
    contract_path = evaluator.OUT_ROOT / "evaluation_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    contract.update(
        {
            "study": "icp_formal_sdf_dimension_200epoch_v47",
            "model_inputs": {
                "formal_dimension": "seven scalar geometry/operation conditions; fixed spatial geometry channels",
                "formal_sdf": "operation conditions plus case-varying coil union-SDF and count-neutral source map",
            },
            "magnetic_feature": "none_for_evaluated_variants",
        }
    )
    contract_path.write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
