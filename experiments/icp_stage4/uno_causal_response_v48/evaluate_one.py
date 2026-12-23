#!/usr/bin/env python
"""Evaluate one completed v48 model/seed on the frozen 75 unknown structures."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _load_reference_module():
    path = ROOT / "experiments/icp_stage4/conference_continuity_v45/evaluate_unknown_structures.py"
    spec = importlib.util.spec_from_file_location("v48_reference_unknown_eval", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    run = args.run if args.run.is_absolute() else ROOT / args.run
    out = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    if not (run / "leaderboard.csv").is_file():
        raise FileNotFoundError(f"training is incomplete: {run}")
    causal = args.variant.startswith(("E1_", "E2_", "E3_"))
    if causal:
        from run_entry import CAUSAL_FEATURES, _install_causal_factory

        _install_causal_factory(tuple(CAUSAL_FEATURES))
    ref = _load_reference_module()
    ref.RUN_ROOT = run.parent.parent
    ref.SEED = int(args.seed)
    metadata_rows = ref._read_csv(ref.DATASET_ROOT / "design_metadata_v43.csv")
    metadata = {row["case_id"]: row for row in metadata_rows}
    membership = ref._read_json(ref.DATASET_ROOT / "split_membership.json")
    test_ids = {str(value) for value in membership["test"]}
    selected_ids = {
        case_id
        for case_id, row in metadata.items()
        if case_id in test_ids
        and row["stage"] == "G4"
        and row["layout_kind"] in (*ref.UNKNOWN_FAMILIES, "regular_anchor")
    }
    unknown_ids = {
        case_id for case_id in selected_ids if metadata[case_id]["layout_kind"] in ref.UNKNOWN_FAMILIES
    }
    if len(selected_ids) != 100 or len(unknown_ids) != 75:
        raise ValueError(f"frozen unknown contract mismatch: selected={len(selected_ids)}, unknown={len(unknown_ids)}")
    checkpoint_variant = run.parent.name
    predictions = ref._predict_variant(
        checkpoint_variant, selected_ids, batch_size=max(1, int(args.batch_size))
    )
    case_rows = []
    response_rows = []
    representatives: dict[str, np.ndarray] = {}
    for case_id in sorted(unknown_ids):
        payload = predictions[case_id]
        row = {
            "model": args.variant,
            "seed": int(args.seed),
            "case_id": case_id,
            "layout_kind": metadata[case_id]["layout_kind"],
            "operation_id": metadata[case_id]["operation_id"],
            "design_family_id": metadata[case_id]["design_family_id"],
        }
        for target in ref.TARGETS:
            row[f"{target}_rel_l2_pct"] = 100.0 * ref._relative_l2(
                payload["truth"][target], payload["prediction"][target], payload["mask"]
            )
        centers, truth_profile, _, truth_uniformity = ref._bohm_profile(
            payload["truth"]["ni"], payload["truth"]["Te"], payload["mask"], payload["r_coords"]
        )
        _, prediction_profile, _, prediction_uniformity = ref._bohm_profile(
            payload["prediction"]["ni"],
            payload["prediction"]["Te"],
            payload["mask"],
            payload["r_coords"],
        )
        row["bohm_profile_rel_l2_pct"] = 100.0 * ref._relative_l2(truth_profile, prediction_profile)
        row["bohm_uniformity_truth_pct"] = truth_uniformity
        row["bohm_uniformity_prediction_pct"] = prediction_uniformity
        row["bohm_uniformity_abs_error_pp"] = abs(prediction_uniformity - truth_uniformity)
        case_rows.append(row)

        coil_count = int(metadata[case_id]["layout_id"].split("_n", 1)[1].split("_", 1)[0])
        anchor_id = f"v43_te_n{coil_count}_anchor__{metadata[case_id]['operation_id']}"
        anchor = predictions[anchor_id]
        _, truth_anchor_profile, _, _ = ref._bohm_profile(
            anchor["truth"]["ni"], anchor["truth"]["Te"], anchor["mask"], anchor["r_coords"]
        )
        _, pred_anchor_profile, _, _ = ref._bohm_profile(
            anchor["prediction"]["ni"],
            anchor["prediction"]["Te"],
            anchor["mask"],
            anchor["r_coords"],
        )
        truth_delta_ni = (payload["truth"]["ni"] - anchor["truth"]["ni"])[payload["mask"]]
        pred_delta_ni = (payload["prediction"]["ni"] - anchor["prediction"]["ni"])[payload["mask"]]
        truth_delta_profile = truth_profile - truth_anchor_profile
        pred_delta_profile = prediction_profile - pred_anchor_profile
        response_rows.append(
            {
                "model": args.variant,
                "seed": int(args.seed),
                "case_id": case_id,
                "anchor_case_id": anchor_id,
                "layout_kind": metadata[case_id]["layout_kind"],
                "operation_id": metadata[case_id]["operation_id"],
                "design_family_id": metadata[case_id]["design_family_id"],
                "ni_truth_delta_over_anchor_pct": 100.0
                * ref._gain(anchor["truth"]["ni"][payload["mask"]], truth_delta_ni),
                "ni_delta_rel_l2_pct": 100.0 * ref._relative_l2(truth_delta_ni, pred_delta_ni),
                "ni_delta_cosine": ref._cosine(truth_delta_ni, pred_delta_ni),
                "ni_delta_gain": ref._gain(truth_delta_ni, pred_delta_ni),
                "bohm_truth_delta_over_anchor_pct": 100.0
                * ref._gain(truth_anchor_profile, truth_delta_profile),
                "bohm_delta_rel_l2_pct": 100.0
                * ref._relative_l2(truth_delta_profile, pred_delta_profile),
                "bohm_delta_cosine": ref._cosine(truth_delta_profile, pred_delta_profile),
                "bohm_delta_gain": ref._gain(truth_delta_profile, pred_delta_profile),
            }
        )
        if case_id in ref.REPRESENTATIVE_CASES:
            prefix = case_id
            representatives[f"{prefix}__ni_prediction"] = np.asarray(
                payload["prediction"]["ni"], dtype=np.float32
            )
            representatives[f"{prefix}__Te_prediction"] = np.asarray(
                payload["prediction"]["Te"], dtype=np.float32
            )
            representatives[f"{prefix}__ni_truth"] = np.asarray(payload["truth"]["ni"], dtype=np.float32)
            representatives[f"{prefix}__bohm_profile_prediction"] = np.asarray(
                prediction_profile, dtype=np.float32
            )
            representatives[f"{prefix}__bohm_profile_truth"] = np.asarray(truth_profile, dtype=np.float32)
            representatives[f"{prefix}__radial_centers"] = np.asarray(centers, dtype=np.float32)
            representatives[f"{prefix}__mask"] = np.asarray(payload["mask"], dtype=np.uint8)
            representatives[f"{prefix}__r_coords"] = np.asarray(payload["r_coords"], dtype=np.float32)
            representatives[f"{prefix}__z_coords"] = np.asarray(payload["z_coords"], dtype=np.float32)
    out.mkdir(parents=True, exist_ok=True)
    ref._write_csv(out / "case_metrics_unknown75.csv", case_rows)
    ref._write_csv(out / "structural_response_metrics_unknown75.csv", response_rows)
    np.savez_compressed(out / "representative_predictions.npz", **representatives)
    audit = {
        "schema": "icp-v48-single-run-unknown-evaluation-v1",
        "variant": args.variant,
        "seed": int(args.seed),
        "run": run.relative_to(ROOT).as_posix(),
        "selected_case_count": 100,
        "unknown_case_count": 75,
        "response_leakage": False,
        "field_metric": "plasma-masked physical relative L2",
        "bohm_metric": "10-layer wafer band, 20 equal-area radial bins",
    }
    (out / "evaluation_contract.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
