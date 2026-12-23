"""Fit old/new SDF prediction mixing weights on the frozen validation split.

No external COMSOL artifact is read.  Each target receives one scalar weight
that minimizes validation plasma-cell squared error between the existing
absolute SDF-UNO and the condition-residual SDF-UNO.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import compare_icp_uno_left_right_spacing_comsol_v2 as compare  # noqa: E402
from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3  # noqa: E402
from plasma_surrogate.preprocessing.spatial_features import part_source_maps_from_stack  # noqa: E402


DATASET = v3.DATASET_ROOT
TARGETS = ("ne", "ni", "Te", "phi")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--old-run",
        type=Path,
        default=ROOT / "runs/icp_sdf_bohm_retraining_v14/full/bohm_s4",
    )
    parser.add_argument(
        "--residual-run",
        type=Path,
        default=ROOT / "runs/icp_sdf_condition_residual_v16/continued/warm_point_2epochs",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "data/derived_icp_sdf_condition_residual_v16/condition_baseline.npz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "runs/icp_sdf_condition_residual_v16/validation_ensemble_weights_v17.json",
    )
    return parser.parse_args()


def _rows() -> dict[str, dict[str, str]]:
    with (DATASET / "index_ignited.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _predict(
    surrogate: Any,
    row: dict[str, str],
    maps: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    count = int(round(float(row["nncoil"])))
    mask = torch.from_numpy(
        (np.asarray(maps["part_sdf_union"]) <= 0.0).astype(np.float32)[None]
    ).to(surrogate.device)
    sdf = torch.from_numpy(
        np.asarray(maps["part_sdf_union"], dtype=np.float32)[None]
    ).to(surrogate.device)
    source = torch.from_numpy(
        np.asarray(maps["part_source_mean"], dtype=np.float32)[None]
    ).to(surrogate.device)
    with torch.no_grad():
        fields, _, _ = surrogate.predict_from_sdf(
            v3._decoded(row, surrogate),
            count=count,
            mask=mask,
            sdf=sdf,
            source=source,
        )
    return {
        name: value.detach().cpu().numpy()[0].astype(np.float64)
        for name, value in fields.items()
    }


def _relative_l2(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(
        100.0
        * np.linalg.norm(np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64))
        / max(float(np.linalg.norm(np.asarray(truth, dtype=np.float64))), 1.0e-300)
    )


def main() -> None:
    args = _args()
    rows = _rows()
    split_path = (
        args.residual_run
        / "preprocessing/split/split_structure_holdout_v1.json"
    )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    validation_ids = [str(value) for value in split["val"]]
    old = v3.RepresentationSurrogate(
        representation="union_sdf",
        run_dir=args.old_run.resolve(),
        dataset_root=DATASET,
        protocol="structure_holdout",
        wafer_layers=10,
        model_id="u_no",
    )
    residual_raw = v3.RepresentationSurrogate(
        representation="union_sdf",
        run_dir=args.residual_run.resolve(),
        dataset_root=DATASET,
        protocol="structure_holdout",
        wafer_layers=10,
        model_id="u_no",
    )
    residual = compare._ConditionResidualSurrogate(residual_raw, args.baseline)
    plasma = np.load(DATASET / "geometry/mask_plasma.npy").astype(bool)

    numerator = {name: 0.0 for name in TARGETS}
    denominator = {name: 0.0 for name in TARGETS}
    cache: list[dict[str, Any]] = []
    for index, case_id in enumerate(validation_ids):
        row = rows[case_id]
        with np.load(DATASET / row["structure_npz"], allow_pickle=False) as pack:
            stack = np.asarray(pack["part_mask_stack"], dtype=np.float32)
        maps = part_source_maps_from_stack(stack)
        old_fields = _predict(old, row, maps)
        residual_fields = _predict(residual, row, maps)
        with np.load(DATASET / row["fields_npz"], allow_pickle=False) as pack:
            truth = {name: np.asarray(pack[name], dtype=np.float64) for name in TARGETS}
        for name in TARGETS:
            direction = residual_fields[name][plasma] - old_fields[name][plasma]
            target_direction = truth[name][plasma] - old_fields[name][plasma]
            numerator[name] += float(np.dot(direction, target_direction))
            denominator[name] += float(np.dot(direction, direction))
        cache.append({"truth": truth, "old": old_fields, "residual": residual_fields})
        print(f"[validation inference] {index + 1}/{len(validation_ids)}", flush=True)

    weights = {
        name: float(np.clip(numerator[name] / max(denominator[name], 1.0e-300), 0.0, 1.0))
        for name in TARGETS
    }
    metrics: dict[str, dict[str, float]] = {}
    for name in TARGETS:
        old_errors: list[float] = []
        residual_errors: list[float] = []
        ensemble_errors: list[float] = []
        alpha = weights[name]
        for item in cache:
            truth = item["truth"][name][plasma]
            old_value = item["old"][name][plasma]
            residual_value = item["residual"][name][plasma]
            blend = (1.0 - alpha) * old_value + alpha * residual_value
            old_errors.append(_relative_l2(old_value, truth))
            residual_errors.append(_relative_l2(residual_value, truth))
            ensemble_errors.append(_relative_l2(blend, truth))
        metrics[name] = {
            "old_macro_relative_l2_pct": float(np.mean(old_errors)),
            "residual_macro_relative_l2_pct": float(np.mean(residual_errors)),
            "ensemble_macro_relative_l2_pct": float(np.mean(ensemble_errors)),
        }

    payload = {
        "schema": "icp_sdf_validation_ensemble_v17",
        "fit_split": "frozen_structure_holdout_validation_only",
        "validation_case_count": len(validation_ids),
        "old_run": args.old_run.resolve().as_posix(),
        "residual_run": args.residual_run.resolve().as_posix(),
        "condition_baseline": args.baseline.resolve().as_posix(),
        "weights_residual_model": weights,
        "weights_old_model": {name: 1.0 - value for name, value in weights.items()},
        "validation_metrics": metrics,
        "external_comsol_used": False,
        "new_comsol_training_cases": 0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
