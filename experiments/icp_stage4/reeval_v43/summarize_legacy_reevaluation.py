#!/usr/bin/env python3
"""Independently recompute common v29--v41 ICP height-stress metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "runs/icp_stage4_reeval_v43/legacy_common_height_v1"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    return parser.parse_args()


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    return 100.0 * float(np.linalg.norm(prediction - truth) / max(np.linalg.norm(truth), 1.0e-30))


def _response(prediction: np.ndarray, truth: np.ndarray, index: int) -> tuple[float, float]:
    truth_delta = truth[index] - truth[0]
    pred_delta = prediction[index] - prediction[0]
    truth_norm = max(float(np.linalg.norm(truth_delta)), 1.0e-30)
    pred_norm = float(np.linalg.norm(pred_delta))
    cosine = float(np.dot(pred_delta, truth_delta) / max(pred_norm * truth_norm, 1.0e-30))
    return pred_norm / truth_norm, cosine


def _broadcast(array: np.ndarray, cases: int) -> np.ndarray:
    values = np.asarray(array, dtype=np.float64)
    if values.ndim == 1:
        return np.repeat(values[None, :], cases, axis=0)
    return values


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_models(root: Path) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    models: dict[str, np.ndarray] = {}
    per_seed: dict[str, np.ndarray] = {}
    with np.load(root / "v38/comparison_arrays.npz", allow_pickle=False) as stored:
        truth = np.asarray(stored["comsol"], dtype=np.float64)
        models["Dimension-UNO (historical fixed manifold)"] = _broadcast(stored["dimension"], len(truth))
        models["SDF v37 interaction"] = np.asarray(stored["interaction_v37"], dtype=np.float64)
        models["SDF v38 shared-coil low-rank"] = np.asarray(stored["shared_coil_v38"], dtype=np.float64)
        per_seed["SDF v38 shared-coil low-rank"] = np.asarray(stored["shared_coil_v38_per_seed"], dtype=np.float64)
    with np.load(root / "v39/comparison_arrays.npz", allow_pickle=False) as stored:
        models["SDF v29 local-field"] = np.asarray(stored["local_field_v29"], dtype=np.float64)
        models["SDF v39A exact-source"] = np.asarray(stored["v39a"], dtype=np.float64)
        models["SDF v39B strict bottleneck"] = np.asarray(stored["v39b"], dtype=np.float64)
        per_seed["SDF v39A exact-source"] = np.asarray(stored["v39a_per_seed"], dtype=np.float64)
        per_seed["SDF v39B strict bottleneck"] = np.asarray(stored["v39b_per_seed"], dtype=np.float64)
    with np.load(root / "v40p/comparison_arrays.npz", allow_pickle=False) as stored:
        models["SDF v40-P geometry-path"] = np.asarray(stored["geometry_path_v40"], dtype=np.float64)
        per_seed["SDF v40-P geometry-path"] = np.asarray(stored["geometry_path_v40_per_seed"], dtype=np.float64)
    with np.load(root / "v40g/comparison_arrays.npz", allow_pickle=False) as stored:
        models["SDF v40-G local-frame"] = np.asarray(stored["local_frame_v40"], dtype=np.float64)
        per_seed["SDF v40-G local-frame"] = np.asarray(stored["local_frame_v40_per_seed"], dtype=np.float64)
    for folder, label in (("v41k1", "SDF v41-K1"), ("v41cvj", "SDF v41-CVJ")):
        with np.load(root / folder / "comparison_arrays.npz", allow_pickle=False) as stored:
            models[label] = np.asarray(stored["cvj_v41"], dtype=np.float64)
            per_seed[label] = np.asarray(stored["cvj_v41_per_seed"], dtype=np.float64)
    return truth, models, per_seed


def _common_metrics(truth: np.ndarray, models: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for model, prediction in models.items():
        mild_gain, mild_cosine = _response(prediction, truth, 1)
        strong_gain, strong_cosine = _response(prediction, truth, 2)
        anchor_l2 = _relative_l2(prediction[0], truth[0])
        mild_l2 = _relative_l2(prediction[1], truth[1])
        strong_l2 = _relative_l2(prediction[2], truth[2])
        metrics.append(
            {
                "model": model,
                "anchor_l2_pct": anchor_l2,
                "mild_l2_pct": mild_l2,
                "strong_l2_pct": strong_l2,
                "mean_stress_l2_pct": 0.5 * (mild_l2 + strong_l2),
                "mild_response_gain": mild_gain,
                "strong_response_gain": strong_gain,
                "mean_response_gain": 0.5 * (mild_gain + strong_gain),
                "mild_direction_cosine": mild_cosine,
                "strong_direction_cosine": strong_cosine,
                "mean_direction_cosine": 0.5 * (mild_cosine + strong_cosine),
            }
        )
    baseline = next(row for row in metrics if row["model"] == "SDF v38 shared-coil low-rank")
    for row in metrics:
        row["delta_mean_gain_vs_v38"] = row["mean_response_gain"] - baseline["mean_response_gain"]
        row["delta_mean_stress_l2_pp_vs_v38"] = row["mean_stress_l2_pct"] - baseline["mean_stress_l2_pct"]
    return metrics


def _seed_metrics(truth: np.ndarray, per_seed: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seeds = (411, 823, 1237)
    for model, predictions in per_seed.items():
        for seed, prediction in zip(seeds, predictions, strict=True):
            for index, case in ((1, "mild"), (2, "strong")):
                gain, cosine = _response(prediction, truth, index)
                rows.append(
                    {
                        "model": model,
                        "seed": seed,
                        "case": case,
                        "response_gain": gain,
                        "direction_cosine": cosine,
                        "profile_l2_pct": _relative_l2(prediction[index], truth[index]),
                    }
                )
    return rows


def _reproducibility(root: Path) -> list[dict[str, Any]]:
    pairs = [
        ("v38", ROOT / "reports/icp_conference_materials/uno_shared_coil_lowrank_v38/comparison_arrays.npz", root / "v38/comparison_arrays.npz"),
        ("v39", ROOT / "reports/icp_conference_materials/uno_exact_source_em_bottleneck_v39/comparison_arrays.npz", root / "v39/comparison_arrays.npz"),
        ("v40-P", ROOT / "reports/icp_conference_materials/uno_geometry_path_response_v40/comparison_arrays.npz", root / "v40p/comparison_arrays.npz"),
        ("v40-G", ROOT / "reports/icp_conference_materials/uno_local_frame_green_v40/comparison_arrays.npz", root / "v40g/comparison_arrays.npz"),
        ("v41-K1", ROOT / "reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41/k1_ablation/comparison_arrays.npz", root / "v41k1/comparison_arrays.npz"),
        ("v41-CVJ", ROOT / "reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41/comparison_arrays.npz", root / "v41cvj/comparison_arrays.npz"),
    ]
    rows: list[dict[str, Any]] = []
    for version, legacy, isolated in pairs:
        with np.load(legacy, allow_pickle=False) as left, np.load(isolated, allow_pickle=False) as right:
            common = sorted(set(left.files) & set(right.files))
            numeric = [key for key in common if np.issubdtype(left[key].dtype, np.number)]
            maximum = max((float(np.max(np.abs(left[key] - right[key]))) for key in numeric), default=0.0)
            same_strings = all(np.array_equal(left[key], right[key]) for key in common if key not in numeric)
        rows.append(
            {
                "version": version,
                "shared_array_keys": len(common),
                "max_abs_numeric_difference": maximum,
                "non_numeric_arrays_exact": same_strings,
                "reproduced_exactly": maximum == 0.0 and same_strings,
            }
        )
    return rows


def _effect_registry(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model = {row["model"]: row for row in metrics}
    definitions = [
        ("v38", "SDF v38 shared-coil low-rank", "shared single-coil encoder + five train-only POD correction modes", "adopt baseline"),
        ("v39A", "SDF v39A exact-source", "analytic complex-Aphi source + source-orthogonal residual", "diagnostic; do not adopt predictor"),
        ("v39B", "SDF v39B strict bottleneck", "v39A plus removal of raw-SDF/vacuum downstream bypass", "diagnostic; do not adopt predictor"),
        ("v40-P", "SDF v40-P geometry-path", "integrated feature-space geometry path on frozen v38", "stop"),
        ("v40-G", "SDF v40-G local-frame", "coil-local coordinates and analytic local field kernel", "adopt representation insight only"),
        ("v41-K1", "SDF v41-K1", "shared first-order single-coil kernel", "diagnostic; stop predictor"),
        ("v41-CVJ", "SDF v41-CVJ", "conditional first/second-order Volterra-Jacobian", "diagnostic; stop predictor"),
    ]
    baseline = by_model["SDF v38 shared-coil low-rank"]
    rows: list[dict[str, Any]] = []
    for version, model, change, decision in definitions:
        row = by_model[model]
        rows.append(
            {
                "version": version,
                "processing_change": change,
                "mean_response_gain": row["mean_response_gain"],
                "gain_change_vs_v38": row["mean_response_gain"] - baseline["mean_response_gain"],
                "mean_stress_l2_pct": row["mean_stress_l2_pct"],
                "stress_l2_change_pp_vs_v38": row["mean_stress_l2_pct"] - baseline["mean_stress_l2_pct"],
                "anchor_l2_pct": row["anchor_l2_pct"],
                "decision": decision,
            }
        )
    return rows


def main() -> None:
    args = _args()
    root = args.input.resolve()
    truth, models, per_seed = _load_models(root)
    metrics = _common_metrics(truth, models)
    seed_rows = _seed_metrics(truth, per_seed)
    reproducibility = _reproducibility(root)
    effects = _effect_registry(metrics)
    _write_csv(root / "common_external_metrics.csv", metrics)
    _write_csv(root / "common_seed_metrics.csv", seed_rows)
    _write_csv(root / "reproducibility_checks.csv", reproducibility)
    _write_csv(root / "processing_effect_registry.csv", effects)
    summary = {
        "schema": "icp_legacy_common_height_summary_v1",
        "independent_metric_recomputation": True,
        "models": len(models),
        "external_cases": 3,
        "pristine_final_test": False,
        "metrics": metrics,
        "reproducibility": reproducibility,
        "effects": effects,
    }
    (root / "common_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"models": len(models), "all_exact": all(row["reproduced_exactly"] for row in reproducibility)}, indent=2))


if __name__ == "__main__":
    main()
