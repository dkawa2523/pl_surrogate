#!/usr/bin/env python3
"""Diagnose why the unseen left-shift ICP geometry remains inaccurate.

This is a read-only analysis of existing teacher data and already locked
left/equal/right COMSOL outputs.  It does not train or tune a model and does
not create additional COMSOL labels.
"""

from __future__ import annotations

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

from experiments.conference.scripts import run_icp_strict_causal_oof_v27 as v27  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


DATASET = v25.DATASET
FULL_FIELD_ROOT = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_multifield_structure_v1"
LAYOUT_ROOT = ROOT / "data/outputs_icp_stage4_enriched_360/structure/coil_layout"
MAGNETIC_EXTERNAL = ROOT / "reports/icp_conference_materials/uno_sdf_magnetic_field_v21/magnetic_comparison_arrays.npz"
MAGNETIC_METRICS = ROOT / "reports/icp_conference_materials/uno_sdf_magnetic_field_v21/magnetic_metrics.csv"
STRICT_REPORT = ROOT / "reports/icp_conference_materials/uno_strict_causal_oof_v27"
OUT = ROOT / "reports/icp_conference_materials/uno_left_asymmetry_root_cause_v28"
SEEDS = (411, 823, 1237)


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64).reshape(-1)
    b = np.asarray(second, dtype=np.float64).reshape(-1)
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1.0e-30))


def _delta_stats(values: np.ndarray) -> dict[str, float]:
    data = np.asarray(values, dtype=np.float64)
    left = data[0] - data[1]
    right = data[2] - data[1]
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    anchor_norm = max(float(np.linalg.norm(data[1])), 1.0e-30)
    return {
        "left_delta_norm": left_norm,
        "right_delta_norm": right_norm,
        "left_delta_relative_anchor_pct": 100.0 * left_norm / anchor_norm,
        "right_delta_relative_anchor_pct": 100.0 * right_norm / anchor_norm,
        "left_to_right_norm_ratio": left_norm / max(right_norm, 1.0e-30),
        "left_right_delta_cosine": _cosine(left, right),
    }


def _geometry_audit(index_rows: list[dict[str, str]]) -> dict[str, Any]:
    group_rows: dict[str, dict[str, str]] = {}
    for row in index_rows:
        group_rows.setdefault(row["base_case_id"], row)
    structures: list[dict[str, Any]] = []
    for group, row in sorted(group_rows.items()):
        layout_path = LAYOUT_ROOT / f"{row['case_id']}__coil_layout.csv"
        active = [item for item in _rows(layout_path) if int(float(item.get("active", 0) or 0)) == 1]
        centers = np.asarray([float(item["r_center"]) for item in active], dtype=np.float64)
        widths = np.asarray([float(item["width"]) for item in active], dtype=np.float64)
        heights = np.asarray([float(item["height"]) for item in active], dtype=np.float64)
        z_centers = np.asarray([float(item["z_center"]) for item in active], dtype=np.float64)
        gaps = np.diff(centers)
        structures.append({
            "group": group,
            "split": row["source_split"].strip().lower(),
            "count": len(active),
            "equal_spacing": bool(len(gaps) < 2 or np.max(np.abs(gaps - gaps.mean())) < 1.0e-6),
            "common_width": bool(np.ptp(widths) < 1.0e-6),
            "common_height": bool(np.ptp(heights) < 1.0e-6),
            "common_z": bool(np.ptp(z_centers) < 1.0e-6),
            "spacing_asymmetry_cm": float(gaps[-1] - gaps[0]) if len(gaps) >= 2 else 0.0,
        })

    anchor_layout = _rows(LAYOUT_ROOT / f"{v25.ANCHOR_CASE}__coil_layout.csv")
    active = [item for item in anchor_layout if int(float(item.get("active", 0) or 0)) == 1]
    anchor_centers = np.asarray([float(item["r_center"]) for item in active], dtype=np.float64)
    external = []
    for name, shift in (("left", -2.5), ("anchor", 0.0), ("right", 2.5)):
        centers = anchor_centers.copy()
        centers[len(centers) // 2] += shift
        gaps = np.diff(centers)
        external.append({
            "case": name,
            "middle_shift_cm": shift,
            "left_center_gap_cm": float(gaps[0]),
            "right_center_gap_cm": float(gaps[1]),
            "spacing_asymmetry_cm": float(gaps[1] - gaps[0]),
        })
    return {
        "teacher_structures": len(structures),
        "train_structures": sum(item["split"] == "train" for item in structures),
        "train_three_coil_structures": sum(item["split"] == "train" and item["count"] == 3 for item in structures),
        "equal_spacing_structures": sum(item["equal_spacing"] for item in structures),
        "individual_width_structures": sum(not item["common_width"] for item in structures),
        "individual_height_structures": sum(not item["common_height"] for item in structures),
        "individual_z_structures": sum(not item["common_z"] for item in structures),
        "teacher_spacing_asymmetry_range_cm": [
            float(min(item["spacing_asymmetry_cm"] for item in structures)),
            float(max(item["spacing_asymmetry_cm"] for item in structures)),
        ],
        "external_geometry": external,
    }


def _load_training_b(index_rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    fields_by_id = {row["case_id"]: row for row in _rows(FULL_FIELD_ROOT / "index.csv")}
    values: list[np.ndarray] = []
    for number, row in enumerate(index_rows, start=1):
        source = fields_by_id[row["case_id"]]
        with np.load(FULL_FIELD_ROOT / source["fields_npz"], allow_pickle=False) as pack:
            magnitude_mt = 1.0e3 * np.sqrt(
                np.square(np.asarray(pack["Br"], dtype=np.float64))
                + np.square(np.asarray(pack["Bz"], dtype=np.float64))
            )
        values.append(v25._pool(magnitude_mt).reshape(-1))
        if number % 60 == 0 or number == len(index_rows):
            print(f"[B fields] {number}/{len(index_rows)}", flush=True)
    return np.asarray(values, dtype=np.float64), np.asarray([row["source_split"].strip().lower() for row in index_rows])


def _magnetic_subspace(index_rows: list[dict[str, str]]) -> dict[str, Any]:
    training_b, splits = _load_training_b(index_rows)
    condition = v25._condition_features(
        np.asarray([float(row["pp"]) for row in index_rows]),
        np.asarray([float(row["pp0"]) for row in index_rows]),
        np.asarray([int(round(float(row["nncoil"]))) for row in index_rows]),
    )
    train = splits == "train"
    condition_mean = condition[train].mean(axis=0)
    condition_std = condition[train].std(axis=0)
    condition_std[condition_std < 1.0e-8] = 1.0
    condition_z = (condition - condition_mean) / condition_std
    weights = v25._ridge(condition_z[train], training_b[train], 1.0e-2)
    residual = training_b - v25._ridge_predict(condition_z, weights)
    centered_train = residual[train] - residual[train].mean(axis=0, keepdims=True)
    _, singular, basis = np.linalg.svd(centered_train, full_matrices=False)
    nonzero = int(np.count_nonzero(singular > singular[0] * 1.0e-7))

    with np.load(MAGNETIC_EXTERNAL, allow_pickle=False) as pack:
        external = np.stack([
            v25._pool(np.asarray(pack[key], dtype=np.float64)).reshape(-1)
            for key in ("truth_left_shift", "truth_anchor", "truth_right_shift")
        ])
    result: dict[str, Any] = {"training_residual_rank": nonzero, "external_delta_retention": {}}
    for case_index, case in ((0, "left"), (2, "right")):
        delta = external[case_index] - external[1]
        norm2 = max(float(np.dot(delta, delta)), 1.0e-30)
        case_result: dict[str, float] = {}
        for rank in (8, 16, 32, 64, nonzero):
            use = min(rank, nonzero)
            projected = (delta @ basis[:use].T) @ basis[:use]
            case_result[f"rank_{rank}_energy_retained"] = float(np.dot(projected, projected) / norm2)
            case_result[f"rank_{rank}_relative_reconstruction_error_pct"] = 100.0 * float(np.linalg.norm(delta - projected)) / np.sqrt(norm2)
        result["external_delta_retention"][case] = case_result
    result["external_truth_delta_geometry"] = _delta_stats(external)
    return result


@torch.no_grad()
def _strict_stage_trace(device: torch.device) -> dict[str, Any]:
    per_seed: list[dict[str, Any]] = []
    stage_arrays: dict[str, list[np.ndarray]] = {name: [] for name in ("coil_embedding", "vacuum_embedding", "aphi", "pabs", "profile", "flux")}
    for seed in SEEDS:
        aphi_model, pabs_model, profile_model, stored, _ = v27._restore(
            v27.RUN_ROOT / f"seed_{seed}" / "best.pt", device
        )
        coils, counts, condition, vacuum, _ = v25._external_inputs(stored)
        coils_t = torch.from_numpy(coils).to(device)
        counts_t = torch.from_numpy(counts).to(device)
        condition_t = torch.from_numpy(condition).to(device)
        vacuum_t = torch.from_numpy(vacuum).to(device)
        coil_embedding = aphi_model.coils(coils_t, counts_t)
        vacuum_embedding = aphi_model.vacuum(vacuum_t)
        aphi = aphi_model(coils_t, counts_t, condition_t, vacuum_t)
        pabs = pabs_model(aphi, condition_t)
        profile = profile_model(pabs)
        _, _, flux = v25._decode_profile(profile.cpu().numpy(), condition, stored)
        arrays = {
            "coil_embedding": coil_embedding.cpu().numpy(),
            "vacuum_embedding": vacuum_embedding.cpu().numpy(),
            "aphi": aphi.cpu().numpy(),
            "pabs": pabs.cpu().numpy(),
            "profile": profile.cpu().numpy(),
            "flux": flux,
        }
        for stage, values in arrays.items():
            stage_arrays[stage].append(values)
        per_seed.append({"seed": seed, "stages": {stage: _delta_stats(values) for stage, values in arrays.items()}})
    ensemble = {stage: _delta_stats(np.mean(np.stack(values), axis=0)) for stage, values in stage_arrays.items()}
    with np.load(STRICT_REPORT / "comparison_arrays.npz", allow_pickle=False) as pack:
        truth = np.asarray(pack["comsol"], dtype=np.float64)
        r2 = np.asarray(pack["r2_v25"], dtype=np.float64)
        strict = np.asarray(pack["strict_causal_oof"], dtype=np.float64)
    return {
        "per_seed": per_seed,
        "ensemble_stage_response": ensemble,
        "truth_bohm_response": _delta_stats(truth),
        "r2_v25_bohm_response": _delta_stats(r2),
        "strict_bohm_response": _delta_stats(strict),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index_rows = _rows(DATASET / "index_ignited.csv")
    case_ids = [row["case_id"] for row in index_rows]
    missing = []
    for row in index_rows:
        for key in ("fields_npz", "structure_npz"):
            if not (DATASET / row[key]).is_file():
                missing.append(f"{row['case_id']}:{key}")
    data_quality = {
        "case_count": len(index_rows),
        "unique_case_ids": len(set(case_ids)),
        "duplicate_case_ids": len(case_ids) - len(set(case_ids)),
        "missing_referenced_files": len(missing),
        "unique_pp": len(set(row["pp"] for row in index_rows)),
        "unique_pp0": len(set(row["pp0"] for row in index_rows)),
    }
    magnetic_metrics = _rows(MAGNETIC_METRICS)
    magnetic_response = {
        row["case"]: {
            "comsol_change_relative_anchor_pct": float(row["truth_change_relative_anchor_pct"]),
            "learned_response_norm_ratio": float(row["sdf_to_truth_response_norm_ratio"]),
            "learned_delta_error_pct": float(row["sdf_delta_error_relative_truth_pct"]),
        }
        for row in magnetic_metrics if row["case"] != "anchor"
    }
    result = {
        "schema": "icp_left_asymmetry_root_cause_v28",
        "training_cases_added": 0,
        "data_quality": data_quality,
        "geometry_support": _geometry_audit(index_rows),
        "magnetic_supervision_external_response": magnetic_response,
        "regular_geometry_magnetic_subspace": _magnetic_subspace(index_rows),
        "strict_stage_trace": _strict_stage_trace(v25._device()),
    }
    (OUT / "root_cause_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
