#!/usr/bin/env python3
"""Audit geometry-mode and response identifiability for radical post-v38 designs."""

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

from experiments.conference.scripts import run_icp_shared_coil_lowrank_v38 as v38  # noqa: E402


OUT = ROOT / "reports/icp_conference_materials/uno_v38_radical_design_v41/diagnostics.json"
LAYOUT_ROOT = ROOT / "data/outputs_icp_stage4_enriched_360/structure/coil_layout"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _summary(values: np.ndarray) -> dict[str, float]:
    x = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(x)),
        "p25": float(np.quantile(x, 0.25)),
        "median": float(np.median(x)),
        "p75": float(np.quantile(x, 0.75)),
        "max": float(np.max(x)),
    }


def _projection_fraction(vector: np.ndarray, basis: np.ndarray) -> float:
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    b = np.asarray(basis, dtype=np.float64)
    projected = b.T @ (b @ v)
    return float(np.linalg.norm(projected) / max(float(np.linalg.norm(v)), 1.0e-30))


def _pca_basis(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    x = np.asarray(samples, dtype=np.float64)
    centered = x - x.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    if singular.size == 0 or singular[0] <= 0.0:
        return singular, vt, 0
    rank = int(np.sum(singular > singular[0] * 1.0e-8))
    return singular, vt, rank


def _layout_inventory(case_ids: np.ndarray, group_names: np.ndarray, splits: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case_id, group, split in zip(case_ids.astype(str), group_names.astype(str), splits.astype(str), strict=True):
        active = [row for row in _read_csv(LAYOUT_ROOT / f"{case_id}__coil_layout.csv") if int(float(row.get("active", 0) or 0)) == 1]
        r = np.asarray([float(row["r_center"]) for row in active])
        z = np.asarray([float(row["z_center"]) for row in active])
        width = np.asarray([float(row["width"]) for row in active])
        height = np.asarray([float(row["height"]) for row in active])
        spacing = np.diff(r)
        rows.append({
            "group": group,
            "case_id": case_id,
            "split": split,
            "count": int(len(active)),
            "common_z_cm": float(np.mean(z)),
            "common_width_cm": float(np.mean(width)),
            "common_height_cm": float(np.mean(height)),
            "radial_center_cm": float(np.mean(r)),
            "mean_pitch_cm": float(np.mean(spacing)) if spacing.size else 0.0,
            "z_within_range_cm": float(np.ptp(z)),
            "width_within_range_cm": float(np.ptp(width)),
            "height_within_range_cm": float(np.ptp(height)),
            "pitch_nonuniformity": float(np.std(spacing) / max(float(np.mean(np.abs(spacing))), 1.0e-30)) if spacing.size else 0.0,
            "z_values_cm": z.tolist(),
            "width_values_cm": width.tolist(),
            "height_values_cm": height.tolist(),
            "r_values_cm": r.tolist(),
        })
    result = {
        "structure_count": int(len(rows)),
        "count_distribution": {str(count): int(sum(row["count"] == count for row in rows)) for count in sorted({row["count"] for row in rows})},
        "split_distribution": {split: int(sum(row["split"] == split for row in rows)) for split in sorted({row["split"] for row in rows})},
        "structures_with_equal_coil_z": int(sum(row["z_within_range_cm"] < 1.0e-8 for row in rows)),
        "structures_with_equal_coil_width": int(sum(row["width_within_range_cm"] < 1.0e-8 for row in rows)),
        "structures_with_equal_coil_height": int(sum(row["height_within_range_cm"] < 1.0e-8 for row in rows)),
        "structures_with_uniform_pitch": int(sum(row["pitch_nonuniformity"] < 1.0e-8 for row in rows)),
        "common_z_cm": _summary(np.asarray([row["common_z_cm"] for row in rows])),
        "common_width_cm": _summary(np.asarray([row["common_width_cm"] for row in rows])),
        "common_height_cm": _summary(np.asarray([row["common_height_cm"] for row in rows])),
        "radial_center_cm": _summary(np.asarray([row["radial_center_cm"] for row in rows])),
        "mean_pitch_cm": _summary(np.asarray([row["mean_pitch_cm"] for row in rows])),
        "pitch_nonuniformity": _summary(np.asarray([row["pitch_nonuniformity"] for row in rows])),
    }
    return rows, result


def _mode_audit(layouts: list[dict[str, Any]]) -> dict[str, Any]:
    three = [row for row in layouts if row["count"] == 3 and row["split"] == "train"]
    z = np.asarray([row["z_values_cm"] for row in three], dtype=np.float64)
    width = np.asarray([row["width_values_cm"] for row in three], dtype=np.float64)
    radial = np.asarray([row["r_values_cm"] for row in three], dtype=np.float64)
    common = np.ones(3, dtype=np.float64) / np.sqrt(3.0)
    differential_basis = np.asarray([[1.0, -1.0, 0.0], [1.0, 1.0, -2.0]], dtype=np.float64)
    differential_basis /= np.linalg.norm(differential_basis, axis=1, keepdims=True)
    z_common = z @ common
    z_differential = z @ differential_basis.T
    width_common = width @ common
    width_differential = width @ differential_basis.T
    _, z_vt, z_rank = _pca_basis(z)
    _, width_vt, width_rank = _pca_basis(width)
    _, radial_vt, radial_rank = _pca_basis(radial)
    external = {
        "mild": np.asarray([-0.25, 0.0, 0.25], dtype=np.float64),
        "strong": np.asarray([-0.50, 0.0, 0.50], dtype=np.float64),
    }
    external_rows: dict[str, Any] = {}
    for name, delta in external.items():
        common_component = float(abs(np.dot(delta, common)))
        differential_component = float(np.linalg.norm(differential_basis @ delta))
        external_rows[name] = {
            "offsets_cm": delta.tolist(),
            "offset_norm_cm": float(np.linalg.norm(delta)),
            "common_component_norm_cm": common_component,
            "differential_component_norm_cm": differential_component,
            "differential_fraction": differential_component / max(float(np.linalg.norm(delta)), 1.0e-30),
            "projection_on_train_three_coil_z_span": _projection_fraction(delta, z_vt[:z_rank]) if z_rank else 0.0,
        }
    return {
        "three_coil_train_structures": int(len(three)),
        "z_mode_rank": z_rank,
        "width_mode_rank": width_rank,
        "radial_position_rank": radial_rank,
        "z_common_variation_std_cm": float(np.std(z_common)),
        "z_differential_variation_max_cm": float(np.max(np.abs(z_differential))),
        "width_common_variation_std_cm": float(np.std(width_common)),
        "width_differential_variation_max_cm": float(np.max(np.abs(width_differential))),
        "external_height_modes": external_rows,
    }


def _response_audit(cache: dict[str, np.ndarray], state: dict[str, Any]) -> dict[str, Any]:
    train_groups = np.flatnonzero(state["group_splits"] == "train")
    residual_train = np.asarray(state["group_residual"])[train_groups]
    singular, vt, rank = _pca_basis(residual_train)
    energy = np.square(singular)
    cumulative = np.cumsum(energy) / max(float(np.sum(energy)), 1.0e-30)
    with np.load(v38.HEIGHT_TRUTH, allow_pickle=False) as stored:
        truth = np.asarray(stored["comsol"], dtype=np.float64)
    with np.load(v38.V37_ARRAYS, allow_pickle=False) as stored:
        v37_external = np.asarray(stored["interaction_v37"], dtype=np.float64)
    with np.load(v38.REPORT_ROOT / "comparison_arrays.npz", allow_pickle=False) as stored:
        v38_external = np.asarray(stored["shared_coil_v38"], dtype=np.float64)
    output: dict[str, Any] = {
        "train_structure_residual_rank": rank,
        "train_residual_cumulative_energy": {str(k): float(cumulative[min(k, len(cumulative)) - 1]) for k in (1, 2, 3, 5, 10)},
    }
    for index, name in ((1, "mild"), (2, "strong")):
        truth_log_delta = np.log(np.maximum(truth[index], 1.0e-30)) - np.log(np.maximum(truth[0], 1.0e-30))
        baseline_log_delta = np.log(np.maximum(v37_external[index], 1.0e-30)) - np.log(np.maximum(v37_external[0], 1.0e-30))
        correction_delta = truth_log_delta - baseline_log_delta
        prediction_delta = v38_external[index] - v38_external[0]
        truth_delta = truth[index] - truth[0]
        pred_norm = float(np.linalg.norm(prediction_delta))
        truth_norm = float(np.linalg.norm(truth_delta))
        output[name] = {
            "truth_log_response_projection_top2": _projection_fraction(truth_log_delta, vt[:2]),
            "truth_log_response_projection_top5": _projection_fraction(truth_log_delta, vt[:5]),
            "truth_log_response_projection_full": _projection_fraction(truth_log_delta, vt[:rank]),
            "v37_correction_delta_projection_top2": _projection_fraction(correction_delta, vt[:2]),
            "v37_correction_delta_projection_top5": _projection_fraction(correction_delta, vt[:5]),
            "v37_correction_delta_projection_full": _projection_fraction(correction_delta, vt[:rank]),
            "v38_response_gain": pred_norm / max(truth_norm, 1.0e-30),
            "v38_response_direction_cosine": float(np.dot(prediction_delta, truth_delta) / max(pred_norm * truth_norm, 1.0e-30)),
        }
    return output


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = v38._load_cache()
    frozen_v37 = v38._frozen_v37_predictions(cache, device)
    state = v38._prepare_state(cache, frozen_v37, 96, 24)
    representative_case_ids = np.asarray(cache["case_ids"])[state["representatives"]]
    layouts, inventory = _layout_inventory(representative_case_ids, state["unique_groups"], state["group_splits"])
    prior_path = ROOT / "reports/icp_conference_materials/structural_identifiability_v38/diagnostics.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    result = {
        "schema": "icp_v38_radical_design_v41_diagnostics",
        "dataset": {
            "labelled_cases": int(len(cache["case_ids"])),
            "structures": int(len(state["unique_groups"])),
            "split": {split: int(np.sum(state["group_splits"] == split)) for split in ("train", "val", "test")},
            "unique_raw_conditions": int(prior["unique_raw_conditions"]),
            "condition_residual_structure_share": float(prior["condition_residual_structure_share"]),
            "condition_residual_structure_icc": float(prior["condition_residual_structure_icc"]),
        },
        "layout_inventory": inventory,
        "geometry_mode_audit": _mode_audit(layouts),
        "input_field_support": {
            "global_field_full_coverage": {
                "mild": float(prior["external_height_field_coverage"]["mild_height"]["coverage_full"]),
                "strong": float(prior["external_height_field_coverage"]["strong_height"]["coverage_full"]),
            },
            "same_three_coil_per_coil_full_coverage": {
                "mild": float(prior["same_three_coil_per_coil_field_pod"]["external_height_field_coverage"]["mild_height"]["coverage_full"]),
                "strong": float(prior["same_three_coil_per_coil_field_pod"]["external_height_field_coverage"]["strong_height"]["coverage_full"]),
            },
            "shared_single_coil_all_counts_full_coverage": {
                "mild": float(prior["shared_single_coil_field_pod_all_counts"]["mild_height"]["coverage_full"]),
                "strong": float(prior["shared_single_coil_field_pod_all_counts"]["strong_height"]["coverage_full"]),
            },
        },
        "output_response_support": _response_audit(cache, state),
        "interpretation": {
            "verified": "The external individual-height mode is exactly differential while all labelled layouts use common within-structure z and size.",
            "inference": "The main missing object is the supervised geometry-to-response Jacobian for symmetry-breaking coil interventions, not raw input encodability or output-basis capacity alone.",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
