#!/usr/bin/env python3
"""Diagnose whether the existing ICP dataset can identify structural response.

This is an analysis-only script.  It does not modify the production training
pipeline or any trained checkpoint.  It measures (1) how much output variation
remains consistently associated with structure after a process-condition
baseline is removed and (2) how well the external differential-height field
perturbations are covered by the training geometry field subspace.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import prepare_icp_uno_gradient_geometry_inference_v32 as height_v34  # noqa: E402
from experiments.conference.scripts import run_icp_response_preserving_operator_v35 as v35  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


CACHE = ROOT / "runs/icp_two_route_accuracy_v25/feature_cache_v1.npz"
OUT = ROOT / "reports/icp_conference_materials/structural_identifiability_v38/diagnostics.json"


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float = 1.0e-2) -> np.ndarray:
    design = np.column_stack([np.ones(x.shape[0]), x])
    gram = design.T @ design
    regularizer = penalty * np.eye(gram.shape[0])
    regularizer[0, 0] = 0.0
    return np.linalg.solve(gram + regularizer, design.T @ y)


def _predict_ridge(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(x.shape[0]), x]) @ weights


def _summarize(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(values)),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "p75": float(np.quantile(values, 0.75)),
        "max": float(np.max(values)),
    }


def _shared_single_coil_support(samples: np.ndarray, external: np.ndarray) -> dict[str, object]:
    flat = np.asarray(samples, dtype=np.float64).reshape(len(samples), -1)
    flat -= flat.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(flat, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * 1.0e-8))
    energy = np.square(singular)
    cumulative = np.cumsum(energy) / max(np.sum(energy), 1.0e-30)
    k95 = int(np.searchsorted(cumulative, 0.95) + 1)
    result: dict[str, object] = {
        "training_single_coils": int(len(samples)),
        "k95": k95,
        "rank": rank,
    }
    for case_index, case_name in ((1, "mild_height"), (2, "strong_height")):
        deltas = np.asarray(external[case_index] - external[0], dtype=np.float64)
        active = np.linalg.norm(external[0].reshape(external.shape[1], -1), axis=1) > 1.0e-10
        deltas = deltas[active].reshape(int(np.sum(active)), -1)
        entry: dict[str, float] = {}
        for label, components in (("k95", k95), ("full", rank)):
            basis = vt[:components]
            projected = np.asarray([basis.T @ (basis @ delta) for delta in deltas])
            entry[f"coverage_{label}"] = float(
                np.linalg.norm(projected) / max(float(np.linalg.norm(deltas)), 1.0e-30)
            )
        result[case_name] = entry
    return result


def main() -> None:
    with np.load(CACHE, allow_pickle=False) as pack:
        cache = {key: np.asarray(pack[key]) for key in pack.files}

    groups = cache["groups"].astype(str)
    splits = cache["splits"].astype(str)
    train = splits == "train"
    condition_raw = v25._condition_features(cache["pp"], cache["pp0"], cache["counts"])
    condition_mean = condition_raw[train].mean(axis=0)
    condition_std = condition_raw[train].std(axis=0)
    condition_std[condition_std < 1.0e-8] = 1.0
    condition = (condition_raw - condition_mean) / condition_std

    # The constant Bohm-flux term cancels, so log(ni)+0.5*log(Te) is sufficient.
    log_flux = np.log(np.maximum(cache["ni_profiles"], 1.0e8)) + 0.5 * np.log(
        np.maximum(cache["te_effective_profiles"], 0.01)
    )
    baseline_weights = _ridge(condition[train], log_flux[train])
    residual = log_flux - _predict_ridge(condition, baseline_weights)

    train_groups = np.unique(groups[train])
    group_means = np.asarray([residual[(groups == group) & train].mean(axis=0) for group in train_groups])
    group_counts = np.asarray([np.sum((groups == group) & train) for group in train_groups])
    grand_mean = np.average(group_means, axis=0, weights=group_counts)
    between_energy = float(
        np.sum(group_counts[:, None] * np.square(group_means - grand_mean[None]))
    )
    within_energy = float(
        sum(
            np.sum(np.square(residual[(groups == group) & train] - group_means[index]))
            for index, group in enumerate(train_groups)
        )
    )
    structural_share = between_energy / max(between_energy + within_energy, 1.0e-30)
    group_count = len(train_groups)
    train_row_count = int(np.sum(train))
    mean_square_between = between_energy / max(group_count - 1, 1)
    mean_square_within = within_energy / max(train_row_count - group_count, 1)
    effective_group_size = (
        train_row_count - float(np.sum(np.square(group_counts))) / train_row_count
    ) / max(group_count - 1, 1)
    structural_icc = (mean_square_between - mean_square_within) / max(
        mean_square_between + (effective_group_size - 1.0) * mean_square_within,
        1.0e-30,
    )

    _, singular, _ = np.linalg.svd(group_means - grand_mean[None], full_matrices=False)
    response_energy = np.square(singular)
    response_cumulative = np.cumsum(response_energy) / max(np.sum(response_energy), 1.0e-30)

    # Condition matching is approximate: every raw (pp, pp0, count) tuple is unique.
    nearest_other_group = []
    train_indices = np.flatnonzero(train)
    for index in train_indices:
        candidates = train_indices[groups[train_indices] != groups[index]]
        nearest_other_group.append(float(np.min(np.linalg.norm(condition[candidates] - condition[index], axis=1))))

    vacuum_raw = cache["vacuum_fields"].astype(np.float32)
    vacuum_scale = np.quantile(np.abs(vacuum_raw[train]), 0.90, axis=(0, 2, 3)).astype(np.float32)
    vacuum_scale[vacuum_scale < 1.0e-12] = 1.0
    vacuum = np.arcsinh(vacuum_raw / vacuum_scale[None, :, None, None]).astype(np.float64)
    group_fields = np.asarray([vacuum[(groups == group) & train].mean(axis=0) for group in train_groups])
    flat_fields = group_fields.reshape(len(train_groups), -1)
    flat_fields -= flat_fields.mean(axis=0, keepdims=True)
    _, field_singular, field_vt = np.linalg.svd(flat_fields, full_matrices=False)
    field_rank = int(np.sum(field_singular > field_singular[0] * 1.0e-8))
    field_energy = np.square(field_singular)
    field_cumulative = np.cumsum(field_energy) / max(np.sum(field_energy), 1.0e-30)
    k95 = int(np.searchsorted(field_cumulative, 0.95) + 1)
    k99 = int(np.searchsorted(field_cumulative, 0.99) + 1)

    state = {
        "condition_mean": condition_mean.astype(np.float32),
        "condition_std": condition_std.astype(np.float32),
        "vacuum_scale": vacuum_scale,
    }
    _, _, _, external_vacuum, external_layouts, _ = height_v34._raw_inputs(state)
    external_flat = np.asarray(external_vacuum, dtype=np.float64).reshape(3, -1)
    train_pair_norms = []
    for left in range(len(flat_fields)):
        for right in range(left + 1, len(flat_fields)):
            train_pair_norms.append(float(np.linalg.norm(flat_fields[left] - flat_fields[right])))
    train_pair_norms = np.asarray(train_pair_norms)

    coverage: dict[str, dict[str, float]] = {}
    for case_index, case_name in ((1, "mild_height"), (2, "strong_height")):
        delta = external_flat[case_index] - external_flat[0]
        norm = float(np.linalg.norm(delta))
        entry: dict[str, float] = {"field_delta_norm": norm}
        for label, components in (("k95", k95), ("k99", k99), ("full", field_rank)):
            basis = field_vt[:components]
            projection = basis.T @ (basis @ delta)
            entry[f"coverage_{label}"] = float(np.linalg.norm(projection) / max(norm, 1.0e-30))
        entry["training_pair_distance_percentile"] = float(np.mean(train_pair_norms <= norm) * 100.0)
        coverage[case_name] = entry

    # A stricter support check uses only the eight three-coil training structures,
    # because the external height-gradient cases also contain three active coils.
    train_group_coil_counts = np.asarray(
        [int(cache["counts"][(groups == group) & train][0]) for group in train_groups]
    )
    same_count_fields = group_fields[train_group_coil_counts == 3].reshape(-1, group_fields.shape[1] * group_fields.shape[2] * group_fields.shape[3])
    same_count_fields -= same_count_fields.mean(axis=0, keepdims=True)
    _, same_singular, same_vt = np.linalg.svd(same_count_fields, full_matrices=False)
    same_rank = int(np.sum(same_singular > same_singular[0] * 1.0e-8))
    same_energy = np.square(same_singular)
    same_cumulative = np.cumsum(same_energy) / max(np.sum(same_energy), 1.0e-30)
    same_k95 = int(np.searchsorted(same_cumulative, 0.95) + 1)
    same_coverage: dict[str, dict[str, float]] = {}
    for case_index, case_name in ((1, "mild_height"), (2, "strong_height")):
        delta = external_flat[case_index] - external_flat[0]
        norm = float(np.linalg.norm(delta))
        basis = same_vt[:same_k95]
        projection = basis.T @ (basis @ delta)
        full_basis = same_vt[:same_rank]
        full_projection = full_basis.T @ (full_basis @ delta)
        same_coverage[case_name] = {
            "coverage_k95": float(np.linalg.norm(projection) / max(norm, 1.0e-30)),
            "coverage_full": float(np.linalg.norm(full_projection) / max(norm, 1.0e-30)),
        }

    with np.load(v35.PER_COIL_CACHE, allow_pickle=False) as stored:
        per_coil_raw = np.asarray(stored["per_coil_vacuum_fields"], dtype=np.float32)
    per_coil_scales = []
    for channel in range(3):
        values = np.abs(per_coil_raw[train, :, channel]).reshape(-1)
        positive = values[values > 0.0]
        per_coil_scales.append(max(float(np.quantile(positive, 0.90)), 1.0e-12))
    per_coil_scale = np.asarray(per_coil_scales, dtype=np.float32)
    per_coil = np.arcsinh(per_coil_raw / per_coil_scale[None, None, :, None, None]).astype(np.float64)
    per_coil_group_fields = np.asarray(
        [per_coil[(groups == group) & train].mean(axis=0) for group in train_groups]
    )
    same_per_coil_fields = per_coil_group_fields[train_group_coil_counts == 3].reshape(len(same_count_fields), -1)
    same_per_coil_fields -= same_per_coil_fields.mean(axis=0, keepdims=True)
    _, per_coil_singular, per_coil_vt = np.linalg.svd(same_per_coil_fields, full_matrices=False)
    per_coil_rank = int(np.sum(per_coil_singular > per_coil_singular[0] * 1.0e-8))
    per_coil_energy = np.square(per_coil_singular)
    per_coil_cumulative = np.cumsum(per_coil_energy) / max(np.sum(per_coil_energy), 1.0e-30)
    per_coil_k95 = int(np.searchsorted(per_coil_cumulative, 0.95) + 1)
    external_per_coil = v35._external_per_coil_vacuum(external_layouts, per_coil_scale).astype(np.float64).reshape(3, -1)
    per_coil_coverage: dict[str, dict[str, float]] = {}
    for case_index, case_name in ((1, "mild_height"), (2, "strong_height")):
        delta = external_per_coil[case_index] - external_per_coil[0]
        norm = float(np.linalg.norm(delta))
        basis95 = per_coil_vt[:per_coil_k95]
        basis_full = per_coil_vt[:per_coil_rank]
        projection95 = basis95.T @ (basis95 @ delta)
        projection_full = basis_full.T @ (basis_full @ delta)
        per_coil_coverage[case_name] = {
            "coverage_k95": float(np.linalg.norm(projection95) / max(norm, 1.0e-30)),
            "coverage_full": float(np.linalg.norm(projection_full) / max(norm, 1.0e-30)),
        }
    external_per_coil_shaped = v35._external_per_coil_vacuum(external_layouts, per_coil_scale).astype(np.float64)
    active_all = np.linalg.norm(per_coil_group_fields.reshape(len(per_coil_group_fields), 6, -1), axis=2) > 1.0e-10
    single_coils_all = per_coil_group_fields[active_all]
    three_coil_group_fields = per_coil_group_fields[train_group_coil_counts == 3]
    active_three = np.linalg.norm(three_coil_group_fields.reshape(len(three_coil_group_fields), 6, -1), axis=2) > 1.0e-10
    single_coils_three = three_coil_group_fields[active_three]
    shared_single_coil_all = _shared_single_coil_support(single_coils_all, external_per_coil_shaped)
    shared_single_coil_three = _shared_single_coil_support(single_coils_three, external_per_coil_shaped)

    raw_conditions = np.column_stack([cache["pp"], cache["pp0"], cache["counts"]])
    _, raw_condition_counts = np.unique(raw_conditions, axis=0, return_counts=True)
    cases_per_group = np.unique(groups, return_counts=True)[1]
    split_group_counts = {
        split: int(len(np.unique(groups[splits == split]))) for split in sorted(np.unique(splits))
    }
    result = {
        "source": str(CACHE.relative_to(ROOT)),
        "rows": int(len(groups)),
        "structures": int(len(np.unique(groups))),
        "split_group_counts": split_group_counts,
        "cases_per_structure": _summarize(cases_per_group),
        "unique_raw_conditions": int(len(raw_condition_counts)),
        "max_exact_raw_condition_repeats": int(np.max(raw_condition_counts)),
        "nearest_other_structure_condition_distance": _summarize(np.asarray(nearest_other_group)),
        "condition_residual_structure_share": float(structural_share),
        "condition_residual_structure_icc": float(structural_icc),
        "response_group_mean_pod_cumulative": {
            str(k): float(response_cumulative[min(k, len(response_cumulative)) - 1]) for k in (1, 2, 3, 5, 10)
        },
        "field_pod": {
            "k95": k95,
            "k99": k99,
            "rank": field_rank,
            "cumulative_at_1": float(field_cumulative[0]),
            "cumulative_at_3": float(field_cumulative[min(2, len(field_cumulative) - 1)]),
            "cumulative_at_5": float(field_cumulative[min(4, len(field_cumulative) - 1)]),
        },
        "external_height_field_coverage": coverage,
        "same_three_coil_field_pod": {
            "training_structures": int(len(same_count_fields)),
            "k95": same_k95,
            "rank": same_rank,
            "external_height_field_coverage": same_coverage,
        },
        "same_three_coil_per_coil_field_pod": {
            "training_structures": int(len(same_per_coil_fields)),
            "k95": per_coil_k95,
            "rank": per_coil_rank,
            "external_height_field_coverage": per_coil_coverage,
        },
        "shared_single_coil_field_pod_all_counts": shared_single_coil_all,
        "shared_single_coil_field_pod_three_coil_only": shared_single_coil_three,
        "interpretation_guardrail": (
            "Input-field coverage is necessary but does not prove that the output-response amplitude is identifiable."
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
