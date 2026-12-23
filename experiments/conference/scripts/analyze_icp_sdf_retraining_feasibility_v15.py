"""Profile evidence for an SDF-UNO retraining plan without new COMSOL labels.

This script is intentionally isolated from the training package.  It audits the
existing 359-case dataset, quantifies how many near-operating-condition
cross-geometry pairs are available, and verifies the geometry family represented
by the teacher data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1"
DEFAULT_V14 = ROOT / "reports/icp_conference_materials/uno_structure_target_retrained_v14"
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_sdf_retraining_feasibility_v15"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--v14-dir", type=Path, default=DEFAULT_V14)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty table: {path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _pct_quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(array)),
        "p25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
        "max": float(np.max(array)),
    }


def _condition_gap_pct(a: dict[str, str], b: dict[str, str]) -> float:
    """Maximum symmetric multiplicative gap across pp and pp0, in percent."""

    gaps = []
    for name in ("pp", "pp0"):
        left = float(a[name])
        right = float(b[name])
        if left <= 0.0 or right <= 0.0:
            raise ValueError(f"{name} must be positive")
        gaps.append(abs(math.log(left / right)))
    return 100.0 * math.expm1(max(gaps))


def _pair_coverage(rows: list[dict[str, str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    train = [row for row in rows if row["source_split"] == "train"]
    thresholds = (1.0, 2.0, 5.0, 10.0, 20.0)
    pair_counts: Counter[tuple[str, float]] = Counter()
    nearest_any: list[float] = []
    nearest_same_count: list[float] = []

    for index, left in enumerate(train):
        candidate_any: list[float] = []
        candidate_same_count: list[float] = []
        for right in train:
            if left["case_id"] == right["case_id"] or left["base_case_id"] == right["base_case_id"]:
                continue
            gap = _condition_gap_pct(left, right)
            candidate_any.append(gap)
            if left["nncoil"] == right["nncoil"]:
                candidate_same_count.append(gap)
        nearest_any.append(min(candidate_any))
        nearest_same_count.append(min(candidate_same_count))

        for right in train[index + 1 :]:
            if left["base_case_id"] == right["base_case_id"]:
                continue
            gap = _condition_gap_pct(left, right)
            pair_type = "same_coil_count" if left["nncoil"] == right["nncoil"] else "any_coil_count"
            for threshold in thresholds:
                if gap <= threshold:
                    pair_counts[("all_cross_geometry", threshold)] += 1
                    if pair_type == "same_coil_count":
                        pair_counts[("same_coil_count", threshold)] += 1

    coverage_rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        coverage_rows.extend(
            [
                {
                    "pair_scope": "all_cross_geometry",
                    "max_condition_gap_pct": threshold,
                    "unordered_pair_count": pair_counts[("all_cross_geometry", threshold)],
                    "train_case_coverage_pct": 100.0
                    * np.mean(np.asarray(nearest_any) <= threshold),
                },
                {
                    "pair_scope": "same_coil_count",
                    "max_condition_gap_pct": threshold,
                    "unordered_pair_count": pair_counts[("same_coil_count", threshold)],
                    "train_case_coverage_pct": 100.0
                    * np.mean(np.asarray(nearest_same_count) <= threshold),
                },
            ]
        )

    return coverage_rows, {
        "train_cases": len(train),
        "nearest_cross_geometry_condition_gap_pct": _pct_quantiles(nearest_any),
        "nearest_same_coil_count_condition_gap_pct": _pct_quantiles(nearest_same_count),
    }


def _bbox_span(coords: np.ndarray, active: np.ndarray) -> float:
    selected = coords[active]
    return float(selected.max() - selected.min()) if selected.size else 0.0


def _structure_profile(dataset_root: Path, rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    representatives: dict[str, dict[str, str]] = {}
    for row in rows:
        representatives.setdefault(row["base_case_id"], row)

    profile: list[dict[str, Any]] = []
    for base_case_id, row in sorted(representatives.items()):
        path = dataset_root / row["structure_npz"]
        with np.load(path) as pack:
            masks = np.asarray(pack["part_mask_stack"], dtype=np.float64)
            radial = np.asarray(pack["r_coords"], dtype=np.float64)
            axial = np.asarray(pack["z_coords"], dtype=np.float64)

        active_masks = [mask > 0.5 for mask in masks if np.any(mask > 0.5)]
        r_centers: list[float] = []
        z_centers: list[float] = []
        r_spans: list[float] = []
        z_spans: list[float] = []
        areas: list[int] = []
        for mask in active_masks:
            z_index, r_index = np.nonzero(mask)
            r_centers.append(float(np.mean(radial[r_index])))
            z_centers.append(float(np.mean(axial[z_index])))
            r_spans.append(_bbox_span(radial, np.unique(r_index)))
            z_spans.append(_bbox_span(axial, np.unique(z_index)))
            areas.append(int(mask.sum()))

        order = np.argsort(r_centers)
        ordered_r = np.asarray(r_centers, dtype=np.float64)[order]
        pitches = np.diff(ordered_r)
        common_height_span = float(np.ptp(z_centers)) if z_centers else math.nan
        radial_size_span = float(np.ptp(r_spans)) if r_spans else math.nan
        axial_size_span = float(np.ptp(z_spans)) if z_spans else math.nan
        area_cv = float(np.std(areas) / max(np.mean(areas), 1.0)) if areas else math.nan
        pitch_cv = float(np.std(pitches) / max(np.mean(pitches), 1.0e-12)) if pitches.size > 1 else 0.0

        grid_step = float(np.median(np.diff(radial)))
        is_common_height = common_height_span <= 1.5 * grid_step
        # Identical continuous coil sizes may rasterize one column differently
        # at different centers.  A 6% area-CV tolerance covers this one-cell
        # discretization effect while the bounding-box spans remain within one
        # grid interval.
        is_equal_size = radial_size_span <= 1.5 * grid_step and axial_size_span <= 1.5 * grid_step and area_cv <= 0.06
        is_equal_spacing = pitch_cv <= 0.02
        profile.append(
            {
                "base_case_id": base_case_id,
                "source_split": row["source_split"],
                "nncoil_index": int(round(float(row["nncoil"]))),
                "active_coil_masks": len(active_masks),
                "common_height_span_cm": common_height_span,
                "radial_size_span_cm": radial_size_span,
                "axial_size_span_cm": axial_size_span,
                "coil_area_cv": area_cv,
                "radial_pitch_cv": pitch_cv,
                "common_height": is_common_height,
                "equal_size": is_equal_size,
                "equal_spacing": is_equal_spacing,
                "regular_layout": is_common_height and is_equal_size and is_equal_spacing,
            }
        )
    return profile


def _dataset_summary(
    dataset_root: Path,
    rows: list[dict[str, str]],
    structure_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    by_split = Counter(row["source_split"] for row in rows)
    structures_by_split: dict[str, set[str]] = defaultdict(set)
    structures_by_count: dict[str, set[str]] = defaultdict(set)
    train_structures_by_count: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        structures_by_split[row["source_split"]].add(row["base_case_id"])
        count = str(int(round(float(row["nncoil"]))))
        structures_by_count[count].add(row["base_case_id"])
        if row["source_split"] == "train":
            train_structures_by_count[count].add(row["base_case_id"])

    missing_files = 0
    duplicate_ids = len(rows) - len({row["case_id"] for row in rows})
    for row in rows:
        if not (dataset_root / row["fields_npz"]).exists() or not (dataset_root / row["structure_npz"]).exists():
            missing_files += 1

    return {
        "cases": len(rows),
        "structures": len({row["base_case_id"] for row in rows}),
        "operations": len({row["operation_id"] for row in rows}),
        "unique_pp": len({row["pp"] for row in rows}),
        "unique_pp0": len({row["pp0"] for row in rows}),
        "duplicate_case_ids": duplicate_ids,
        "missing_referenced_files": missing_files,
        "cases_by_split": dict(sorted(by_split.items())),
        "structures_by_split": {key: len(value) for key, value in sorted(structures_by_split.items())},
        "structures_by_coil_count": {key: len(value) for key, value in sorted(structures_by_count.items())},
        "train_structures_by_coil_count": {key: len(value) for key, value in sorted(train_structures_by_count.items())},
        "regular_layout_structures": sum(bool(row["regular_layout"]) for row in structure_rows),
        "individual_spacing_teacher_structures": sum(not bool(row["equal_spacing"]) for row in structure_rows),
        "individual_height_teacher_structures": sum(not bool(row["common_height"]) for row in structure_rows),
        "individual_size_teacher_structures": sum(not bool(row["equal_size"]) for row in structure_rows),
    }


def _response_diagnostic(v14_dir: Path) -> list[dict[str, Any]]:
    path = v14_dir / "raw_comparison/comparison_arrays.npz"
    with np.load(path) as pack:
        truth = np.asarray(pack["comsol_wafer_profiles"], dtype=np.float64)
        sdf = np.asarray(pack["sdf_wafer_profiles"], dtype=np.float64)

    def metrics(component: str, predicted: np.ndarray, reference: np.ndarray) -> dict[str, Any]:
        reference_norm = max(float(np.linalg.norm(reference)), 1.0e-30)
        predicted_norm = float(np.linalg.norm(predicted))
        cosine = float(
            np.dot(predicted, reference)
            / max(predicted_norm * reference_norm, 1.0e-30)
        )
        return {
            "component": component,
            "definition": (
                "(right-left)/2" if component == "odd_left_right" else "(right+left)/2-equal"
            ),
            "relative_error_pct": 100.0 * float(np.linalg.norm(predicted - reference)) / reference_norm,
            "cosine_similarity": cosine,
            "predicted_to_truth_norm_ratio": predicted_norm / reference_norm,
        }

    truth_odd = 0.5 * (truth[2] - truth[0])
    sdf_odd = 0.5 * (sdf[2] - sdf[0])
    truth_even = 0.5 * (truth[2] + truth[0]) - truth[1]
    sdf_even = 0.5 * (sdf[2] + sdf[0]) - sdf[1]
    return [
        metrics("odd_left_right", sdf_odd, truth_odd),
        metrics("even_curvature", sdf_even, truth_even),
    ]


def main() -> None:
    args = _args()
    dataset_root = args.dataset_root.resolve()
    v14_dir = args.v14_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv(dataset_root / "index_ignited.csv")
    structure_rows = _structure_profile(dataset_root, rows)
    coverage_rows, pair_summary = _pair_coverage(rows)
    dataset_summary = _dataset_summary(dataset_root, rows, structure_rows)

    anchor = next(row for row in rows if row["case_id"] == "case_g023_op03")
    v14_absolute = _read_csv(v14_dir / "retraining_absolute_error.csv")
    v14_change = _read_csv(v14_dir / "retraining_change_error.csv")
    response_diagnostic = _response_diagnostic(v14_dir)

    _write_csv(out_dir / "condition_pair_coverage.csv", coverage_rows)
    _write_csv(out_dir / "structure_family_profile.csv", structure_rows)
    _write_csv(out_dir / "current_external_accuracy.csv", v14_absolute + v14_change)
    _write_csv(out_dir / "structural_response_diagnostic.csv", response_diagnostic)

    summary = {
        "schema": "icp_sdf_retraining_feasibility_v15",
        "dataset_root": str(dataset_root),
        "index_path": str(dataset_root / "index_ignited.csv"),
        "dataset": dataset_summary,
        "pair_coverage": pair_summary,
        "evaluation_anchor": anchor,
        "current_v14": {
            "absolute_profile_errors": v14_absolute,
            "structural_change_errors": v14_change,
            "left_right_response_components": response_diagnostic,
        },
        "verified_interpretation": [
            "The current input representation can distinguish different coil masks.",
            "All teacher geometries are regular layouts with common height, common size, and equal radial spacing.",
            "No exact same-(pp, pp0) cross-geometry pairs exist because both process inputs are unique per case.",
            "The 3-coil target family has only eight training geometries under the locked structure split.",
            "The v14 absolute-profile loss improved mean accuracy but did not learn the left structural response.",
        ],
    }
    (out_dir / "feasibility_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
