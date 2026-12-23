#!/usr/bin/env python
"""Select the 20 G2 layouts using G1-only coverage and model disagreement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from generate_design_manifest import (  # noqa: E402
    HEIGHT_BOUNDS,
    LAYOUT_FIELDS,
    MAX_SLOTS,
    R_BOUNDS,
    WIDTH_BOUNDS,
    Z_CLEARANCE_BOUNDS,
    Coil,
    Layout,
    _geometry_vector,
    _layout_rows,
    _legacy_projection,
    _random_feasible_coils,
    _validate_coils,
)


E_CHARGE = 1.602176634e-19
ARGON_ION_MASS = 39.948 * 1.66053906660e-27


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _coils_from_layout(path: Path) -> tuple[Coil, ...]:
    rows = _read_csv(path)
    coils = tuple(
        Coil(
            r_center=float(row["r_center"]),
            z_clearance=float(row["z_min"]) - 14.0,
            width=float(row["width"]),
            height=float(row["height"]),
        )
        for row in rows
        if int(float(row.get("active", 0) or 0)) == 1
    )
    _validate_coils(coils)
    return coils


def _coarse_sdf(coils: tuple[Coil, ...]) -> np.ndarray:
    radial = np.linspace(R_BOUNDS[0], R_BOUNDS[1], 32, dtype=np.float64)
    axial = np.linspace(14.0 + Z_CLEARANCE_BOUNDS[0], 14.0 + Z_CLEARANCE_BOUNDS[1] + HEIGHT_BOUNDS[1], 20)
    rr, zz = np.meshgrid(radial, axial)
    channels: list[np.ndarray] = []
    for slot in range(MAX_SLOTS):
        if slot >= len(coils):
            channels.append(np.full(rr.shape, 3.0, dtype=np.float64))
            continue
        coil = coils[slot]
        qx = np.abs(rr - coil.r_center) - 0.5 * coil.width
        qz = np.abs(zz - (14.0 + coil.z_clearance + 0.5 * coil.height)) - 0.5 * coil.height
        outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2)
        inside = np.minimum(np.maximum(qx, qz), 0.0)
        channels.append(np.clip((outside + inside) / 10.0, -1.0, 3.0))
    return np.stack(channels, axis=0).reshape(-1)


def _wafer_profile(fields_path: Path, structure_path: Path) -> np.ndarray:
    with np.load(fields_path, allow_pickle=False) as fields, np.load(structure_path, allow_pickle=False) as structure:
        ni = np.asarray(fields["ni"], dtype=np.float64)
        te = np.asarray(fields["Te"], dtype=np.float64)
        mask = np.asarray(structure["mask_plasma"], dtype=bool)
        radius = np.asarray(structure["r_coords"], dtype=np.float64)
    first = np.asarray(
        [np.flatnonzero(mask[:, col])[0] if np.any(mask[:, col]) else -1 for col in range(mask.shape[1])]
    )
    global_first = int(np.min(first[first >= 0]))
    columns = first > global_first
    surface_rows = np.unique(first[columns])
    if surface_rows.size != 1:
        raise ValueError(f"wafer surface rows are ambiguous: {surface_rows.tolist()}")
    row0 = int(surface_rows[0])
    selector = np.zeros_like(mask)
    selector[row0 : row0 + 10, columns] = mask[row0 : row0 + 10, columns]
    flux = np.maximum(ni, 1.0e8) * np.sqrt(np.maximum(te, 0.05) * E_CHARGE / ARGON_ION_MASS)
    counts = np.sum(selector[:, columns], axis=0)
    column_values = np.sum(np.where(selector, flux, 0.0), axis=0)[columns] / np.maximum(counts, 1)
    selected_radius = radius[columns]
    edges = np.sqrt(np.linspace(float(selected_radius.min()) ** 2, float(selected_radius.max()) ** 2, 21))
    indices = np.clip(np.digitize(selected_radius, edges[1:-1]), 0, 19)
    profile = np.empty(20, dtype=np.float64)
    for index in range(20):
        choose = indices == index
        weights = selected_radius[choose]
        profile[index] = np.sum(weights * column_values[choose]) / np.sum(weights)
    return profile


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(train, axis=0)
    scale = np.std(train, axis=0)
    scale = np.where(scale > 1.0e-8, scale, 1.0)
    return (train - mean) / scale, (test - mean) / scale


def _ridge_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, penalty: float) -> np.ndarray:
    x_train, x_test = _standardize(train_x, test_x)
    design = np.column_stack((np.ones(x_train.shape[0]), x_train))
    test_design = np.column_stack((np.ones(x_test.shape[0]), x_test))
    gram = design @ design.T + float(penalty) * np.eye(design.shape[0])
    dual = np.linalg.solve(gram, train_y)
    return test_design @ design.T @ dual


def _pca_features(train: np.ndarray, test: np.ndarray, components: int = 8) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(train, axis=0)
    centered = train - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[: min(components, vt.shape[0])]
    return centered @ basis.T, (test - mean) @ basis.T


def _interaction_score(coils: tuple[Coil, ...]) -> float:
    radial = np.asarray([item.r_center for item in coils])
    clearance = np.asarray([item.z_clearance for item in coils])
    width = np.asarray([item.width for item in coils])
    height = np.asarray([item.height for item in coils])
    gaps = np.diff(radial) - 0.5 * (width[:-1] + width[1:])
    return float(np.std(clearance) + np.std(width) + np.std(height) + 0.25 * np.std(gaps))


def _select_for_count(
    *,
    n: int,
    train_coils: list[tuple[Coil, ...]],
    train_profiles: np.ndarray,
    candidate_count: int,
) -> tuple[list[tuple[Coil, ...]], list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(44000 + n)
    candidates = [_random_feasible_coils(rng, n) for _ in range(candidate_count)]
    train_vector = np.stack([_geometry_vector(item) for item in train_coils])
    candidate_vector = np.stack([_geometry_vector(item) for item in candidates])
    train_sdf = np.stack([_coarse_sdf(item) for item in train_coils])
    candidate_sdf = np.stack([_coarse_sdf(item) for item in candidates])
    train_sdf_pca, candidate_sdf_pca = _pca_features(train_sdf, candidate_sdf, components=8)
    vector_prediction = _ridge_predict(train_vector, np.log(np.maximum(train_profiles, 1.0)), candidate_vector, 0.5)
    sdf_prediction = _ridge_predict(train_sdf_pca, np.log(np.maximum(train_profiles, 1.0)), candidate_sdf_pca, 0.25)
    vector_profile = np.exp(np.clip(vector_prediction, -100.0, 100.0))
    sdf_profile = np.exp(np.clip(sdf_prediction, -100.0, 100.0))
    disagreement = np.linalg.norm(vector_profile - sdf_profile, axis=1) / np.maximum(
        np.linalg.norm(0.5 * (vector_profile + sdf_profile), axis=1), 1.0e-30
    )
    train_scaled, candidate_scaled = _standardize(train_sdf_pca, candidate_sdf_pca)
    coverage = np.asarray(
        [np.min(np.linalg.norm(train_scaled - value, axis=1)) for value in candidate_scaled], dtype=np.float64
    )
    interaction = np.asarray([_interaction_score(item) for item in candidates], dtype=np.float64)
    selected_indices: list[int] = []
    reasons: list[str] = []
    for _ in range(2):
        score = coverage.copy()
        if selected_indices:
            separation = np.asarray(
                [
                    min(np.linalg.norm(candidate_scaled[i] - candidate_scaled[j]) for j in selected_indices)
                    for i in range(candidate_count)
                ]
            )
            score *= np.maximum(separation, 1.0e-8)
        score[selected_indices] = -np.inf
        selected_indices.append(int(np.argmax(score)))
        reasons.append("sdf_maximin")
    masked = disagreement.copy()
    masked[selected_indices] = -np.inf
    selected_indices.append(int(np.argmax(masked)))
    reasons.append("dimension_sdf_disagreement")
    normalized_coverage = coverage / max(float(np.max(coverage)), 1.0e-12)
    normalized_interaction = interaction / max(float(np.max(interaction)), 1.0e-12)
    joint = normalized_coverage + normalized_interaction
    joint[selected_indices] = -np.inf
    selected_indices.append(int(np.argmax(joint)))
    reasons.append("coupled_interaction")
    rows = [
        {
            "coil_count": n,
            "candidate_index": index,
            "selection_rank": rank + 1,
            "selection_reason": reasons[rank],
            "sdf_coverage_distance": coverage[index],
            "dimension_sdf_profile_disagreement": disagreement[index],
            "interaction_score": interaction[index],
        }
        for rank, index in enumerate(selected_indices)
    ]
    rank_by_index = {index: rank + 1 for rank, index in enumerate(selected_indices)}
    reason_by_index = {index: reasons[rank] for rank, index in enumerate(selected_indices)}
    audit_rows = [
        {
            "coil_count": n,
            "candidate_index": index,
            "selected": int(index in rank_by_index),
            "selection_rank": rank_by_index.get(index, ""),
            "selection_reason": reason_by_index.get(index, "lower_acquisition_score"),
            "sdf_coverage_distance": coverage[index],
            "dimension_sdf_profile_disagreement": disagreement[index],
            "interaction_score": interaction[index],
            "geometry_vector_json": json.dumps(_geometry_vector(candidate).tolist()),
        }
        for index, candidate in enumerate(candidates)
    ]
    return [candidates[index] for index in selected_indices], rows, audit_rows


def select(*, raw_root: Path, compact_root: Path, design_root: Path, candidate_count: int) -> dict[str, Any]:
    raw_root = raw_root.resolve()
    compact_root = compact_root.resolve()
    design_root = design_root.resolve()
    manifest = _read_csv(raw_root / "learning_manifest.csv")
    index = _read_csv(compact_root / "index.csv")
    index_by_id = {row["case_id"]: row for row in index}
    layouts = _read_csv(design_root / "design_manifest.csv")
    layout_by_id = {row["layout_id"]: row for row in layouts}
    selected_by_n: dict[int, list[tuple[Coil, ...]]] = {}
    score_rows: list[dict[str, Any]] = []
    candidate_audit_rows: list[dict[str, Any]] = []
    for n in range(2, 7):
        rows = [
            row
            for row in manifest
            if row["stage"] == "G1"
            and row["operation_id"] == "center"
            and int(float(row["nncoil"])) == n
        ]
        if len(rows) != 12:
            raise ValueError(f"G1 center rows for N={n}: got {len(rows)}, expected 12")
        train_coils = [_coils_from_layout(raw_root / row["path_structure_coil_layout"]) for row in rows]
        train_profiles = np.stack(
            [
                _wafer_profile(
                    compact_root / index_by_id[row["case_id"]]["fields_npz"],
                    compact_root / index_by_id[row["case_id"]]["structure_npz"],
                )
                for row in rows
            ]
        )
        chosen, scores, candidate_rows = _select_for_count(
            n=n,
            train_coils=train_coils,
            train_profiles=train_profiles,
            candidate_count=candidate_count,
        )
        selected_by_n[n] = chosen
        score_rows.extend(scores)
        candidate_audit_rows.extend(candidate_rows)

    acquisition_dir = design_root / "acquisition"
    acquisition_dir.mkdir(parents=True, exist_ok=True)
    if not (acquisition_dir / "design_manifest_pre_acquisition.csv").exists():
        shutil.copy2(design_root / "design_manifest.csv", acquisition_dir / "design_manifest_pre_acquisition.csv")
        shutil.copy2(design_root / "cases.csv", acquisition_dir / "cases_pre_acquisition.csv")
    cases = _read_csv(design_root / "cases.csv")
    for n in range(2, 7):
        adaptive_rows = sorted(
            [row for row in layouts if row["stage"] == "G2" and int(float(row["coil_count"])) == n],
            key=lambda row: row["layout_id"],
        )
        if len(adaptive_rows) != 4:
            raise ValueError(f"adaptive layout rows for N={n}: {len(adaptive_rows)}")
        score_for_n = [row for row in score_rows if int(row["coil_count"]) == n]
        for layout_row, coils, score in zip(adaptive_rows, selected_by_n[n], score_for_n, strict=True):
            layout_id = layout_row["layout_id"]
            layout = Layout(
                layout_id=layout_id,
                design_family_id=layout_row["design_family_id"],
                split="train",
                stage="G2",
                kind=str(score["selection_reason"]),
                anchor_layout_id=layout_row["anchor_layout_id"],
                coils=coils,
                selection_method="G1_only_sdf_coverage_dimension_sdf_disagreement_v1",
            )
            projection = _legacy_projection(layout)
            layout_row.update(
                {
                    "layout_kind": layout.kind,
                    "selection_method": layout.selection_method,
                    **{key: str(value) for key, value in projection.items()},
                }
            )
            layout_path = design_root / layout_row["layout_csv"]
            _write_csv(layout_path, _layout_rows(layout, layout_id), LAYOUT_FIELDS)
            for case in cases:
                if case["layout_id"] != layout_id:
                    continue
                case.update(
                    {
                        "layout_kind": layout.kind,
                        "selection_method": layout.selection_method,
                        **{key: str(value) for key, value in projection.items()},
                    }
                )
                _write_csv(
                    design_root / case["coil_layout_csv"],
                    _layout_rows(layout, case["case_id"]),
                    LAYOUT_FIELDS,
                )
                score["layout_id"] = layout_id
    _write_csv(design_root / "design_manifest.csv", layouts, list(layouts[0]))
    _write_csv(design_root / "cases.csv", cases, list(cases[0]))
    selected_cases = [row for row in cases if row["stage"] == "G2"]
    _write_csv(design_root / "cases_g2_adaptive_selected.csv", selected_cases, list(cases[0]))
    _write_csv(acquisition_dir / "selected_layout_scores.csv", score_rows, list(score_rows[0]))
    _write_csv(
        acquisition_dir / "candidate_acquisition_scores.csv",
        candidate_audit_rows,
        list(candidate_audit_rows[0]),
    )
    summary = {
        "schema": "icp_v43_G1_only_adaptive_acquisition_v1",
        "candidate_count_per_coil_count": candidate_count,
        "candidate_seed_rule": "numpy default_rng(44000 + coil_count)",
        "selected_layout_count": 20,
        "selected_case_count": 100,
        "training_source_case_count": 60,
        "training_source_policy": "G1 center operation only; no validation/test access",
        "design_manifest_sha256": _sha256(design_root / "design_manifest.csv"),
        "cases_sha256": _sha256(design_root / "cases.csv"),
    }
    (acquisition_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--compact-root", type=Path, required=True)
    parser.add_argument("--design-root", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=600)
    args = parser.parse_args()
    summary = select(
        raw_root=args.raw_root,
        compact_root=args.compact_root,
        design_root=args.design_root,
        candidate_count=int(args.candidate_count),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
