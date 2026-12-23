#!/usr/bin/env python
"""Collect successful v43 COMSOL cases and build inspectable QA manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from geometry_adapter import read_layout, validate_minimum_gap_fraction, verify_exported_corners
from warmstart_runner import EXPORTS


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DESIGN_ROOT = ROOT / "data/designs/icp_v43_structure_600"
DEFAULT_OUTPUT_ROOT = ROOT / "data/outputs_icp_v43_structure_600"
EXPECTED_ROWS = 440 * 600


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows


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


def _paths(output_root: Path, case_id: str) -> dict[str, str]:
    result = {
        f"path_data_{key}": f"fields/{case_id}__{stem}.csv"
        for key, (_, stem, _) in EXPORTS.items()
    }
    result["path_structure_geometry"] = f"structure/geometry/{case_id}.mphtxt"
    result["path_structure_coil_layout"] = f"structure/coil_layout/{case_id}__coil_layout.csv"
    result["path_masks_domain_masks"] = f"masks/{case_id}__domain_masks.csv"
    return result


def _load_density(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.loadtxt(path, delimiter=",", comments="%", usecols=(0, 1, 2), dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"unexpected scalar export shape {raw.shape}: {path}")
    return raw[:, 0], raw[:, 1], raw[:, 2]


def _load_coordinates(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.loadtxt(path, delimiter=",", comments="%", usecols=(0, 1), dtype=np.float64)
    return raw[:, 0], raw[:, 1]


def _valid_magnetic(path: Path) -> np.ndarray:
    raw = np.genfromtxt(
        path,
        delimiter=",",
        comments="%",
        usecols=(2, 3, 4),
        dtype=str,
        encoding="utf-8",
    )
    if raw.ndim == 1:
        raw = raw.reshape(-1, 3)
    lowered = np.char.lower(np.char.strip(raw))
    return np.any((lowered != "") & (lowered != "nan") & (lowered != "+nan") & (lowered != "-nan"), axis=1)


def _make_mask(
    *, output_root: Path, case_id: str, layout_path: Path, minimum_gap_fraction: float = 0.5,
) -> tuple[Path, dict[str, Any]]:
    ne_path = output_root / "fields" / f"{case_id}__electron_density.csv"
    b_path = output_root / "fields" / f"{case_id}__magnetic_field.csv"
    r, z, ne = _load_density(ne_path)
    br, bz = _load_coordinates(b_path)
    if r.shape[0] != EXPECTED_ROWS or br.shape[0] != EXPECTED_ROWS:
        raise ValueError(f"row count mismatch case={case_id}: ne={r.shape[0]} B={br.shape[0]}")
    if not (np.array_equal(r, br) and np.array_equal(z, bz)):
        raise ValueError(f"coordinate mismatch between ne and B: {case_id}")
    valid_b = _valid_magnetic(b_path)
    plasma = np.isfinite(ne)
    valid = valid_b | plasma
    coil_mask = np.zeros(r.shape, dtype=bool)
    coils = read_layout(layout_path, minimum_gap_fraction=minimum_gap_fraction)
    for coil in coils:
        coil_mask |= (
            (r >= coil.r_center_cm - 0.5 * coil.width_cm - 1.0e-12)
            & (r <= coil.r_center_cm + 0.5 * coil.width_cm + 1.0e-12)
            & (z >= coil.z_center_cm - 0.5 * coil.height_cm - 1.0e-12)
            & (z <= coil.z_center_cm + 0.5 * coil.height_cm + 1.0e-12)
        )
    matrix = np.column_stack(
        (
            r,
            z,
            valid.astype(np.uint8),
            plasma.astype(np.uint8),
            coil_mask.astype(np.uint8),
            (~valid).astype(np.uint8),
        )
    )
    path = output_root / "masks" / f"{case_id}__domain_masks.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        path,
        matrix,
        delimiter=",",
        fmt=("%.15g", "%.15g", "%d", "%d", "%d", "%d"),
        header="r,z,valid_field_mask,plasma_mask,coil_mask,outside_mask",
        comments="",
    )
    unique_r = np.unique(r)
    unique_z = np.unique(z)
    if unique_r.size * unique_z.size != r.size:
        raise ValueError(f"incomplete rectangular grid: {case_id}")
    finite_ne = ne[plasma]
    return path, {
        "row_count": int(r.size),
        "grid_r": int(unique_r.size),
        "grid_z": int(unique_z.size),
        "plasma_cells": int(np.sum(plasma)),
        "valid_field_cells": int(np.sum(valid)),
        "coil_cells": int(np.sum(coil_mask)),
        "ne_mean": float(np.mean(finite_ne)),
        "ne_rms": float(np.sqrt(np.mean(finite_ne * finite_ne))),
        "ne_max": float(np.max(finite_ne)),
        "coordinate_sha256": hashlib.sha256(np.column_stack((r, z)).astype(np.float64).tobytes()).hexdigest(),
    }


def _row_count(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip() and not line.startswith("%"):
                count += 1
    return count


def _branch_audit(output_root: Path, case_id: str) -> dict[str, Any]:
    result: dict[str, Any] = {"available": False, "passed": None}
    repeat_root = output_root / "audit" / "cold_repeat"
    main_paths = {
        name: output_root / "fields" / f"{case_id}__{name}.csv"
        for name in ("electron_density", "ion_density", "electron_temperature")
    }
    repeat_paths = {name: repeat_root / f"{case_id}__{name}.csv" for name in main_paths}
    if not all(path.is_file() for path in repeat_paths.values()):
        return result
    metrics: dict[str, float] = {}
    for name in main_paths:
        main = np.loadtxt(main_paths[name], delimiter=",", comments="%", usecols=(2,), dtype=np.float64)
        repeat = np.loadtxt(repeat_paths[name], delimiter=",", comments="%", usecols=(2,), dtype=np.float64)
        valid = np.isfinite(main) & np.isfinite(repeat)
        denominator = max(float(np.linalg.norm(main[valid])), 1.0e-30)
        metrics[f"{name}_relative_l2"] = float(np.linalg.norm(main[valid] - repeat[valid]) / denominator)
    result.update(
        {
            "available": True,
            "metrics": metrics,
            "passed": all(value <= 1.0e-6 for value in metrics.values()),
            "threshold": 1.0e-6,
            "comparison": "independent cold repeat on identical case",
        }
    )
    return result


def collect(
    *, design_root: Path, output_root: Path, cases_file: Path, minimum_gap_fraction: float = 0.5,
) -> dict[str, Any]:
    minimum_gap_fraction = validate_minimum_gap_fraction(minimum_gap_fraction)
    design_root = design_root.resolve()
    output_root = output_root.resolve()
    requested = _read_csv(cases_file.resolve())
    requested_by_id = {row["case_id"]: row for row in requested}
    conditions = _read_csv(output_root / "conditions.csv")
    latest = {row["case_id"]: row for row in conditions}
    qa_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    critical_failures: list[dict[str, str]] = []
    export_index_rows: list[dict[str, str]] = []
    branch_rows: list[dict[str, Any]] = []
    for index, case in enumerate(requested, start=1):
        case_id = case["case_id"]
        condition = latest.get(case_id)
        if not condition or condition.get("status") != "success":
            critical_failures.append({"case_id": case_id, "failure": "missing_success_condition"})
            continue
        layout_source = design_root / case["coil_layout_csv"]
        layout_target = output_root / "structure" / "coil_layout" / f"{case_id}__coil_layout.csv"
        layout_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(layout_source, layout_target)
        case_paths = _paths(output_root, case_id)
        missing = [relative for relative in case_paths.values() if not (output_root / relative).is_file() and "domain_masks" not in relative]
        if missing:
            critical_failures.append({"case_id": case_id, "failure": f"missing_artifacts:{missing}"})
            continue
        geometry_path = output_root / case_paths["path_structure_geometry"]
        coils = read_layout(layout_target, minimum_gap_fraction=minimum_gap_fraction)
        corner = verify_exported_corners(geometry_path, coils)
        if not corner["passed"]:
            critical_failures.append({"case_id": case_id, "failure": "geometry_corner_mismatch"})
            continue
        row_counts = {
            key: _row_count(output_root / f"fields/{case_id}__{stem}.csv")
            for key, (_, stem, _) in EXPORTS.items()
        }
        if set(row_counts.values()) != {EXPECTED_ROWS}:
            critical_failures.append({"case_id": case_id, "failure": f"field_row_counts:{row_counts}"})
            continue
        mask_path, mask_qa = _make_mask(
            output_root=output_root, case_id=case_id, layout_path=layout_target,
            minimum_gap_fraction=minimum_gap_fraction,
        )
        branch = _branch_audit(output_root, case_id)
        branch_rows.append(
            {
                "case_id": case_id,
                "available": branch["available"],
                "passed": branch["passed"],
                "metrics_json": json.dumps(branch.get("metrics", {}), sort_keys=True),
                "comparison": branch.get("comparison", ""),
            }
        )
        qa_rows.append(
            {
                "case_id": case_id,
                "status": "accepted",
                "coil_count": len(coils),
                "selection_count": len(json.loads(condition["geometry_domains"])),
                "row_count": mask_qa["row_count"],
                "grid_r": mask_qa["grid_r"],
                "grid_z": mask_qa["grid_z"],
                "coordinate_sha256": mask_qa["coordinate_sha256"],
                "plasma_cells": mask_qa["plasma_cells"],
                "valid_field_cells": mask_qa["valid_field_cells"],
                "coil_cells": mask_qa["coil_cells"],
                "ne_mean": mask_qa["ne_mean"],
                "ne_rms": mask_qa["ne_rms"],
                "ne_max": mask_qa["ne_max"],
                "geometry_corner_pass": corner["passed"],
                "branch_audit_available": branch["available"],
                "branch_audit_pass": branch["passed"],
            }
        )
        manifest = dict(case)
        manifest.update(
            {
                "case_group_id": case["design_family_id"],
                **case_paths,
                "condition_status": condition["status"],
                "initial_mode": condition["initial_mode"],
                "solve_elapsed_s": condition["solve_elapsed_s"],
                "dataset_status": "accepted",
            }
        )
        manifest_rows.append(manifest)
        for output_key, relative in case_paths.items():
            path = output_root / relative
            export_index_rows.append(
                {
                    "case_id": case_id,
                    "output_key": output_key,
                    "relative_path": relative,
                    "size_bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
        if index % 5 == 0 or index == len(requested):
            print(f"collected {index}/{len(requested)} requested cases", flush=True)

    manifest_fields = list(manifest_rows[0]) if manifest_rows else list(requested[0])
    _write_csv(output_root / "dataset_manifest.csv", manifest_rows, manifest_fields)
    _write_csv(output_root / "learning_manifest.csv", manifest_rows, manifest_fields)
    with (output_root / "dataset_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    _write_csv(output_root / "export_file_index.csv", export_index_rows, list(export_index_rows[0]) if export_index_rows else ["case_id"])
    _write_csv(output_root / "qa" / "case_quality.csv", qa_rows, list(qa_rows[0]) if qa_rows else ["case_id"])
    _write_csv(output_root / "convergence_audit.csv", branch_rows, list(branch_rows[0]) if branch_rows else ["case_id"])
    _write_csv(output_root / "qa" / "critical_failures.csv", critical_failures, ["case_id", "failure"])

    family_splits: dict[str, set[str]] = defaultdict(set)
    for row in _read_csv(design_root / "design_manifest.csv"):
        family_splits[row["design_family_id"]].add(row["split"])
    family_leaks = {key: sorted(value) for key, value in family_splits.items() if len(value) > 1}
    operation_counts = Counter(row["operation_id"] for row in manifest_rows)
    coordinate_signatures = Counter(row["coordinate_sha256"] for row in qa_rows)
    branch_failures = [row["case_id"] for row in branch_rows if row["available"] and not row["passed"]]
    requested_complete = len(manifest_rows) == len(requested)
    is_gate0 = len(requested) == 25 and {row["stage"] for row in requested} == {"G1"}
    gate0_pass = bool(
        is_gate0
        and requested_complete
        and not critical_failures
        and not family_leaks
        and len(coordinate_signatures) == 1
        and not branch_failures
    )
    summary = {
        "schema": "icp_v43_dataset_quality_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "requested_case_count": len(requested),
        "minimum_gap_fraction": minimum_gap_fraction,
        "accepted_case_count": len(manifest_rows),
        "critical_failure_count": len(critical_failures),
        "critical_failures": critical_failures,
        "requested_complete": requested_complete,
        "gate0_detected": is_gate0,
        "gate0_pass": gate0_pass,
        "family_split_leaks": family_leaks,
        "coordinate_signature_count": len(coordinate_signatures),
        "operation_counts": dict(operation_counts),
        "branch_audit_available_count": sum(bool(row["available"]) for row in branch_rows),
        "branch_audit_failure_case_ids": branch_failures,
        "expected_grid": [440, 600],
        "expected_rows": EXPECTED_ROWS,
        "raw_size_bytes": sum(path.stat().st_size for path in output_root.rglob("*") if path.is_file()),
        "trust_status": "accepted" if requested_complete and not critical_failures else "incomplete_or_quarantined",
    }
    (output_root / "qa" / "quality_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    markdown = [
        "# ICP v43 dataset quality report",
        "",
        f"- Requested cases: {len(requested)}",
        f"- Accepted cases: {len(manifest_rows)}",
        f"- Critical failures: {len(critical_failures)}",
        f"- Coordinate signatures: {len(coordinate_signatures)}",
        f"- Branch audits: {summary['branch_audit_available_count']} available; {len(branch_failures)} failed",
        f"- Gate 0 pass: {gate0_pass}",
        f"- Trust status: {summary['trust_status']}",
        "",
        "Only `learning_manifest.csv` is an approved training entry point. Failed or missing cases remain visible in `conditions.csv` and `qa/critical_failures.csv`.",
    ]
    (output_root / "qa" / "QUALITY_REPORT.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design-root", type=Path, default=DEFAULT_DESIGN_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--cases-file", type=Path)
    parser.add_argument("--minimum-gap-fraction", type=float, default=0.5)
    args = parser.parse_args()
    cases_file = args.cases_file or (args.design_root / "cases_gate0.csv")
    summary = collect(
        design_root=args.design_root,
        output_root=args.output_root,
        cases_file=cases_file,
        minimum_gap_fraction=args.minimum_gap_fraction,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["critical_failure_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

