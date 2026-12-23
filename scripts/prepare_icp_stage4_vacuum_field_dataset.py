#!/usr/bin/env python3
"""Add deterministic axisymmetric vacuum-field features to an ICP dataset."""

from __future__ import annotations

import sys

import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.icp_stage4.axisymmetric_vacuum_field import coil_layout_vacuum_field


VACUUM_KEYS = ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV has no rows: {path}")
    return rows


def _clone_non_structure_files(src_root: Path, dst_root: Path) -> tuple[int, int]:
    linked = 0
    copied = 0
    for src in src_root.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(src_root)
        if rel.parts and rel.parts[0] == "structure_features":
            continue
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if rel.parts and rel.parts[0] == "fields":
            try:
                os.link(src, dst)
                linked += 1
                continue
            except OSError:
                pass
        shutil.copy2(src, dst)
        copied += 1
    return linked, copied


def _active_coils(path: Path) -> list[dict[str, float]]:
    rows = _read_csv(path)
    required = {"active", "r_center", "z_center", "width", "height"}
    missing = sorted(required - set(rows[0]))
    if missing:
        raise ValueError(f"coil layout missing columns {missing}: {path}")
    coils: list[dict[str, float]] = []
    for row in rows:
        if int(float(row.get("active", 0) or 0)) != 1:
            continue
        coils.append({key: float(row[key]) for key in required})
    if not coils:
        raise ValueError(f"coil layout has no active coils: {path}")
    return coils


def prepare_vacuum_field_dataset(
    *,
    src_root: Path,
    dst_root: Path,
    coil_layout_root: Path,
    length_unit_to_m: float = 1.0e-2,
    quadrature_order: int = 1,
) -> dict[str, Any]:
    src_root = src_root.resolve()
    dst_root = dst_root.resolve()
    coil_layout_root = coil_layout_root.resolve()
    if src_root == dst_root:
        raise ValueError("source and destination dataset roots must differ")
    rows = _read_csv(src_root / "index.csv")
    required = {"case_id", "base_case_id", "structure_npz"}
    missing = sorted(required - set(rows[0]))
    if missing:
        raise ValueError(f"dataset index missing columns {missing}")
    if dst_root.exists() and any(dst_root.iterdir()):
        raise FileExistsError(f"destination must be absent or empty: {dst_root}")
    dst_root.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    linked, copied = _clone_non_structure_files(src_root, dst_root)
    out_structure = dst_root / "structure_features"
    out_structure.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict[str, np.ndarray]] = {}
    ranges = {name: [float("inf"), float("-inf")] for name in VACUUM_KEYS}

    for row_idx, row in enumerate(rows, start=1):
        case_id = str(row["case_id"])
        group_id = str(row["base_case_id"])
        rel = Path(str(row["structure_npz"]))
        with np.load(src_root / rel, allow_pickle=False) as data:
            payload = {str(key): np.asarray(data[key]) for key in data.files}
        if "r_coords" not in payload or "z_coords" not in payload:
            raise ValueError(f"structure NPZ lacks r_coords/z_coords: {src_root / rel}")
        if group_id not in cache:
            cache[group_id] = coil_layout_vacuum_field(
                r_coords=payload["r_coords"],
                z_coords=payload["z_coords"],
                coils=_active_coils(coil_layout_root / f"{case_id}__coil_layout.csv"),
                length_unit_to_m=float(length_unit_to_m),
                quadrature_order=int(quadrature_order),
            )
        for name, values in cache[group_id].items():
            payload[name] = np.asarray(values, dtype=np.float32)
            ranges[name][0] = min(ranges[name][0], float(np.min(values)))
            ranges[name][1] = max(ranges[name][1], float(np.max(values)))
        target = dst_root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **payload)
        if row_idx % 60 == 0 or row_idx == len(rows):
            print(f"prepared {row_idx}/{len(rows)} structure packs", flush=True)

    summary_path = dst_root / "conversion_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.update(
        {
            "dataset_root": str(dst_root),
            "prepared_from_dataset": str(src_root),
            "vacuum_field_profile": "icp_vacuum_field_v1",
            "vacuum_field_method": (
                "axisymmetric_circular_loop_green_function_centerline"
                if int(quadrature_order) == 1
                else "axisymmetric_circular_loop_green_function_3x3_cross_section"
            ),
            "vacuum_field_quadrature_order": int(quadrature_order),
            "vacuum_field_unit_current": True,
            "vacuum_field_length_unit_to_m": float(length_unit_to_m),
            "vacuum_field_structure_groups": int(len(cache)),
            "vacuum_field_ranges": {
                name: {"min": float(bounds[0]), "max": float(bounds[1])}
                for name, bounds in ranges.items()
            },
            "field_files_hardlinked": int(linked),
            "nonfield_files_copied": int(copied),
            "preparation_seconds": float(time.perf_counter() - started),
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src-root",
        default="data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1",
    )
    parser.add_argument(
        "--dst-root",
        default="data/outputs_icp_stage4_enriched_360_csv_npz_vacuum_field_v1",
    )
    parser.add_argument(
        "--coil-layout-root",
        default="data/outputs_icp_stage4_enriched_360/structure/coil_layout",
    )
    parser.add_argument("--length-unit-to-m", type=float, default=1.0e-2)
    parser.add_argument("--quadrature-order", type=int, choices=(1, 3), default=1)
    args = parser.parse_args()
    summary = prepare_vacuum_field_dataset(
        src_root=Path(args.src_root),
        dst_root=Path(args.dst_root),
        coil_layout_root=Path(args.coil_layout_root),
        length_unit_to_m=float(args.length_unit_to_m),
        quadrature_order=int(args.quadrature_order),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
