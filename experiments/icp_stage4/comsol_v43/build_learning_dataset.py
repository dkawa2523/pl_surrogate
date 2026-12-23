#!/usr/bin/env python
"""Build the compact v43 SDF/full-vector/EM learning dataset.

The established causal-EM converter is reused for field/grid handling.  This
isolated adapter then adds Br/Bz, the exact padded per-coil vector, union SDF,
and deterministic unit-current vacuum-field channels from the same explicit
coil table used by COMSOL.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from convert_outputs_icp_stage4_enriched_to_csv_npz_core4 import _load_domain_mask  # noqa: E402
from convert_outputs_icp_stage4_enriched_to_multifield_structure_npz import (  # noqa: E402
    _field_to_grid,
    _read_components,
    convert,
)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.icp_stage4.axisymmetric_vacuum_field import coil_layout_vacuum_field  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _replace_npz(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, path)


def _layout_payload(path: Path, *, r_coords: np.ndarray, z_coords: np.ndarray) -> dict[str, np.ndarray]:
    rows = _read_csv(path)
    active_rows = [row for row in rows if int(float(row.get("active", 0) or 0)) == 1]
    active = np.zeros(6, dtype=np.float32)
    radial = np.zeros(6, dtype=np.float32)
    axial = np.zeros(6, dtype=np.float32)
    widths = np.zeros(6, dtype=np.float32)
    heights = np.zeros(6, dtype=np.float32)
    for row in active_rows:
        index = int(float(row["coil_index"])) - 1
        active[index] = 1.0
        radial[index] = float(row["r_center"])
        axial[index] = float(row["z_center"])
        widths[index] = float(row["width"])
        heights[index] = float(row["height"])
    vacuum = coil_layout_vacuum_field(
        r_coords=np.asarray(r_coords, dtype=np.float32),
        z_coords=np.asarray(z_coords, dtype=np.float32),
        coils=active_rows,
        quadrature_order=3,
    )
    vector = np.stack((active, radial, axial, widths, heights), axis=1).reshape(-1).astype(np.float32)
    return {
        "coil_active": active,
        "coil_r_center_cm": radial,
        "coil_z_center_cm": axial,
        "coil_width_cm": widths,
        "coil_height_cm": heights,
        "coil_vector_6x5": vector,
        **vacuum,
    }


def build(
    *, src_root: Path, dst_root: Path, overwrite: bool,
    preserve_target_values: bool = False,
) -> dict[str, Any]:
    src_root = src_root.resolve()
    dst_root = dst_root.resolve()
    summary = convert(
        src_root=src_root,
        dst_root=dst_root,
        fill_value=0.0,
        smoke_groups=6,
        limit_cases=0,
        complex_mode="magnitude",
        target_profile="causal_em_v1",
        pabs_manifest_column="",
        pabs_usecol=2,
        derive_pabs_from_phasors=True,
        preserve_target_values=preserve_target_values,
        overwrite=overwrite,
    )
    manifest = _read_csv(src_root / "learning_manifest.csv")
    manifest_by_id = {row["case_id"]: row for row in manifest}
    index = _read_csv(dst_root / "index.csv")
    metadata_rows: list[dict[str, Any]] = []
    last_layout_id = ""
    last_layout_payload: dict[str, np.ndarray] | None = None
    for position, index_row in enumerate(index, start=1):
        case_id = index_row["case_id"]
        row = manifest_by_id[case_id]
        mask_info = _load_domain_mask(src_root / row["path_masks_domain_masks"])
        magnetic = _read_components(
            src_root / row["path_data_magnetic_field"],
            [2, 4],
            complex_mode="magnitude",
        )
        field_path = dst_root / index_row["fields_npz"]
        with np.load(field_path, allow_pickle=False) as pack:
            field_payload = {key: np.asarray(pack[key]) for key in pack.files}
        for name, column in (("Br_mag", 2), ("Bz_mag", 4)):
            grid, valid = _field_to_grid(
                magnetic[column],
                mask_info=mask_info,
                scope="valid_field",
                fill_value=0.0,
                floor=None,
            )
            field_payload[name] = grid.astype(np.float32)
            field_payload[f"valid_{name}"] = valid.astype(np.uint8)
        _replace_npz(field_path, field_payload)

        structure_path = dst_root / index_row["structure_npz"]
        with np.load(structure_path, allow_pickle=False) as pack:
            structure_payload = {key: np.asarray(pack[key]) for key in pack.files}
        sdf_keys = sorted(key for key in structure_payload if key.startswith("sdf_coil_"))
        if sdf_keys:
            structure_payload["union_sdf"] = np.min(
                np.stack([structure_payload[key] for key in sdf_keys], axis=0), axis=0
            ).astype(np.float32)
        layout_id = row["layout_id"]
        if last_layout_payload is None or last_layout_id != layout_id:
            last_layout_payload = _layout_payload(
                src_root / row["path_structure_coil_layout"],
                r_coords=np.asarray(mask_info["r_coords"], dtype=np.float32),
                z_coords=np.asarray(mask_info["z_coords"], dtype=np.float32),
            )
            last_layout_id = layout_id
        structure_payload.update(last_layout_payload)
        _replace_npz(structure_path, structure_payload)
        metadata_rows.append(
            {
                "case_id": case_id,
                "layout_id": layout_id,
                "design_family_id": row["design_family_id"],
                "split": row["split"],
                "stage": row["stage"],
                "layout_kind": row["layout_kind"],
                "operation_id": row["operation_id"],
                "legacy_dimension_representable": row["legacy_dimension_representable"],
                "coil_layout_csv": row["path_structure_coil_layout"],
            }
        )
        if position % 20 == 0 or position == len(index):
            print(f"augmented {position}/{len(index)} cases", flush=True)
    _write_csv(dst_root / "design_metadata.csv", metadata_rows, list(metadata_rows[0]))
    summary.update(
        {
            "dataset_kind": "icp_v43_explicit_geometry_causal_em_v1",
            "additional_targets": ["Br_mag", "Bz_mag"],
            "exact_geometry_channels": [
                "coil_vector_6x5",
                "part_sdf_stack",
                "union_sdf",
                "vacuum_aphi_unit",
                "vacuum_br_unit",
                "vacuum_bz_unit",
                "vacuum_bmag_unit",
            ],
            "design_metadata": "design_metadata.csv",
        }
    )
    (dst_root / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-root", type=Path, required=True)
    parser.add_argument("--dst-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--preserve-target-values", action="store_true",
        help="Keep finite target values without density, temperature or power floors.",
    )
    args = parser.parse_args()
    summary = build(
        src_root=args.src_root, dst_root=args.dst_root, overwrite=bool(args.overwrite),
        preserve_target_values=bool(args.preserve_target_values),
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

