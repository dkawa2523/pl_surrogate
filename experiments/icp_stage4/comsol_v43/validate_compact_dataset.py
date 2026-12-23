"""Deep integrity checks for the compact explicit-geometry v43 dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


FIELD_KEYS = (
    "ne",
    "ni",
    "Te",
    "phi",
    "Aphi_real",
    "Aphi_imag",
    "P_abs",
    "Br_mag",
    "Bz_mag",
)
STRUCTURE_KEYS = (
    "mask_plasma",
    "mask_coil",
    "valid_field_mask",
    "outside_mask",
    "r_coords",
    "z_coords",
    "part_mask_stack",
    "sdf_coil_01",
    "sdf_coil_02",
    "sdf_coil_03",
    "sdf_coil_04",
    "sdf_coil_05",
    "sdf_coil_06",
    "union_sdf",
    "coil_active",
    "coil_r_center_cm",
    "coil_z_center_cm",
    "coil_width_cm",
    "coil_height_cm",
    "coil_vector_6x5",
    "vacuum_aphi_unit",
    "vacuum_br_unit",
    "vacuum_bz_unit",
    "vacuum_bmag_unit",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def coordinate_signature(r: np.ndarray, z: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.asarray(r, dtype=np.float32).tobytes())
    digest.update(np.asarray(z, dtype=np.float32).tobytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--index", default="index.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    index_path = root / args.index
    rows = read_csv(index_path)
    if not rows:
        raise ValueError(f"empty index: {index_path}")
    metadata_path = root / "design_metadata.csv"
    metadata = {row["case_id"]: row for row in read_csv(metadata_path)}
    failures: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    signatures: Counter[str] = Counter()
    split_groups: defaultdict[str, set[str]] = defaultdict(set)
    active_counts: Counter[int] = Counter()

    for position, row in enumerate(rows, start=1):
        case_id = row["case_id"]
        split_group = row.get("split_group") or row.get("base_case_id") or case_id
        split_groups[split_group].add(row["source_split"])
        field_path = root / row["fields_npz"]
        structure_path = root / row["structure_npz"]
        try:
            with np.load(field_path, allow_pickle=False) as pack:
                missing = [key for key in FIELD_KEYS if key not in pack.files]
                if missing:
                    raise ValueError(f"missing field keys: {missing}")
                shapes = {tuple(np.asarray(pack[key]).shape) for key in FIELD_KEYS}
                if shapes != {(440, 600)}:
                    raise ValueError(f"field shapes: {sorted(shapes)}")
                for key in FIELD_KEYS:
                    values = np.asarray(pack[key])
                    if not np.all(np.isfinite(values)):
                        raise ValueError(f"non-finite field: {key}")
                    valid_key = f"valid_{key}"
                    if valid_key not in pack.files:
                        raise ValueError(f"missing validity mask: {valid_key}")
            with np.load(structure_path, allow_pickle=False) as pack:
                missing = [key for key in STRUCTURE_KEYS if key not in pack.files]
                if missing:
                    raise ValueError(f"missing structure keys: {missing}")
                signatures[coordinate_signature(pack["r_coords"], pack["z_coords"])] += 1
                active = np.asarray(pack["coil_active"], dtype=np.float64)
                if active.shape != (6,) or not np.all(np.isin(active, (0.0, 1.0))):
                    raise ValueError("coil_active is not a binary length-6 vector")
                n_active = int(active.sum())
                active_counts[n_active] += 1
                if np.asarray(pack["coil_vector_6x5"]).shape != (30,):
                    raise ValueError("coil_vector_6x5 shape is not (30,)")
                for key in ("part_mask_stack",):
                    if np.asarray(pack[key]).shape != (6, 440, 600):
                        raise ValueError(f"{key} shape mismatch")
                for key in STRUCTURE_KEYS:
                    values = np.asarray(pack[key])
                    if values.dtype.kind in "fc" and not np.all(np.isfinite(values)):
                        raise ValueError(f"non-finite structure channel: {key}")
                sdf = np.stack([np.asarray(pack[f"sdf_coil_{idx:02d}"]) for idx in range(1, 7)])
                if not np.allclose(np.asarray(pack["union_sdf"]), sdf.min(axis=0), atol=1e-6):
                    raise ValueError("union_sdf is inconsistent with per-coil SDF minimum")
                bmag = np.sqrt(
                    np.asarray(pack["vacuum_br_unit"], dtype=np.float64) ** 2
                    + np.asarray(pack["vacuum_bz_unit"], dtype=np.float64) ** 2
                )
                if not np.allclose(np.asarray(pack["vacuum_bmag_unit"]), bmag, rtol=2e-5, atol=1e-12):
                    raise ValueError("vacuum_bmag_unit is inconsistent with Br/Bz")
            if case_id not in metadata:
                raise ValueError("missing design_metadata row")
        except Exception as exc:  # collect all cases before failing the gate
            failures.append({"case_id": case_id, "reason": f"{type(exc).__name__}: {exc}"})
        if position % 50 == 0 or position == len(rows):
            print(f"validated {position}/{len(rows)}", flush=True)

    leaks = {
        group: sorted(splits)
        for group, splits in split_groups.items()
        if len(splits) > 1
    }
    if leaks:
        failures.append({"case_id": "<dataset>", "reason": f"split group leakage: {leaks}"})
    if len(signatures) != 1:
        failures.append(
            {"case_id": "<dataset>", "reason": f"coordinate signature count is {len(signatures)}, expected 1"}
        )
    if len(metadata) != len(rows):
        warnings.append(
            {
                "case_id": "<dataset>",
                "reason": f"design_metadata rows={len(metadata)} index rows={len(rows)}",
            }
        )

    summary = {
        "schema": "icp_v43_compact_quality_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root),
        "index": args.index,
        "case_count": len(rows),
        "split_counts": dict(Counter(row["source_split"] for row in rows)),
        "operation_counts": dict(Counter(row.get("operation_id", "") for row in rows)),
        "active_coil_case_counts": {str(key): value for key, value in sorted(active_counts.items())},
        "coordinate_signature_count": len(signatures),
        "split_group_leakage_count": len(leaks),
        "failure_count": len(failures),
        "failures": failures,
        "warning_count": len(warnings),
        "warnings": warnings,
        "trust_status": "accepted" if not failures else "rejected",
    }
    output = args.output or (root / "compact_quality_summary.json")
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
