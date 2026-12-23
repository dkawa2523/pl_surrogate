#!/usr/bin/env python3
"""One-off converter: outputs_merged_td -> csv_npz dataset contract.

This script is intentionally kept outside the runtime package because this
conversion is not treated as a regular pipeline feature.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np


_TIME_PATTERN = re.compile(r"@\s*t\s*=\s*([0-9eE+.\-]+)")
DEFAULT_COND_COLUMNS: tuple[str, ...] = ("PP0", "Td", "gamma", "PA")
STRUCTURE_INDEX_COLUMNS: tuple[str, ...] = (
    "base_name",
    "structure_output_key",
    "structure_relative_path",
    "structure_npz",
)


def _read_conditions(
    src: Path,
    *,
    cond_columns: list[str],
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    conditions_path = src / "conditions.csv"
    with conditions_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty conditions.csv: {conditions_path}")
    missing_cond_columns = sorted(set(cond_columns) - set(fieldnames))
    if missing_cond_columns:
        raise ValueError(f"conditions.csv missing requested cond_columns: {missing_cond_columns}")
    # PA changes the physical solution while the old PP0/Td/gamma-only index
    # collapses those cases to the same model input.  Fail at conversion time
    # instead of silently creating a one-input/many-output training problem.
    if "PA" in fieldnames and "PA" not in cond_columns:
        raise ValueError(
            "cond_columns omit required condition 'PA'; this would collapse distinct "
            "GEC-CCP cases to the same scalar input"
        )

    conditions: dict[str, dict[str, str]] = {}
    for row in rows:
        case_id = str(row.get("case_id", "")).strip()
        if not case_id:
            raise ValueError("conditions.csv contains an empty case_id")
        if case_id in conditions:
            raise ValueError(f"conditions.csv contains duplicated case_id: {case_id}")
        conditions[case_id] = row

    structure_path = src / "conditions_with_structure.csv"
    if not structure_path.exists():
        return conditions, {}
    with structure_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        structure_fieldnames = set(reader.fieldnames or [])
        structure_rows_raw = list(reader)
    required = {"case_id", "base_name", "structure_output_key", "structure_relative_path"}
    missing = sorted(required - structure_fieldnames)
    if missing:
        raise ValueError(f"conditions_with_structure.csv missing required columns: {missing}")
    structure_rows: dict[str, dict[str, str]] = {}
    for row in structure_rows_raw:
        case_id = str(row.get("case_id", "")).strip()
        if case_id in structure_rows:
            raise ValueError(f"conditions_with_structure.csv contains duplicated case_id: {case_id}")
        if case_id not in conditions:
            raise ValueError(f"conditions_with_structure.csv references unknown case_id: {case_id}")
        base_name = str(row.get("base_name", "")).strip()
        structure_rel = str(row.get("structure_relative_path", "")).strip().replace("\\", "/")
        if not base_name or Path(base_name).name != base_name:
            raise ValueError(f"invalid base_name for case={case_id}: {base_name!r}")
        if not str(row.get("structure_output_key", "")).strip() or not structure_rel:
            raise ValueError(f"incomplete structure reference for case={case_id}")
        source_structure = src / structure_rel
        if not source_structure.exists():
            raise FileNotFoundError(f"structure source not found for case={case_id}: {source_structure}")
        normalized = dict(row)
        normalized["base_name"] = base_name
        normalized["structure_relative_path"] = structure_rel
        normalized["structure_npz"] = (Path("structure_features") / f"{base_name}.npz").as_posix()
        structure_rows[case_id] = normalized
    missing_structure_cases = sorted(set(conditions) - set(structure_rows))
    if missing_structure_cases:
        raise ValueError(
            "conditions_with_structure.csv does not cover all conditions.csv cases: "
            f"{missing_structure_cases[:8]}"
        )
    return conditions, structure_rows


def _read_export_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    header_line = ""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("%"):
                header_line = line[1:].strip()
    cols = [c.strip() for c in header_line.split(",")] if header_line else []
    raw = np.loadtxt(path, delimiter=",", comments="%")
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    if raw.shape[1] < 3:
        raise ValueError(f"CSV must have at least 3 columns (R,Z,value): {path}")
    return raw[:, 0], raw[:, 1], raw[:, 2:], cols


def _grid_index(r: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r_unique = np.unique(r)
    z_unique = np.unique(z)
    rid = np.searchsorted(r_unique, r)
    zid = np.searchsorted(z_unique, z)
    h = z_unique.shape[0]
    w = r_unique.shape[0]
    if h * w != r.shape[0]:
        raise ValueError(f"Incomplete mesh points: got={r.shape[0]} expected={h*w}")
    return rid.astype(np.int64), zid.astype(np.int64), r_unique.astype(np.float32), z_unique.astype(np.float32)


def _vector_to_grid(
    vals: np.ndarray,
    rid: np.ndarray,
    zid: np.ndarray,
    h: int,
    w: int,
    fill_value: float,
) -> tuple[np.ndarray, np.ndarray]:
    grid = np.full((h, w), float(fill_value), dtype=np.float32)
    valid = np.isfinite(vals)
    grid[zid[valid], rid[valid]] = vals[valid].astype(np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[zid[valid], rid[valid]] = 1.0
    return grid, mask


def _parse_times(col_names: list[str], n_values: int) -> np.ndarray:
    names = col_names[2:] if len(col_names) >= 2 + n_values else []
    times: list[float] = []
    for name in names:
        match = _TIME_PATTERN.search(name)
        if match:
            times.append(float(match.group(1)))
    if len(times) != n_values:
        return np.linspace(0.0, 1.0, n_values, dtype=np.float64)
    arr = np.asarray(times, dtype=np.float64)
    tmin = float(np.min(arr))
    tmax = float(np.max(arr))
    if tmax <= tmin:
        return np.zeros((n_values,), dtype=np.float64)
    return (arr - tmin) / (tmax - tmin)


def _parse_physical_times(col_names: list[str], n_values: int, *, path: Path) -> np.ndarray:
    names = col_names[2:]
    if len(names) != n_values:
        raise ValueError(f"Expected {n_values} timestamped field columns in {path}")
    times = []
    for name in names:
        match = _TIME_PATTERN.search(name)
        if match is None or match.end() != len(name):
            raise ValueError(f"Expected an explicit @ t= timestamp for column {name!r} in {path}")
        try:
            times.append(float(match.group(1)))
        except ValueError as exc:
            raise ValueError(f"Invalid @ t= timestamp for column {name!r} in {path}") from exc
    axis = np.asarray(times, dtype=np.float64)
    if not np.all(np.isfinite(axis)) or np.any(axis[1:] <= axis[:-1]):
        raise ValueError(f"Physical timestamps must be finite and strictly increasing in {path}")
    return axis


def _write_index(path: Path, *, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def convert_outputs_merged_td(
    src_root: Path,
    dst_root: Path,
    *,
    mode: str,
    cond_columns: list[str],
    fill_value: float,
    subset_sizes: tuple[int, ...] = (27, 54, 78),
    time_unit: str | None = None,
) -> dict[str, object]:
    if time_unit is not None:
        if mode != "transient" or not time_unit.strip():
            raise ValueError("time_unit must be a nonempty source unit for transient exports")
        time_unit = time_unit.strip()
    src = Path(src_root)
    dst = Path(dst_root)
    dst.mkdir(parents=True, exist_ok=True)
    fields_dir = dst / "fields"
    geom_dir = dst / "geometry"
    fields_dir.mkdir(parents=True, exist_ok=True)
    geom_dir.mkdir(parents=True, exist_ok=True)

    conditions, structure_rows = _read_conditions(src, cond_columns=cond_columns)
    with (src / "export_file_index.csv").open("r", encoding="utf-8") as f:
        index_rows = list(csv.DictReader(f))

    if mode == "periodic":
        group = "periodic"
        keys = {
            "Ne": "time_periodic:Ne",
            "Ni": "time_periodic:Ni",
            "Te": "time_periodic:Te",
            "phi": "time_periodic:Phi",
        }
    elif mode == "transient":
        group = "transient"
        keys = {
            "Ne": "tp_to_td:Ne 1",
            "Ni": "tp_to_td:Ni 1",
            "Te": "tp_to_td:Te 1",
            "phi": "tp_to_td:Phi 1",
        }
    else:
        raise ValueError("mode must be one of {'periodic','transient'}")

    files_by_case: dict[str, dict[str, Path]] = {}
    for row in index_rows:
        rel = str(row["relative_path"])
        rel_norm = rel.replace("\\", "/")
        if not rel_norm.startswith(f"{group}/"):
            continue
        out_key = str(row["output_key"])
        for var, expected in keys.items():
            if out_key == expected:
                cid = str(row["case_id"])
                files_by_case.setdefault(cid, {})[var] = src / Path(rel_norm)

    missing_cases = sorted([cid for cid in conditions.keys() if cid not in files_by_case])
    if missing_cases:
        raise ValueError(f"Missing export files for cases: {missing_cases[:5]}")

    sample_rows: list[dict[str, object]] = []
    structure_masks_by_base: dict[str, np.ndarray] = {}
    mask_plasma: np.ndarray | None = None
    rid0: np.ndarray | None = None
    zid0: np.ndarray | None = None
    coord_r: np.ndarray | None = None
    coord_z: np.ndarray | None = None
    h, w = 0, 0

    for base_case_id in sorted(files_by_case.keys()):
        file_map = files_by_case[base_case_id]
        if set(file_map.keys()) != {"Ne", "Ni", "Te", "phi"}:
            raise ValueError(f"Case {base_case_id} does not have Ne/Ni/Te/phi quartet")

        r_phi, z_phi, phi_vals, phi_cols = _read_export_csv(file_map["phi"])
        r_ne, z_ne, ne_vals, ne_cols = _read_export_csv(file_map["Ne"])
        r_ni, z_ni, ni_vals, ni_cols = _read_export_csv(file_map["Ni"])
        r_te, z_te, te_vals, te_cols = _read_export_csv(file_map["Te"])
        if not (
            np.allclose(r_phi, r_ne)
            and np.allclose(r_phi, r_ni)
            and np.allclose(r_phi, r_te)
            and np.allclose(z_phi, z_ne)
            and np.allclose(z_phi, z_ni)
            and np.allclose(z_phi, z_te)
        ):
            raise ValueError(f"R/Z grid mismatch in case={base_case_id}")

        rid, zid, r_unique, z_unique = _grid_index(r_phi, z_phi)
        if rid0 is None:
            rid0, zid0 = rid, zid
            coord_r, coord_z = r_unique, z_unique
            h, w = int(z_unique.shape[0]), int(r_unique.shape[0])
        else:
            if h != z_unique.shape[0] or w != r_unique.shape[0]:
                raise ValueError(f"Grid shape mismatch for case={base_case_id}")
            if not (np.array_equal(rid0, rid) and np.array_equal(zid0, zid)):
                raise ValueError(f"Grid ordering mismatch for case={base_case_id}")

        if not (ne_vals.shape[1] == ni_vals.shape[1] == te_vals.shape[1] == phi_vals.shape[1]):
            raise ValueError(f"Time channel count mismatch for case={base_case_id}")
        n_steps = int(ne_vals.shape[1])
        if mode == "periodic":
            if n_steps != 1:
                raise ValueError(f"Periodic export must have 1 snapshot per case, got={n_steps}")
            axis_values = np.zeros((1,), dtype=np.float64)
        elif time_unit is None:
            axis_values = _parse_times(phi_cols, n_steps)
        else:
            axis_values = _parse_physical_times(phi_cols, n_steps, path=file_map["phi"])
            for field, columns in (("Ne", ne_cols), ("Ni", ni_cols), ("Te", te_cols)):
                field_times = _parse_physical_times(columns, n_steps, path=file_map[field])
                if not np.array_equal(field_times, axis_values):
                    raise ValueError(f"Physical timestamps in {file_map[field]} differ from {file_map['phi']}")

        for step_idx in range(n_steps):
            ne_grid, ne_mask = _vector_to_grid(ne_vals[:, step_idx], rid, zid, h, w, fill_value)
            ni_grid, ni_mask = _vector_to_grid(ni_vals[:, step_idx], rid, zid, h, w, fill_value)
            te_grid, te_mask = _vector_to_grid(te_vals[:, step_idx], rid, zid, h, w, fill_value)
            phi_grid, phi_mask = _vector_to_grid(phi_vals[:, step_idx], rid, zid, h, w, fill_value)

            # NaN in source CSV is chamber-part region (= non-plasma). Exclude it from mask.
            valid_mask = (ne_mask > 0.5) & (ni_mask > 0.5) & (te_mask > 0.5) & (phi_mask > 0.5)
            mask_now = valid_mask.astype(np.float32)
            mask_plasma = mask_now if mask_plasma is None else (mask_plasma * mask_now)
            if structure_rows:
                base_name = str(structure_rows[base_case_id]["base_name"])
                previous_structure_mask = structure_masks_by_base.get(base_name)
                if previous_structure_mask is None:
                    structure_masks_by_base[base_name] = mask_now.copy()
                elif not np.array_equal(previous_structure_mask, mask_now):
                    raise ValueError(
                        "cases mapped to one base_name must have an identical four-field valid mask: "
                        f"base_name={base_name!r}, case={base_case_id!r}"
                    )

            ne_out = np.where(valid_mask, ne_grid, float(fill_value)).astype(np.float32)
            ni_out = np.where(valid_mask, ni_grid, float(fill_value)).astype(np.float32)
            te_out = np.where(valid_mask, te_grid, float(fill_value)).astype(np.float32)
            phi_out = np.where(valid_mask, phi_grid, float(fill_value)).astype(np.float32)

            sample_id = f"{base_case_id}__steady" if mode == "periodic" else f"{base_case_id}__t{step_idx:03d}"
            rel_npz = Path("fields") / f"{sample_id}.npz"
            np.savez_compressed(fields_dir / f"{sample_id}.npz", ne=ne_out, ni=ni_out, Te=te_out, phi=phi_out)

            cond_row = conditions[base_case_id]
            row: dict[str, object] = {
                "case_id": sample_id,
                "base_case_id": base_case_id,
                "split_group": base_case_id,
                "axis": float(axis_values[step_idx]),
                "fields_npz": rel_npz.as_posix(),
            }
            for col in cond_columns:
                row[col] = float(cond_row[col])
            if structure_rows:
                structure_row = structure_rows[base_case_id]
                for col in STRUCTURE_INDEX_COLUMNS:
                    row[col] = str(structure_row[col])
            sample_rows.append(row)

    if mask_plasma is None or coord_r is None or coord_z is None:
        raise ValueError("No samples were converted from outputs_merged_td")

    np.save(geom_dir / "mask_plasma.npy", mask_plasma.astype(np.float32))
    np.save(geom_dir / "eps.npy", np.ones_like(mask_plasma, dtype=np.float32))
    np.save(geom_dir / "wafer_mask.npy", mask_plasma.astype(np.float32))
    np.save(geom_dir / "r_coords.npy", coord_r.astype(np.float32))
    np.save(geom_dir / "z_coords.npy", coord_z.astype(np.float32))

    if structure_rows:
        structure_dir = dst / "structure_features"
        structure_dir.mkdir(parents=True, exist_ok=True)
        referenced_bases = sorted({str(row["base_name"]) for row in structure_rows.values()})
        missing_base_masks = sorted(set(referenced_bases) - set(structure_masks_by_base))
        if missing_base_masks:
            raise ValueError(f"no converted valid mask was found for structure bases: {missing_base_masks}")
        for base_name in referenced_bases:
            valid_field_mask = np.asarray(structure_masks_by_base[base_name], dtype=np.float32)
            outside_mask = (1.0 - valid_field_mask).astype(np.float32)
            np.savez_compressed(
                structure_dir / f"{base_name}.npz",
                mask_plasma=valid_field_mask,
                mask_coil=outside_mask,
                valid_field_mask=valid_field_mask,
                outside_mask=outside_mask,
                part_mask_stack=outside_mask[None, ...].astype(np.float32),
                part_ids=np.asarray([base_name], dtype=object),
                r_coords=coord_r.astype(np.float32),
                z_coords=coord_z.astype(np.float32),
                structure_source=np.asarray("simulation_export_four_field_valid_mask"),
            )

    index_path = dst / "index.csv"
    fieldnames = [
        "case_id",
        "base_case_id",
        "split_group",
        "axis",
        *cond_columns,
        *(STRUCTURE_INDEX_COLUMNS if structure_rows else ()),
        "fields_npz",
    ]
    _write_index(index_path, rows=sample_rows, fieldnames=fieldnames)
    # Nested benchmark sizes use one stable, case-id-derived order.  This is
    # independent of filesystem/export ordering and preserves every new index
    # column (PA and structure provenance included).
    ordered_for_subsets = sorted(
        sample_rows,
        key=lambda row: hashlib.sha256(str(row["case_id"]).encode("utf-8")).hexdigest(),
    )
    subset_indexes: dict[str, str] = {}
    for raw_size in sorted(set(int(v) for v in subset_sizes)):
        if raw_size <= 0:
            raise ValueError(f"subset_sizes must contain only positive integers; got={raw_size}")
        if raw_size > len(ordered_for_subsets):
            continue
        subset_path = dst / f"index_{raw_size}.csv"
        _write_index(subset_path, rows=ordered_for_subsets[:raw_size], fieldnames=fieldnames)
        subset_indexes[str(raw_size)] = str(subset_path)

    summary = {
        "mode": mode,
        "n_base_cases": len(files_by_case),
        "n_samples": len(sample_rows),
        "shape": [int(h), int(w)],
        "cond_columns": cond_columns,
        "structure_columns": list(STRUCTURE_INDEX_COLUMNS if structure_rows else ()),
        "structure_cases": int(len(structure_rows)),
        "structure_bases": sorted(structure_masks_by_base),
        "structure_pack_source": "simulation_export_four_field_valid_mask" if structure_rows else "",
        "index_csv": str(index_path),
        "subset_indexes": subset_indexes,
        "dataset_root": str(dst),
        "source_root": str(src),
        "axis_unit": time_unit,
        "axis_source": "steady" if mode == "periodic" else "normalized_or_uniform",
    }
    if time_unit is not None:
        summary["axis_source"] = "source_export_headers"
    (dst / "conversion_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src-root",
        default="data/outputs_merged_td_all_success_pa_ext0520",
        help="Path to PA-complete outputs_merged_td source directory",
    )
    parser.add_argument(
        "--dst-root",
        help="Destination dataset root (default: data/outputs_merged_td_csv_periodic_ext0520_v2)",
    )
    parser.add_argument("--mode", choices=["periodic", "transient"], default="periodic")
    parser.add_argument(
        "--time-unit",
        help="Unit of the source transient timestamps, e.g. s. Preserve source values without rescaling.",
    )
    parser.add_argument(
        "--cond-columns",
        default=",".join(DEFAULT_COND_COLUMNS),
        help="Comma-separated condition column names in conditions.csv",
    )
    parser.add_argument("--fill-value", type=float, default=0.0, help="Fill value used outside plasma mask")
    parser.add_argument(
        "--subset-sizes",
        default="27,54,78",
        help="Comma-separated nested index sizes to emit when enough cases exist",
    )
    args = parser.parse_args()
    if args.time_unit is not None and (args.mode != "transient" or args.dst_root is None):
        parser.error("--time-unit requires --mode transient and an explicit --dst-root")

    cond_columns = [s.strip() for s in args.cond_columns.split(",") if s.strip()]
    if len(cond_columns) == 0:
        raise ValueError("cond-columns must contain at least one column name")
    subset_sizes = tuple(int(s.strip()) for s in args.subset_sizes.split(",") if s.strip())

    summary = convert_outputs_merged_td(
        src_root=Path(args.src_root),
        dst_root=Path(args.dst_root or "data/outputs_merged_td_csv_periodic_ext0520_v2"),
        mode=args.mode,
        cond_columns=cond_columns,
        fill_value=float(args.fill_value),
        subset_sizes=subset_sizes,
        time_unit=args.time_unit,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
