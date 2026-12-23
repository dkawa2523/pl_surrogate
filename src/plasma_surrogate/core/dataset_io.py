"""Dataset loading entrypoint for synthetic and csv_npz inputs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.synthetic_data import build_synthetic_dataset
from plasma_surrogate.data.case_record import GridDataset


def _resolve_csv_npz_root(ds_cfg: dict[str, Any]) -> Path:
    root = ds_cfg.get("root")
    if root is None:
        raise ValueError("dataset.type=csv_npz requires dataset.root")
    return Path(root).resolve()


def _csv_npz_geometry_root(ds_cfg: dict[str, Any], root: Path) -> Path:
    configured = ds_cfg.get("geometry_root")
    # Reading a condition/target table does not consume geometry. The operation
    # that selects spatial features, a region, or a physics term validates it.
    return root / Path(str(configured) if configured is not None else "geometry")


def _dataset_type(ds_cfg: dict[str, Any]) -> str:
    value = ds_cfg.get("type")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("dataset.type is required; choose csv_npz or synthetic explicitly")
    return value.strip().lower()


def resolve_dataset_geometry_root(ds_cfg: dict[str, Any], run_dir: str | Path) -> Path:
    """Resolve geometry inputs without loading case targets or generating data."""
    ds_type = _dataset_type(ds_cfg)
    if ds_type == "synthetic":
        return Path(run_dir) / "dataset"
    if ds_type == "csv_npz":
        return _csv_npz_geometry_root(ds_cfg, _resolve_csv_npz_root(ds_cfg))
    raise ValueError(f"Unsupported dataset.type: {ds_type}")


def _as_hw(arr: np.ndarray, *, key: str) -> np.ndarray:
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{key} requires real numeric target values, got dtype={arr.dtype}")
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 3 and out.shape[0] == 1:
        out = out[0]
    if out.ndim != 2:
        raise ValueError(f"{key} must be [H,W] (or [1,H,W]), got {out.shape}")
    return out


def _as_bool(value: Any, *, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    if isinstance(value, (int, np.integer)) and int(value) in {0, 1}:
        return bool(value)
    raise ValueError(f"{key} must be boolean-compatible")


def _validate_same_input_output_mapping(
    cases: list[dict[str, Any]],
    *,
    cond_columns: list[str],
    rtol: float,
    atol: float,
) -> None:
    by_input: dict[tuple[Any, ...], dict[str, Any]] = {}
    for case in cases:
        structure_identity = str(
            case.get("structure_npz", case.get("base_name", case.get("geom_id", "")))
        )
        key = (
            *(float(case["cond"][name]) for name in cond_columns),
            float(case["axis"]),
            structure_identity,
        )
        previous = by_input.get(key)
        if previous is None:
            by_input[key] = case
            continue
        divergent_targets = [
            name
            for name, values in case["y"].items()
            if not np.allclose(
                np.asarray(values),
                np.asarray(previous["y"][name]),
                rtol=float(rtol),
                atol=float(atol),
                equal_nan=True,
            )
        ]
        if divergent_targets:
            raise ValueError(
                "csv_npz validation found identical source inputs with different outputs: "
                f"case_id={previous['case_id']!r} vs {case['case_id']!r}, "
                f"targets={divergent_targets}. Check omitted condition columns (especially PA) "
                "and case-specific structure references."
            )


def load_csv_npz_dataset(ds_cfg: dict[str, Any]) -> GridDataset:
    """Load a minimal 2D dataset from index CSV + per-case fields npz."""

    supported = {
        "type", "root", "index_csv", "geometry_root", "cond_columns", "targets",
        "axis_mode", "axis_column", "fields_npz_column", "case_id_column",
        "base_case_id_column", "split_group_column",
        "structure_npz_column", "structure_base_name_column", "structure_output_key_column",
        "structure_source_path_column", "validation",
    }
    unknown = sorted(set(ds_cfg) - supported)
    if unknown:
        raise ValueError(f"dataset has unsupported csv_npz settings: {unknown}")
    root = _resolve_csv_npz_root(ds_cfg)
    index_rel = ds_cfg.get("index_csv", "index.csv")
    index_csv = root / str(index_rel)
    if not index_csv.exists():
        raise FileNotFoundError(f"csv_npz index not found: {index_csv}")

    cond_columns = list(ds_cfg.get("cond_columns", []))
    if len(cond_columns) == 0:
        raise ValueError("dataset.type=csv_npz requires non-empty cond_columns")
    validation_raw = ds_cfg.get("validation", {})
    if validation_raw is None:
        validation_raw = {}
    if not isinstance(validation_raw, dict):
        raise ValueError("dataset.validation must be an object when provided")
    required_condition_columns = [str(v) for v in validation_raw.get("required_condition_columns", [])]
    missing_required_conditions = sorted(set(required_condition_columns) - set(cond_columns))
    if missing_required_conditions:
        raise ValueError(
            "dataset.validation.required_condition_columns missing from dataset.cond_columns: "
            f"{missing_required_conditions}"
        )
    reject_same_input_different_output = _as_bool(
        validation_raw.get("reject_same_input_different_output", False),
        key="dataset.validation.reject_same_input_different_output",
    )
    validation_rtol = float(validation_raw.get("same_input_output_rtol", 0.0))
    validation_atol = float(validation_raw.get("same_input_output_atol", 0.0))
    if validation_rtol < 0.0 or validation_atol < 0.0:
        raise ValueError("dataset.validation same-input output tolerances must be >= 0")
    targets_raw = ds_cfg.get("targets")
    if not isinstance(targets_raw, list) or len(targets_raw) == 0:
        raise ValueError(
            "dataset.type=csv_npz requires non-empty dataset.targets "
            "with entries: {id, source_key?, units?, dtype?, value_transform?, role?, positive?, field_family?}"
        )
    targets: list[dict[str, Any]] = []
    seen_target_ids: set[str] = set()
    for i, entry in enumerate(targets_raw):
        if not isinstance(entry, dict):
            raise ValueError(f"dataset.targets[{i}] must be an object")
        target_id = str(entry.get("id", "")).strip()
        if target_id == "":
            raise ValueError(f"dataset.targets[{i}].id is required")
        if target_id in seen_target_ids:
            raise ValueError(f"dataset.targets has duplicated id: {target_id}")
        seen_target_ids.add(target_id)
        source_key = str(entry.get("source_key", target_id)).strip()
        if source_key == "":
            raise ValueError(f"dataset.targets[{i}].source_key must not be empty")
        value_transform = str(entry.get("value_transform", "identity")).strip().lower()
        if value_transform != "identity":
            raise ValueError(
                f"dataset.targets[{i}].value_transform={value_transform!r} is removed from mainline. "
                "Use linear physical fields with value_transform=identity."
            )
        target_meta: dict[str, Any] = {
            "id": target_id,
            "source_key": source_key,
            "value_transform": value_transform,
        }
        for key in ("units", "dtype", "role", "field_family", "default_region"):
            if key in entry and entry.get(key) is not None:
                value = str(entry.get(key)).strip()
                if value:
                    target_meta[key] = value
        if "positive" in entry:
            raw_positive = entry.get("positive")
            if isinstance(raw_positive, bool):
                target_meta["positive"] = raw_positive
            elif isinstance(raw_positive, str) and raw_positive.strip().lower() in {"true", "1", "yes", "on"}:
                target_meta["positive"] = True
            elif isinstance(raw_positive, str) and raw_positive.strip().lower() in {"false", "0", "no", "off"}:
                target_meta["positive"] = False
            else:
                raise ValueError(f"dataset.targets[{i}].positive must be boolean-compatible")
        targets.append(target_meta)
    axis_column = str(ds_cfg.get("axis_column", "axis"))
    fields_col = str(ds_cfg.get("fields_npz_column", "fields_npz"))
    case_id_col = str(ds_cfg.get("case_id_column", "case_id"))
    optional_columns = {
        "structure_npz": ds_cfg.get("structure_npz_column"),
        "base_name": ds_cfg.get("structure_base_name_column"),
        "structure_output_key": ds_cfg.get("structure_output_key_column"),
        "structure_relative_path": ds_cfg.get("structure_source_path_column"),
        "base_case_id": ds_cfg.get("base_case_id_column"),
        "split_group": ds_cfg.get("split_group_column"),
    }
    if optional_columns["split_group"] is None:
        optional_columns["split_group"] = optional_columns["base_case_id"]
    columns = {name: str(column) for name, column in optional_columns.items() if column is not None}

    cases: list[dict[str, Any]] = []
    expected_shape: tuple[int, int] | None = None
    seen_case_ids: set[str] = set()

    with index_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {case_id_col, axis_column, fields_col, *cond_columns, *columns.values()}
        missing_header = sorted(required.difference(reader.fieldnames or []))
        if missing_header:
            raise ValueError(f"csv_npz index missing required columns: {missing_header}")

        for line, row in enumerate(reader, start=2):
            case_id = row[case_id_col]
            if not case_id or not case_id.strip():
                raise ValueError(f"csv_npz index has empty case_id in {case_id_col!r} at row {line}")
            if case_id in seen_case_ids:
                raise ValueError(f"csv_npz index has duplicated case_id: {case_id}")
            seen_case_ids.add(case_id)
            axis = float(row[axis_column])
            cond = {key: float(row[key]) for key in cond_columns}

            if not row[fields_col]:
                raise ValueError(f"empty fields npz reference for case={case_id}")
            npz_path = root / row[fields_col]
            if not npz_path.is_file():
                raise FileNotFoundError(f"fields npz not found for case={case_id}: {npz_path}")

            with np.load(npz_path) as data:
                missing_keys = [target["source_key"] for target in targets if target["source_key"] not in data.files]
                if missing_keys:
                    raise ValueError(f"fields npz missing keys for case={case_id}: {missing_keys}")
                y: dict[str, np.ndarray] = {}
                for target in targets:
                    name = str(target["id"])
                    source_key = str(target["source_key"])
                    arr = _as_hw(data[source_key], key=source_key)
                    shape = tuple(int(size) for size in arr.shape)
                    if expected_shape is None:
                        expected_shape = shape
                    elif shape != expected_shape:
                        raise ValueError(
                            "csv_npz requires fixed 2D grid shape across targets and cases: "
                            f"case={case_id!r}, target={name!r}, expected={expected_shape}, got={shape}"
                        )
                    y[name] = arr

            case_payload: dict[str, Any] = {
                "case_id": case_id,
                "cond": cond,
                "axis": axis,
                "y": y,
            }
            for name, column in columns.items():
                value = row[column]
                if value is None:
                    raise ValueError(f"csv_npz index missing {column!r} for case={case_id}")
                case_payload[name] = value if name in {"base_case_id", "split_group"} else value.strip()
            if "structure_npz" in columns:
                if not case_payload["structure_npz"]:
                    raise ValueError(f"empty structure npz reference for case={case_id}")
                structure_path = root / case_payload["structure_npz"]
                if not structure_path.is_file():
                    raise FileNotFoundError(f"structure npz not found for case={case_id}: {structure_path}")
                case_payload["structure_npz"] = str(structure_path)
            if "base_name" in columns:
                if not case_payload["base_name"]:
                    raise ValueError(f"empty structure base_name for case={case_id}")
                # Parametric providers route by geometry id.
                case_payload["geom_id"] = case_payload["base_name"]
            cases.append(case_payload)

    if expected_shape is None:
        raise ValueError(f"csv_npz index has no rows: {index_csv}")
    if reject_same_input_different_output:
        _validate_same_input_output_mapping(
            cases,
            cond_columns=[str(k) for k in cond_columns],
            rtol=validation_rtol,
            atol=validation_atol,
        )

    return GridDataset(
        cases=cases,
        cond_order=[str(k) for k in cond_columns],
        geometry_root=_csv_npz_geometry_root(ds_cfg, root),
        shape=expected_shape,
        structure_root=root,
        target_metadata=targets,
    )


def load_dataset(
    cfg: dict[str, Any], run_dir: str | Path, *, materialize: bool = True
) -> GridDataset:
    """Read the configured source into the shared fixed-grid representation."""

    ds_cfg = dict(cfg.get("dataset", {}))
    ds_type = _dataset_type(ds_cfg)
    if ds_type == "synthetic":
        return build_synthetic_dataset(ds_cfg, run_dir, materialize=materialize)
    if ds_type == "csv_npz":
        return load_csv_npz_dataset(ds_cfg)
    raise ValueError(f"Unsupported dataset.type: {ds_type}")


__all__ = ["load_dataset", "load_csv_npz_dataset", "resolve_dataset_geometry_root"]
