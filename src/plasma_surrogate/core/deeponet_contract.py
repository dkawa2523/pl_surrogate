"""Shared DeepONet contract helpers for train/benchmark workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.features.geometry_feature_store import hash_json


def deeponet_task_hash(task: str, index: dict[str, Any], meta: dict[str, Any]) -> str:
    return hash_json({
        "task": task, "index": index, "meta": meta, "primary_qoi_key": index.get("primary_qoi_key", ""),
    })


def load_deeponet_schemas(pre: Path) -> dict[str, Any]:
    """Read only tasks declared by this run, even when the directory was reused."""
    root = pre / "sampling" / "deeponet"
    repro = json.loads((pre / "validation" / "repro_hashes.json").read_text(encoding="utf-8"))
    hashes = repro["deeponet_task_hashes"]

    def read_task(task: str) -> tuple[dict, dict]:
        if task not in hashes:
            return {}, {}
        index = json.loads((root / task / "sensor_query_index.json").read_text(encoding="utf-8"))
        meta = json.loads((root / task / "index_meta.json").read_text(encoding="utf-8"))
        if deeponet_task_hash(task, index, meta) != hashes[task]:
            raise ValueError(f"DeepONet task {task!r} does not match repro_hashes.json")
        return index, meta

    default, default_meta = read_task("default")
    poisson, poisson_meta = read_task("poisson_head")
    boundary, boundary_meta = read_task("boundary_operator")
    return {
        "deeponet_index": default or poisson or boundary,
        "deeponet_index_meta": default_meta or poisson_meta or boundary_meta,
        "deeponet_task_hashes": hashes,
        "deeponet_poisson_head_index": poisson,
        "deeponet_poisson_head_meta": poisson_meta,
        "deeponet_boundary_operator_index": boundary,
        "deeponet_boundary_operator_meta": boundary_meta,
    }


def validate_deeponet_task_meta(
    task: str,
    meta: dict[str, Any],
    expected_shape: tuple[int, int],
    expected_order: str | None = None,
) -> None:
    got_shape = tuple(meta.get("grid_shape", list(expected_shape)))
    if got_shape != tuple(expected_shape):
        raise ValueError(f"deeponet task '{task}' grid_shape mismatch: expected={expected_shape}, got={got_shape}")
    if expected_order is not None:
        got_order = str(meta.get("flatten_order", "C"))
        if got_order != str(expected_order):
            raise ValueError(
                f"deeponet task '{task}' flatten_order mismatch: "
                f"expected={expected_order}, got={got_order}"
            )


def resolve_sample_idx_source(
    sample_idx_source: Any,
    *,
    boundary_sensor_idx: np.ndarray,
    boundary_query_idx: np.ndarray,
    poisson_sensor_idx: np.ndarray,
    poisson_query_idx: np.ndarray,
) -> np.ndarray | None:
    if sample_idx_source is None:
        return None
    if isinstance(sample_idx_source, (list, tuple, np.ndarray)):
        idx = np.asarray(sample_idx_source)
        if idx.ndim != 1 or idx.size == 0 or idx.dtype.kind not in {"i", "u"}:
            raise ValueError("physics.boundary_operator.sample_idx_source must contain nonempty integer indices")
        return idx.astype(np.int64)
    src = str(sample_idx_source).strip()
    if src == "dense_mask":
        return None
    if src == "boundary_operator.query_indices":
        return np.asarray(boundary_query_idx, dtype=np.int64).reshape(-1)
    if src == "boundary_operator.sensor_indices":
        return np.asarray(boundary_sensor_idx, dtype=np.int64).reshape(-1)
    if src == "poisson_head.query_indices":
        return np.asarray(poisson_query_idx, dtype=np.int64).reshape(-1)
    if src == "poisson_head.sensor_indices":
        return np.asarray(poisson_sensor_idx, dtype=np.int64).reshape(-1)
    raise ValueError(f"Unsupported physics.boundary_operator.sample_idx_source: {src}")


def load_supervised_boundary_targets(
    target_path: Any,
    *,
    primary_qoi_key: str,
    expected_grid_shape: tuple[int, int],
    base_dir: Path | None = None,
) -> dict[str, np.ndarray] | None:
    if target_path is None:
        return None
    path = Path(str(target_path))
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    if not path.exists():
        raise FileNotFoundError(f"supervised boundary target file not found: {path}")
    if path.suffix.lower() == ".npz":
        with np.load(path) as payload:
            if primary_qoi_key not in payload:
                raise ValueError(f"supervised boundary target NPZ is missing {primary_qoi_key!r}: {path}")
            arr = np.asarray(payload[primary_qoi_key], dtype=np.float32)
    elif path.suffix.lower() == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float32)
    else:
        raise ValueError("supervised boundary target must be .npz or .npy")
    if arr.ndim == 2:
        arr = arr[None, None, ...]
    elif arr.ndim == 3:
        arr = arr[:, None, ...]
    elif arr.ndim != 4:
        raise ValueError(f"unsupported supervised boundary target shape: {arr.shape}")
    if tuple(arr.shape[-2:]) != tuple(expected_grid_shape):
        raise ValueError(
            f"supervised boundary target grid mismatch: expected={expected_grid_shape}, actual={tuple(arr.shape[-2:])}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"supervised boundary target must contain finite values: {path}")
    return {str(primary_qoi_key): arr.astype(np.float32)}
