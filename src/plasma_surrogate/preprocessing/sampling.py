"""Temporal pairs and reproducible DeepONet sampling."""

from __future__ import annotations

from typing import Any

import numpy as np


def sample_fixed_indices(
    pool: np.ndarray,
    n: int,
    seed: int,
) -> np.ndarray:
    if len(pool) == 0:
        return np.zeros((0,), dtype=np.int64)
    rng = np.random.default_rng(seed)
    replace = len(pool) < n
    return rng.choice(pool, size=n, replace=replace).astype(np.int64)


def build_phase_wrap_pairs(
    sample_ids: list[int],
    axis_values: list[float] | np.ndarray | None = None,
) -> list[tuple[int, int]]:
    if len(sample_ids) < 2:
        return []
    if axis_values is None:
        return [(sample_ids[0], sample_ids[-1])]
    vals = np.asarray(axis_values, dtype=np.float64).reshape(-1)
    if vals.shape[0] != len(sample_ids):
        raise ValueError(
            "build_phase_wrap_pairs axis_values length mismatch: "
            f"expected={len(sample_ids)} got={vals.shape[0]}"
        )
    vals = np.mod(vals, 1.0)
    order = np.argsort(vals, kind="stable")
    lo = int(order[0])
    hi = int(order[-1])
    if lo == hi:
        return []
    return [(int(sample_ids[lo]), int(sample_ids[hi]))]


def build_time_adjacent_pairs(
    sample_ids: list[int],
    axis_values: list[float] | np.ndarray | None = None,
) -> list[tuple[int, int]]:
    if len(sample_ids) < 2:
        return []
    if axis_values is None:
        return [(sample_ids[i], sample_ids[i + 1]) for i in range(len(sample_ids) - 1)]
    vals = np.asarray(axis_values, dtype=np.float64).reshape(-1)
    if vals.shape[0] != len(sample_ids):
        raise ValueError(
            "build_time_adjacent_pairs axis_values length mismatch: "
            f"expected={len(sample_ids)} got={vals.shape[0]}"
        )
    order = np.argsort(vals, kind="stable")
    ids = [int(sample_ids[int(i)]) for i in order]
    return [(ids[i], ids[i + 1]) for i in range(len(ids) - 1)]


def build_training_temporal_pairs(
    cases: list[dict[str, Any]],
    train_case_ids: list[str],
    *,
    axis_mode: str,
) -> list[tuple[int, int]]:
    """Pair original dataset rows within identified trajectories and the chosen training partition."""
    if axis_mode not in {"time", "phase_sincos"}:
        return []
    train_ids = set(train_case_ids)
    trajectories: dict[str, list[int]] = {}
    for index, case in enumerate(cases):
        trajectory_id = case.get("base_case_id")
        if trajectory_id is not None and str(trajectory_id).strip():
            trajectories.setdefault(str(trajectory_id).strip(), []).append(index)

    train_rows = {index for index, case in enumerate(cases) if str(case["case_id"]) in train_ids}
    pairs: list[tuple[int, int]] = []
    for trajectory_id, indices in trajectories.items():
        if len(indices) < 2 or train_rows.isdisjoint(indices):
            continue
        values = np.asarray([cases[index].get("axis") for index in indices], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"non-finite or missing temporal axis for base_case_id={trajectory_id!r}")
        if axis_mode == "phase_sincos":
            if train_rows.issuperset(indices) and np.unique(np.mod(values, 1.0)).size > 1:
                pairs.extend(build_phase_wrap_pairs(indices, axis_values=values))
        else:
            if np.unique(values).size != len(values):
                raise ValueError(f"duplicate time values for base_case_id={trajectory_id!r}")
            pairs.extend(
                (left, right)
                for left, right in build_time_adjacent_pairs(indices, axis_values=values)
                if left in train_rows and right in train_rows
            )
    return pairs


def build_deeponet_indices(
    n_points: int,
    n_sensors: int,
    n_queries: int,
    seed: int,
) -> dict[str, np.ndarray]:
    if int(n_points) <= 0:
        raise ValueError("n_points must be > 0")
    if int(n_sensors) <= 0:
        raise ValueError("n_sensors must be > 0")
    if int(n_queries) <= 0:
        raise ValueError("n_queries must be > 0")

    pool = np.arange(int(n_points), dtype=np.int64)
    sensors = sample_fixed_indices(pool=pool, n=int(n_sensors), seed=int(seed))
    queries = sample_fixed_indices(pool=pool, n=int(n_queries), seed=int(seed) + 1)
    return {
        "sensor_indices": sensors.astype(np.int64),
        "query_indices": queries.astype(np.int64),
    }


def build_flattened_coords(
    coord_grid: np.ndarray,
    order: str = "C",
) -> np.ndarray:
    cg = np.asarray(coord_grid, dtype=np.float32)
    if cg.ndim != 3 or cg.shape[0] != 2:
        raise ValueError("coord_grid must be [2,H,W]")
    flat_x = cg[0].reshape(-1, order=order)
    flat_y = cg[1].reshape(-1, order=order)
    return np.stack([flat_x, flat_y], axis=1).astype(np.float32)
