"""Split utilities with casewise leakage prevention."""

from __future__ import annotations

from collections.abc import Hashable
from typing import Sequence

import numpy as np


def _combined_group_labels(
    case_ids: Sequence[str],
    *group_constraints: Sequence[Hashable] | None,
) -> list[str]:
    """Return connected-component labels satisfying every supplied grouping constraint."""

    ids = [str(v) for v in case_ids]
    n = len(ids)
    parent = list(range(n))

    def _find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def _union(left: int, right: int) -> None:
        left_root = _find(left)
        right_root = _find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for constraint in group_constraints:
        if constraint is None:
            continue
        labels = list(constraint)
        if len(labels) != n:
            raise ValueError("group constraint must have the same length as case_ids")
        first_by_label: dict[Hashable, int] = {}
        for idx, label in enumerate(labels):
            if label in first_by_label:
                _union(first_by_label[label], idx)
            else:
                first_by_label[label] = idx

    roots = [_find(idx) for idx in range(n)]
    canonical: dict[int, str] = {}
    for idx, root in enumerate(roots):
        canonical.setdefault(root, ids[idx])
    return [canonical[root] for root in roots]


def _condition_tuple_labels(
    case_ids: Sequence[str],
    cond_values: dict[str, dict[str, float]],
    keys: Sequence[str],
) -> list[tuple[float, ...]]:
    keys_list = [str(key) for key in keys]
    if not keys_list:
        return [tuple() for _ in case_ids]
    out: list[tuple[float, ...]] = []
    for raw_cid in case_ids:
        cid = str(raw_cid)
        if cid not in cond_values:
            raise KeyError(f"Missing condition values for case_id={cid!r}")
        missing = [key for key in keys_list if key not in cond_values[cid]]
        if missing:
            raise KeyError(f"Missing condition keys for case_id={cid!r}: {missing}")
        values = tuple(float(cond_values[cid][key]) for key in keys_list)
        if not all(np.isfinite(value) for value in values):
            raise ValueError(f"Condition tuple contains non-finite values for case_id={cid!r}: {values}")
        out.append(values)
    return out


def build_condition_grouped_splits(
    case_ids: Sequence[str],
    *,
    cond_values: dict[str, dict[str, float]],
    keys: Sequence[str],
    split_groups: Sequence[str] | None = None,
    seed: int = 0,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, list[str]]:
    """Split without crossing either user groups or complete condition-tuple ties."""

    tuple_labels = _condition_tuple_labels(case_ids, cond_values, keys)
    combined = _combined_group_labels(case_ids, split_groups, tuple_labels)
    return build_casewise_splits(case_ids, split_groups=combined, seed=seed, ratios=ratios)


def build_casewise_splits(
    case_ids: Sequence[str],
    split_groups: Sequence[str] | None = None,
    seed: int = 0,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, list[str]]:
    if len(case_ids) == 0:
        raise ValueError("No case IDs provided")

    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios must sum to 1.0")

    ids = np.array(list(case_ids), dtype=object)
    groups = np.array(list(split_groups), dtype=object) if split_groups is not None else ids.copy()
    if groups.shape[0] != ids.shape[0]:
        raise ValueError("split_groups must have the same length as case_ids")

    unique_groups = np.unique(groups)
    n = len(unique_groups)
    if n < 3:
        raise ValueError("At least 3 case IDs are required to build non-empty train/val/test splits")

    rng = np.random.default_rng(seed)
    rng.shuffle(unique_groups)

    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    n_test = n - n_train - n_val
    counts = [n_train, n_val, n_test]

    # Ensure minimum 1 sample per split while preserving total.
    for idx in [1, 2, 0]:
        while counts[idx] < 1:
            donors = [j for j in range(3) if j != idx and counts[j] > 1]
            if not donors:
                raise ValueError("Unable to allocate at least one case for each split")
            donor = max(donors, key=lambda j: counts[j])
            counts[donor] -= 1
            counts[idx] += 1

    n_train, n_val, n_test = counts

    train_groups = set(unique_groups[:n_train].tolist())
    val_groups = set(unique_groups[n_train : n_train + n_val].tolist())
    test_groups = set(unique_groups[n_train + n_val : n_train + n_val + n_test].tolist())

    train = [str(case_id) for case_id, group_id in zip(ids.tolist(), groups.tolist()) if group_id in train_groups]
    val = [str(case_id) for case_id, group_id in zip(ids.tolist(), groups.tolist()) if group_id in val_groups]
    test = [str(case_id) for case_id, group_id in zip(ids.tolist(), groups.tolist()) if group_id in test_groups]

    return {
        "train": train,
        "val": val,
        "test": test,
    }


def build_extrapolation_split(
    case_ids: Sequence[str],
    cond_values: dict[str, dict[str, float]],
    key: str,
    direction: str = "high",
    holdout_ratio: float = 0.2,
    val_ratio_within_remain: float = 0.2,
) -> dict[str, list[str]]:
    """Build deterministic extrapolation split by holding out one edge for a condition key."""

    ids = list(case_ids)
    if len(ids) < 3:
        raise ValueError("At least 3 case IDs are required")
    if key == "":
        raise ValueError("split key must not be empty")
    direction_norm = str(direction).strip().lower()
    if direction_norm not in {"high", "low"}:
        raise ValueError("extrapolation direction must be one of: high, low")
    if holdout_ratio <= 0.0 or holdout_ratio >= 1.0:
        raise ValueError("holdout_ratio must be in (0,1)")
    if val_ratio_within_remain <= 0.0 or val_ratio_within_remain >= 1.0:
        raise ValueError("val_ratio_within_remain must be in (0,1)")

    level_by_case: dict[str, float] = {}
    cases_by_level: dict[float, list[str]] = {}
    for cid in ids:
        if cid not in cond_values or key not in cond_values[cid]:
            raise KeyError(f"Missing extrapolation condition key={key!r} for case_id={cid!r}")
        level = float(cond_values[cid][key])
        if not np.isfinite(level):
            raise ValueError(f"Extrapolation condition is non-finite for case_id={cid!r}, key={key!r}")
        level_by_case[cid] = level
        cases_by_level.setdefault(level, []).append(cid)

    levels = sorted(cases_by_level)
    if len(levels) < 3:
        raise ValueError(
            "Extrapolation split requires at least 3 distinct condition levels so train/val/test "
            f"can remain level-disjoint; key={key!r}, levels={levels}"
        )

    def _edge_count(ordered_levels: list[float], *, target_count: int, leave_levels: int) -> int:
        max_take = len(ordered_levels) - int(leave_levels)
        candidates: list[tuple[int, int]] = []
        running = 0
        for take in range(1, max_take + 1):
            running += len(cases_by_level[ordered_levels[take - 1]])
            candidates.append((abs(running - target_count), take))
        if not candidates:
            raise ValueError("Unable to allocate non-empty level-disjoint extrapolation split")
        return min(candidates, key=lambda item: (item[0], item[1]))[1]

    edge_order = levels if direction_norm == "low" else list(reversed(levels))
    target_test_count = max(1, int(round(len(ids) * holdout_ratio)))
    n_test_levels = _edge_count(edge_order, target_count=target_test_count, leave_levels=2)
    test_levels = set(edge_order[:n_test_levels])
    remain_levels = [level for level in levels if level not in test_levels]

    remain_edge_order = remain_levels if direction_norm == "low" else list(reversed(remain_levels))
    remain_count = sum(len(cases_by_level[level]) for level in remain_levels)
    target_val_count = max(1, int(round(remain_count * val_ratio_within_remain)))
    n_val_levels = _edge_count(remain_edge_order, target_count=target_val_count, leave_levels=1)
    val_levels = set(remain_edge_order[:n_val_levels])
    train_levels = set(remain_levels) - val_levels

    train = [cid for cid in ids if level_by_case[cid] in train_levels]
    val = [cid for cid in ids if level_by_case[cid] in val_levels]
    test = [cid for cid in ids if level_by_case[cid] in test_levels]
    if not train or not val or not test:
        raise RuntimeError("Level-disjoint extrapolation split unexpectedly produced an empty partition")
    return {"train": train, "val": val, "test": test}


def build_interpolation_split(
    case_ids: Sequence[str],
    cond_values: dict[str, dict[str, float]],
    keys: Sequence[str],
    seed: int = 0,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    mode: str = "marginal",
    split_groups: Sequence[str] | None = None,
) -> dict[str, list[str]]:
    """
    Build interpolation-oriented split with train coverage across marginal condition values.

    This keeps case-level separation while ensuring each selected condition axis value appears in train.
    """

    mode_norm = str(mode).strip().lower()
    if mode_norm not in {"marginal", "overlap"}:
        raise ValueError("split.interp_mode must be one of: marginal, overlap")

    keys_list = [str(k) for k in keys]
    if len(keys_list) == 0:
        return build_casewise_splits(
            case_ids=case_ids,
            split_groups=split_groups,
            seed=seed,
            ratios=ratios,
        )

    tuple_labels = _condition_tuple_labels(case_ids, cond_values, keys_list)
    combined_groups = _combined_group_labels(case_ids, split_groups, tuple_labels)
    split = build_casewise_splits(
        case_ids=case_ids,
        split_groups=combined_groups,
        seed=seed,
        ratios=ratios,
    )

    train = list(split["train"])
    val = list(split["val"])
    test = list(split["test"])
    all_ids = list(case_ids)
    all_vals = {
        k: sorted({float(cond_values[cid][k]) for cid in all_ids if cid in cond_values})
        for k in keys_list
    }

    group_by_case = {str(cid): str(group) for cid, group in zip(case_ids, combined_groups)}

    def _move_group_to_train(group_id: str) -> None:
        members = [str(cid) for cid in case_ids if group_by_case[str(cid)] == group_id]
        for cid in members:
            if cid in val:
                val.remove(cid)
            if cid in test:
                test.remove(cid)
            if cid not in train:
                train.append(cid)

    group_ids_by_level: dict[str, dict[float, set[str]]] = {
        key: {
            value: {
                group_by_case[cid]
                for cid in all_ids
                if np.isclose(float(cond_values[cid][key]), value)
            }
            for value in all_vals[key]
        }
        for key in keys_list
    }

    # Ensure train contains each marginal value that can be held out independently.  A value
    # represented by only one indivisible group cannot simultaneously occur in train and a
    # held-out partition, so keeping that group held out is preferable to emptying val/test.
    for k in keys_list:
        for v in all_vals[k]:
            if any(np.isclose(float(cond_values[c][k]), v) for c in train):
                continue
            if len(group_ids_by_level[k][v]) < 2:
                continue
            cand = [c for c in (val + test) if np.isclose(float(cond_values[c][k]), v)]
            if not cand:
                continue
            pick = cand[0]
            _move_group_to_train(group_by_case[pick])

    # Keep val/test non-empty without sacrificing train marginal coverage.
    rng = np.random.default_rng(seed + 101)
    for bucket in (val, test):
        if len(bucket) != 0:
            continue
        train_groups = sorted({group_by_case[cid] for cid in train})
        rng.shuffle(train_groups)
        moved = False
        for group_id in train_groups:
            members = [cid for cid in train if group_by_case[cid] == group_id]
            remaining = [cid for cid in train if group_by_case[cid] != group_id]
            if not remaining:
                continue
            if any(
                value not in {float(cond_values[cid][key]) for cid in remaining}
                for key in keys_list
                for value, supporting_groups in group_ids_by_level[key].items()
                if len(supporting_groups) >= 2
            ):
                continue
            for cid in members:
                train.remove(cid)
                bucket.append(cid)
            moved = True
            break
        if not moved:
            raise ValueError(
                "Interpolation split cannot keep train marginal coverage and non-empty val/test "
                "without crossing a condition-tuple group"
            )

    result = {"train": train, "val": val, "test": test}
    if mode_norm == "overlap":
        # Strict overlap requires every held-out marginal level in train.
        # Complete tuples are isolated by combined_groups in both modes.
        missing = []
        for key in keys_list:
            train_levels = {float(cond_values[cid][key]) for cid in train}
            for partition in ("val", "test"):
                levels = {float(cond_values[cid][key]) for cid in result[partition]}
                if absent := sorted(levels - train_levels):
                    missing.append(f"{partition}.{key}={absent}")
        if missing:
            raise ValueError(
                "split.interp_mode=overlap is not feasible: missing_train_marginal_levels:" + ";".join(missing)
            )
    return result


def build_structure_holdout_split(
    case_ids: Sequence[str],
    *,
    structure_groups: Sequence[Hashable],
    seed: int = 0,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> dict[str, list[str]]:
    """Build a real structure holdout with each structure group confined to one partition."""

    groups = list(structure_groups)
    if len(groups) != len(case_ids):
        raise ValueError("structure_groups must have the same length as case_ids")
    if any(str(group).strip() == "" for group in groups):
        raise ValueError("structure_groups must not contain empty values")
    if len(set(groups)) < 3:
        raise ValueError("At least 3 distinct structure groups are required for structure holdout")
    return build_casewise_splits(
        case_ids,
        split_groups=[str(group) for group in groups],
        seed=seed,
        ratios=ratios,
    )
