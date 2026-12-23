"""Evaluate physical-space changes between explicitly chosen held-out cases."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.eval.metrics import rmse


def validate_case_pairs(raw: object, case_ids: list[str], *, config_key: str) -> list[tuple[str, str]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{config_key} must be a nonempty list of reference and variant case IDs")
    held_out = set(case_ids)
    seen: set[frozenset[str]] = set()
    pairs = []
    for index, pair in enumerate(raw):
        name = f"{config_key}[{index}]"
        if not isinstance(pair, dict) or pair.keys() != {"reference", "variant"}:
            raise ValueError(f"{name} must specify reference and variant")
        reference, variant = pair["reference"], pair["variant"]
        if not isinstance(reference, str) or not isinstance(variant, str) or reference == variant:
            raise ValueError(f"{name} requires two distinct case IDs")
        members = frozenset((reference, variant))
        if unknown := members - held_out:
            raise ValueError(f"{name} cases must be in the test partition; missing={sorted(unknown)}")
        if members in seen:
            raise ValueError(f"{name} repeats a case pair")
        seen.add(members)
        pairs.append((reference, variant))
    return pairs


def _difference_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    if not (np.isfinite(truth).all() and np.isfinite(prediction).all()):
        return {"rmse": None, "relative_l2": None, "undefined_reason": "nonfinite_values"}
    error = rmse(truth, prediction)
    truth_rms = rmse(truth, np.zeros_like(truth))
    if not (np.isfinite(error) and np.isfinite(truth_rms)):
        return {"rmse": None, "relative_l2": None, "undefined_reason": "nonfinite_metric"}
    if truth_rms == 0.0:
        return {"rmse": error, "relative_l2": None, "truth_delta_rms": truth_rms, "undefined_reason": "zero_truth_difference"}
    return {"rmse": error, "relative_l2": error / truth_rms, "truth_delta_rms": truth_rms}


def evaluate_case_pairs(
    *,
    case_pairs: list[tuple[str, str]],
    case_ids: list[str],
    target_vars: list[str],
    spatial_shape: tuple[int, int],
    true_eval: dict[str, np.ndarray],
    pred_eval: dict[str, np.ndarray],
    mask_plasma: np.ndarray | None,
) -> dict[str, Any]:
    """Use variant minus reference on the common grid and in both cases' region."""
    shape = (len(case_ids), *spatial_shape)
    mask = None if mask_plasma is None else np.asarray(mask_plasma)
    if mask is not None:
        if mask.shape not in {spatial_shape, shape} or not np.isfinite(mask).all():
            raise ValueError(f"Case-pair plasma mask must be finite and shaped {spatial_shape} or {shape}")
        mask = np.broadcast_to(mask > 0.5, shape)
    case_rows = {case_id: i for i, case_id in enumerate(case_ids)}
    rows = []
    for reference, variant in case_pairs:
        left, right = case_rows[reference], case_rows[variant]
        active = np.ones(spatial_shape, dtype=bool) if mask is None else (mask[left] & mask[right])
        active_count = int(active.sum())
        targets = {}
        for name in target_vars:
            if name not in true_eval or name not in pred_eval:
                reason = "missing_truth" if name not in true_eval else "missing_prediction"
            elif not active_count:
                reason = "empty_intersection"
            else:
                deltas = []
                for field in (true_eval[name], pred_eval[name]):
                    values = np.asarray(field)
                    if values.shape == (shape[0], 1, *spatial_shape):
                        values = values[:, 0]
                    if values.shape != shape:
                        raise ValueError(f"Case-pair field {name!r} must be shaped {shape}, with an optional singleton channel")
                    deltas.append(values[right][active].astype(np.float64) - values[left][active].astype(np.float64))
                targets[name] = _difference_metrics(*deltas)
                continue
            targets[name] = {"rmse": None, "relative_l2": None, "undefined_reason": reason}
        rows.append({"reference": reference, "variant": variant, "active_cells": active_count, "targets": targets})
    return {"region": "all_domain" if mask is None else "plasma_intersection", "pairs": rows}
