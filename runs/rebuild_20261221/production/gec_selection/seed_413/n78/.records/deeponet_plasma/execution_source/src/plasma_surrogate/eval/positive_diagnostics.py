"""Positive-target evaluation diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.core.spatial_regions import to_bhw
from plasma_surrogate.eval.spatial_metrics import _mask_as_nhw


def positive_targets_from_schema(target_role_schema: dict[str, Any] | None) -> set[str]:
    schema = dict(target_role_schema or {})
    positive = schema.get("positive_targets")
    if isinstance(positive, list):
        return {str(v) for v in positive if str(v).strip()}
    targets = schema.get("targets", [])
    if not isinstance(targets, list):
        return set()
    out: set[str] = set()
    for entry in targets:
        if not isinstance(entry, dict):
            continue
        target_id = str(entry.get("id", "")).strip()
        if target_id and entry.get("positive") is True:
            out.add(target_id)
    return out


def positive_diagnostic_columns(
    *,
    pred_eval: dict[str, np.ndarray],
    target_role_schema: dict[str, Any] | None,
    mask: np.ndarray | None = None,
) -> tuple[dict[str, float | str], dict[str, float], dict[str, float]]:
    violation_rate: dict[str, float] = {}
    negative_min: dict[str, float] = {}
    columns: dict[str, float | str] = {}
    for name in sorted(positive_targets_from_schema(target_role_schema)):
        if name not in pred_eval:
            columns[f"positive_diagnostic_unavailable_reason_{name}"] = "missing_prediction_target"
            continue
        arr = to_bhw(pred_eval[name], key=name)
        active = _mask_as_nhw(mask, n_cases=arr.shape[0], shape=arr.shape[-2:])
        vals = np.asarray(arr[active], dtype=np.float64)
        n_nonfinite = int(np.count_nonzero(~np.isfinite(vals)))
        columns[f"positive_active_count_{name}"] = int(vals.size)
        columns[f"positive_nonfinite_count_{name}"] = n_nonfinite
        if not vals.size or n_nonfinite:
            columns[f"positive_diagnostic_unavailable_reason_{name}"] = (
                "empty_selected_region" if not vals.size else "nonfinite_active_prediction"
            )
            rate = min_value = float("nan")
        else:
            rate = float(np.mean(vals < 0.0))
            min_value = float(np.min(vals))
        violation_rate[name] = rate
        negative_min[name] = min_value
        columns[f"positive_violation_rate_{name}"] = rate
        columns[f"negative_min_{name}"] = min_value
    return columns, violation_rate, negative_min


__all__ = ["positive_diagnostic_columns", "positive_targets_from_schema"]
