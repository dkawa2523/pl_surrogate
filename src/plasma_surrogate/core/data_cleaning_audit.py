"""Read-only checks and summaries for declared case inputs."""

from __future__ import annotations

import json
from typing import Any

import numpy as np


def _resolve_required_outputs(
    cases: list[dict[str, Any]],
    required_outputs: list[str] | None,
) -> list[str]:
    if required_outputs:
        return [str(v) for v in required_outputs]
    if not cases:
        return []
    y0 = cases[0].get("y", {})
    if isinstance(y0, dict) and len(y0) > 0:
        return [str(k) for k in y0.keys()]
    return []


def _count_missing_cases(
    cases: list[dict[str, Any]],
    cond_order: list[str],
    *,
    required_outputs: list[str],
) -> dict[str, int]:
    missing = {
        "case_id": 0,
        "cond": 0,
        "axis": 0,
        "y": 0,
        "y_missing_any": 0,
    }
    for key in required_outputs:
        missing[f"y_{key}"] = 0
    for case in cases:
        if "case_id" not in case:
            missing["case_id"] += 1
        cond = case.get("cond")
        if not isinstance(cond, dict):
            missing["cond"] += 1
            continue
        for key in cond_order:
            if key not in cond:
                missing["cond"] += 1
                break
        if "axis" not in case:
            missing["axis"] += 1
        y = case.get("y")
        if not isinstance(y, dict):
            missing["y"] += 1
            continue
        missing_any = False
        for key in required_outputs:
            if key not in y:
                missing[f"y_{key}"] += 1
                missing_any = True
        if missing_any:
            missing["y_missing_any"] += 1
    return missing


def _range_violations(
    cases: list[dict[str, Any]], cond_order: list[str], axis_mode: str, axis_unit: str | None
) -> dict[str, int]:
    violations = {"cond_non_finite": 0, "cond_non_numeric": 0, "axis_non_finite": 0, "axis_out_of_range": 0}
    for case in cases:
        cond = case.get("cond", {})
        vals: list[float] = []
        if isinstance(cond, dict):
            for key in cond_order:
                if key in cond:
                    try:
                        vals.append(float(cond[key]))
                    except (TypeError, ValueError):
                        violations["cond_non_numeric"] += 1
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                violations["cond_non_finite"] += 1
        try:
            axis_val = float(case.get("axis", float("nan")))
        except (TypeError, ValueError):
            axis_val = float("nan")
        if not np.isfinite(axis_val):
            violations["axis_non_finite"] += 1
            continue
        if axis_mode == "steady":
            if abs(axis_val) > 1e-7:
                violations["axis_out_of_range"] += 1
        elif axis_mode == "phase_sincos" or (axis_mode == "time" and axis_unit is None):
            if (axis_val < 0.0) or (axis_val >= 1.0):
                violations["axis_out_of_range"] += 1
    return violations


def _axis_hist(cases: list[dict[str, Any]], axis_mode: str, axis_unit: str | None) -> dict[str, Any]:
    if axis_mode == "time" and axis_unit is not None:
        times = np.asarray([float(c["axis"]) for c in cases if "axis" in c], dtype=np.float64)
        times = times[np.isfinite(times)]
        if not times.size:
            return {"mode": axis_mode, "unit": axis_unit, "bins": [], "counts": []}
        hist, edges = np.histogram(times, bins=10)
        return {"mode": axis_mode, "unit": axis_unit, "bins": edges.tolist(), "counts": hist.tolist()}
    axis_vals = np.asarray([float(c.get("axis", 0.0)) for c in cases], dtype=np.float64)
    if axis_vals.size == 0:
        return {"mode": axis_mode, "bins": [], "counts": []}
    if axis_mode == "steady":
        return {"mode": axis_mode, "bins": [0.0, 1.0], "counts": [int(axis_vals.size)]}
    if axis_mode in {"time", "phase_sincos"}:
        hist, edges = np.histogram(axis_vals, bins=10, range=(0.0, 1.0))
        return {"mode": axis_mode, "bins": [float(v) for v in edges.tolist()], "counts": [int(v) for v in hist.tolist()]}
    hist, edges = np.histogram(axis_vals, bins=10)
    return {"mode": axis_mode, "bins": [float(v) for v in edges.tolist()], "counts": [int(v) for v in hist.tolist()]}


def _duplicate_case_keys(cases: list[dict[str, Any]], cond_order: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    for case in cases:
        cond = case.get("cond", {})
        cond_payload = {}
        if isinstance(cond, dict):
            for key in cond_order:
                if key in cond:
                    try:
                        cond_payload[key] = float(cond[key])
                    except (TypeError, ValueError):
                        cond_payload[key] = str(cond[key])
        key_payload = {
            "cond": cond_payload,
            "axis": float(case.get("axis", 0.0)),
            "structure": str(case.get("structure_npz", case.get("geom_id", ""))),
            "trajectory": str(case.get("trajectory_id", case.get("base_case_id", ""))),
        }
        key = json.dumps(key_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        counts[key] = counts.get(key, 0) + 1
    return sorted([key for key, count in counts.items() if count > 1])


def _cond_range_summary(cases: list[dict[str, Any]], cond_order: list[str]) -> dict[str, dict[str, float | None]]:
    summary: dict[str, dict[str, float | None]] = {}
    for key in cond_order:
        vals: list[float] = []
        for case in cases:
            cond = case.get("cond", {})
            if isinstance(cond, dict) and key in cond:
                try:
                    val = float(cond[key])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(val):
                    vals.append(val)
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            summary[key] = {"min": float(np.min(arr)), "max": float(np.max(arr))}
        else:
            summary[key] = {"min": None, "max": None}
    return summary


def _target_coverage(cases: list[dict[str, Any]], outputs: list[str]) -> dict[str, Any]:
    """Inspect raw teachers without guessing a physical or observation domain."""
    rows: list[dict[str, Any]] = []
    shapes: dict[str, tuple[int, ...]] = {}
    for case in cases:
        fields = case.get("y")
        if not isinstance(fields, dict):
            continue
        for name in outputs:
            if name not in fields:
                continue
            row: dict[str, Any] = {"case_id": str(case.get("case_id", "")), "target": name}
            try:
                values = np.asarray(fields[name])
                row.update(dtype=str(values.dtype), shape=list(values.shape), total_count=int(values.size))
                errors = []
                if values.ndim != 2 or not values.size:
                    errors.append("expected_nonempty_2d_field")
                if values.dtype.kind not in "fiu":
                    errors.append("expected_real_numeric_dtype")
                if name in shapes and values.shape != shapes[name]:
                    errors.append("inconsistent_target_shape")
                shapes.setdefault(name, values.shape)
                row["errors"] = errors
                if values.dtype.kind in "fiu":
                    row.update(
                        finite_count=int(np.count_nonzero(np.isfinite(values))),
                        nan_count=int(np.count_nonzero(np.isnan(values))),
                        positive_infinity_count=int(np.count_nonzero(np.isposinf(values))),
                        negative_infinity_count=int(np.count_nonzero(np.isneginf(values))),
                        nonfinite_count=int(np.count_nonzero(~np.isfinite(values))),
                    )
            except (ValueError, TypeError) as exc:
                row["errors"] = [f"invalid_array: {exc}"]
            rows.append(row)
    return {
        "scope": "raw_arrays",
        "active_domain_validity": "unverified",
        "reason": "support_not_selected; preprocessing validates the selected training domain",
        "fields": rows,
    }


def run_data_audit(
    cases: list[dict[str, Any]],
    cond_order: list[str],
    axis_mode: str,
    required_outputs: list[str] | None = None,
    *,
    axis_unit: str | None = None,
) -> dict[str, Any]:
    req_outputs = _resolve_required_outputs(cases, required_outputs)
    missing = _count_missing_cases(cases, cond_order, required_outputs=req_outputs)
    violations = _range_violations(cases, cond_order, axis_mode, axis_unit)
    coverage = _target_coverage(cases, req_outputs)
    invalid = any(missing.values()) or any(violations.values()) or any(row["errors"] for row in coverage["fields"])
    needs_review = any(row.get("nonfinite_count", 0) for row in coverage["fields"])
    return {
        "n_cases": int(len(cases)),
        "status": "invalid" if invalid else "needs_review" if needs_review else "succeeded",
        "target_coverage": coverage,
        "missing_counts": missing,
        "range_violations": violations,
        "axis_hist": _axis_hist(cases, axis_mode, axis_unit),
        "duplicate_case_keys": _duplicate_case_keys(cases, cond_order),
        "cond_range_summary": _cond_range_summary(cases, cond_order),
        "required_outputs": req_outputs,
    }
