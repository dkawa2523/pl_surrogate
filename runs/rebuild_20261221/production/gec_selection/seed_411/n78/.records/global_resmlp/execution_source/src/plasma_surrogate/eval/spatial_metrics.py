"""Spatial error and distribution metric builders."""

from __future__ import annotations

from typing import Any

import json

import numpy as np

from plasma_surrogate.preprocessing.scalers import transform_target_with_artifact

from plasma_surrogate.core.spatial_regions import (
    align_bhw_batch,
    to_bhw,
    build_region_masks,
    normalize_region_by_var,
    target_region_for_var,
)
from plasma_surrogate.eval.metrics import metric_mask, r2, rmse, selected_pairs


def evaluation_regions(
    *,
    n_cases: int,
    mask_plasma: np.ndarray | None,
    distance_signed: np.ndarray | None,
    distance_any: np.ndarray | None,
    bc_dir_mask: np.ndarray | None,
    wafer_mask: np.ndarray | None,
    boundary_type_breakdown: bool,
    region_band_cfg: dict[str, Any] | None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Use the same case-aligned bands in the leaderboard and spatial tables."""
    if distance_signed is None and (mask_plasma is None or distance_any is None):
        return {}, {}

    reference = distance_signed if distance_signed is not None else distance_any
    shape = np.shape(reference)[-2:]

    def aligned(values: np.ndarray | None, key: str) -> np.ndarray | None:
        if values is None:
            return None
        arr = align_bhw_batch(values, batch_size=n_cases, key=key)
        if arr.shape[1:] != shape:
            raise ValueError(f"{key} grid mismatch: expected {shape}, got {arr.shape[1:]}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{key} must contain finite values")
        return arr

    cfg = region_band_cfg or {}
    boundary = float(cfg.get("boundary_in_px", 2.0))
    deep = float(cfg.get("deep_plasma_px", 10.0))
    signed = aligned(distance_signed, "distance_signed")
    distance = aligned(distance_any, "distance_any") if signed is None else None
    regions = build_region_masks(
        mask_plasma=aligned(mask_plasma, "mask_plasma"),
        distance_any=distance,
        distance_signed=signed,
        mode=str(cfg.get("mode", "fixed_px")).strip().lower(),
        boundary_in_px=boundary,
        mid_plasma_px=deep,
        deep_plasma_px=deep,
        boundary_q=float(cfg.get("boundary_q", 0.15)),
        deep_q=float(cfg.get("deep_q", 0.70)),
    )
    if not boundary_type_breakdown:
        return regions, {}

    # Classify the selected band, including any case-specific quantile cut.
    band = regions["boundary_in"]
    bc = np.zeros_like(band) if bc_dir_mask is None else band & (aligned(bc_dir_mask, "bc_dir_mask") > 0.5)
    wafer = np.zeros_like(band) if wafer_mask is None else band & (aligned(wafer_mask, "wafer_mask") > 0.5)
    return regions, {"interface": band & ~(bc | wafer), "bc_dir": bc, "wafer": wafer}


def _case_keys(case_ids: list[str] | None, n_cases: int) -> list[str]:
    if case_ids is None:
        return [str(index) for index in range(n_cases)]
    if len(case_ids) != n_cases:
        raise ValueError(f"case_ids must align with the evaluated fields: expected {n_cases}, got {len(case_ids)}")
    return [str(value) for value in case_ids]


def _region_errors(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    pair = selected_pairs(truth, pred, mask)
    return {"n_points": float(np.count_nonzero(mask)), "rmse": rmse(*pair), "r2": r2(*pair)}


def build_spatial_error_rows(
    *,
    pred_eval: dict[str, np.ndarray],
    true_eval: dict[str, np.ndarray],
    mask_plasma: np.ndarray | None,
    distance_signed: np.ndarray | None,
    distance_any: np.ndarray | None = None,
    bc_dir_mask: np.ndarray | None = None,
    wafer_mask: np.ndarray | None = None,
    boundary_type_breakdown: bool = False,
    vars_for_summary: list[str] | None = None,
    case_ids: list[str] | None = None,
    region_band_cfg: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute pooled errors and individual case errors on identical masks."""
    targets = [name for name in (true_eval if vars_for_summary is None else vars_for_summary)
               if name in true_eval and name in pred_eval]
    if not targets:
        return [], []
    first = np.asarray(true_eval[targets[0]])
    n_cases = len(first) if first.ndim > 2 else 1
    case_keys = _case_keys(case_ids, n_cases)
    regions, types = evaluation_regions(
        n_cases=n_cases, mask_plasma=mask_plasma, distance_signed=distance_signed, distance_any=distance_any,
        bc_dir_mask=bc_dir_mask, wafer_mask=wafer_mask,
        boundary_type_breakdown=boundary_type_breakdown, region_band_cfg=region_band_cfg,
    )
    if not regions:
        return [], []
    summary = []
    cases = [[] for _ in case_keys]
    for name in targets:
        truth, pred = np.asarray(true_eval[name]), np.asarray(pred_eval[name])
        if truth.ndim == pred.ndim == 2:
            truth, pred = truth[None], pred[None]
        for region in ("boundary_in", "plasma_mid", "plasma_deep", "chamber_near", "chamber_far", "all_plasma"):
            masks = types if types and region == "boundary_in" else {"na": regions[region]}
            for boundary_type, mask in masks.items():
                labels = {"var": name, "region": region, "boundary_type": boundary_type}
                summary.append({**labels, **_region_errors(truth, pred, mask)})
                for index, key in enumerate(case_keys):
                    cases[index].append({
                        "case_id": key, "case_index": float(index), **labels,
                        **_region_errors(truth[index], pred[index], mask[index]),
                    })
    return summary, [row for case in cases for row in case]


def _mask_as_nhw(mask: np.ndarray | None, *, n_cases: int, shape: tuple[int, int]) -> np.ndarray:
    if mask is None:
        return np.ones((n_cases, *shape), dtype=bool)
    return metric_mask(mask, (n_cases, *shape))


def _safe_rel_abs(pred: float, true: float) -> float:
    p = float(pred)
    t = float(true)
    if not np.isfinite(p) or not np.isfinite(t):
        return float("nan")
    return float(abs(p - t) / abs(t)) if t != 0.0 else float("nan")


def _masked_flat(true_field: np.ndarray, pred_field: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    active = np.asarray(mask, dtype=bool)
    return np.asarray(true_field[active], dtype=np.float64), np.asarray(pred_field[active], dtype=np.float64)


def _peak_location(field: np.ndarray, mask: np.ndarray) -> tuple[float, float] | None:
    active = np.asarray(mask, dtype=bool) & np.isfinite(field)
    if not np.any(active):
        return None
    masked = np.where(active, np.asarray(field, dtype=np.float64), -np.inf)
    y, x = np.unravel_index(int(np.argmax(masked)), masked.shape)
    return float(y), float(x)


def _center_of_mass(field: np.ndarray, mask: np.ndarray) -> tuple[float, float] | None:
    active = np.asarray(mask, dtype=bool) & np.isfinite(field)
    if not np.any(active):
        return None
    vals = np.where(active, np.maximum(np.asarray(field, dtype=np.float64), 0.0), 0.0)
    denom = float(np.sum(vals))
    if denom <= 0.0:
        vals = np.where(active, np.abs(np.asarray(field, dtype=np.float64)), 0.0)
        denom = float(np.sum(vals))
    if denom <= 0.0:
        return None
    yy, xx = np.indices(vals.shape, dtype=np.float64)
    return float(np.sum(yy * vals) / denom), float(np.sum(xx * vals) / denom)


def _profile_rmse(true_field: np.ndarray, pred_field: np.ndarray, mask: np.ndarray, *, reduce_axis: int) -> float:
    active = np.asarray(mask, dtype=bool) & np.isfinite(true_field) & np.isfinite(pred_field)
    counts = np.sum(active, axis=reduce_axis).astype(np.float64)
    valid = counts > 0.0
    if not np.any(valid):
        return float("nan")
    true_sum = np.sum(
        np.where(active, np.asarray(true_field, dtype=np.float64), 0.0), axis=reduce_axis
    )
    pred_sum = np.sum(
        np.where(active, np.asarray(pred_field, dtype=np.float64), 0.0), axis=reduce_axis
    )
    true_prof = true_sum[valid] / counts[valid]
    pred_prof = pred_sum[valid] / counts[valid]
    return float(np.sqrt(np.mean((pred_prof - true_prof) ** 2)))


def _grad_rmse(true_field: np.ndarray, pred_field: np.ndarray, mask: np.ndarray) -> float:
    active = np.asarray(mask, dtype=bool)
    if min(active.shape) < 2:
        return float("nan")
    stencils = active.copy()
    stencils[1:-1, :] &= active[:-2, :] & active[2:, :]
    stencils[:, 1:-1] &= active[:, :-2] & active[:, 2:]
    stencils[0, :] &= active[1, :]
    stencils[-1, :] &= active[-2, :]
    stencils[:, 0] &= active[:, 1]
    stencils[:, -1] &= active[:, -2]
    if not np.any(stencils):
        return float("nan")
    true_y, true_x = np.gradient(np.asarray(true_field, dtype=np.float64), edge_order=1)
    pred_y, pred_x = np.gradient(np.asarray(pred_field, dtype=np.float64), edge_order=1)
    err2 = (pred_y - true_y) ** 2 + (pred_x - true_x) ** 2
    return float(np.sqrt(np.mean(err2[stencils])))


def _top_fraction_rmse(true_field: np.ndarray, pred_field: np.ndarray, mask: np.ndarray, *, fraction: float) -> float:
    true_vals, _ = _masked_flat(true_field, pred_field, mask)
    if true_vals.size == 0:
        return float("nan")
    frac = float(np.clip(fraction, 1.0e-6, 1.0))
    threshold = float(np.percentile(true_vals, 100.0 * (1.0 - frac)))
    active = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(true_field)
        & np.isfinite(pred_field)
        & (np.asarray(true_field, dtype=np.float64) >= threshold)
    )
    if not np.any(active):
        return float("nan")
    err = np.asarray(pred_field, dtype=np.float64)[active] - np.asarray(true_field, dtype=np.float64)[active]
    return float(np.sqrt(np.mean(err * err)))


def _shape_corr(true_vals: np.ndarray, pred_vals: np.ndarray) -> float:
    if true_vals.size < 2 or pred_vals.size < 2:
        return float("nan")
    t_std = float(np.std(true_vals))
    p_std = float(np.std(pred_vals))
    if t_std == 0.0 or p_std == 0.0:
        return float("nan")
    return float(np.corrcoef(true_vals, pred_vals)[0, 1])


def _relative_l2(true_vals: np.ndarray, pred_vals: np.ndarray) -> float:
    true64 = np.asarray(true_vals, dtype=np.float64)
    pred64 = np.asarray(pred_vals, dtype=np.float64)
    denominator = float(np.linalg.norm(true64))
    return float(np.linalg.norm(pred64 - true64) / denominator) if denominator > 0.0 else float("nan")


def _gradient_relative_l2(true_field: np.ndarray, pred_field: np.ndarray, mask: np.ndarray) -> float:
    numer = 0.0
    denom = 0.0
    active = np.asarray(mask, dtype=bool)
    for axis in (0, 1):
        pair_mask = (active[1:, :] & active[:-1, :]) if axis == 0 else (active[:, 1:] & active[:, :-1])
        true_diff = np.diff(np.asarray(true_field, dtype=np.float64), axis=axis)[pair_mask]
        pred_diff = np.diff(np.asarray(pred_field, dtype=np.float64), axis=axis)[pair_mask]
        numer += float(np.sum((pred_diff - true_diff) ** 2))
        denom += float(np.sum(true_diff**2))
    return float(np.sqrt(numer / denom)) if denom > 0.0 else float("nan")


def _masked_pool2d(field: np.ndarray, mask: np.ndarray, *, scale: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = field.shape
    h_eff = (h // scale) * scale
    w_eff = (w // scale) * scale
    if h_eff <= 0 or w_eff <= 0:
        return np.empty((0, 0), dtype=np.float64), np.empty((0, 0), dtype=bool)
    values = np.asarray(field[:h_eff, :w_eff], dtype=np.float64).reshape(h_eff // scale, scale, w_eff // scale, scale)
    weights = np.asarray(mask[:h_eff, :w_eff], dtype=np.float64).reshape(h_eff // scale, scale, w_eff // scale, scale)
    denom = np.sum(weights, axis=(1, 3))
    pooled = np.sum(np.where(weights > 0, values, 0.0), axis=(1, 3)) / np.maximum(denom, 1.0)
    return pooled, denom > 0.0


def build_spatial_distribution_by_case_rows(
    *,
    pred_eval: dict[str, np.ndarray],
    true_eval: dict[str, np.ndarray],
    mask_plasma: np.ndarray | None,
    vars_for_summary: list[str] | None = None,
    case_ids: list[str] | None = None,
    region_by_var: dict[str, str] | None = None,
    top_fraction: float = 0.10,
    target_transforms: dict[str, Any] | None = None,
    target_scalers: dict[str, Any] | None = None,
) -> list[dict[str, float | str]]:
    """Build case-level distribution-shape metrics beyond pointwise R2/RMSE."""

    target_vars = [str(v) for v in (vars_for_summary or sorted(set(pred_eval.keys()) & set(true_eval.keys())))]
    region_by_var = normalize_region_by_var(
        region_by_var,
        target_vars=target_vars,
        key_name="eval.diagnostics.distribution.region_by_var",
    )
    rows: list[dict[str, float | str]] = []
    for name in target_vars:
        if name not in true_eval or name not in pred_eval:
            continue
        true_arr = to_bhw(true_eval[name], key=f"true_eval[{name}]")
        pred_arr = to_bhw(pred_eval[name], key=f"pred_eval[{name}]")
        if true_arr.shape != pred_arr.shape:
            raise ValueError(f"distribution metric shape mismatch for {name}: {true_arr.shape} vs {pred_arr.shape}")
        n_cases = int(true_arr.shape[0])
        h, w = int(true_arr.shape[1]), int(true_arr.shape[2])
        target_region = target_region_for_var(region_by_var, name)
        masks = (
            np.ones((n_cases, h, w), dtype=bool)
            if target_region == "all_domain"
            else _mask_as_nhw(mask_plasma, n_cases=n_cases, shape=(h, w))
        )
        case_keys = _case_keys(case_ids, n_cases)
        for case_idx in range(n_cases):
            t = np.asarray(true_arr[case_idx], dtype=np.float64)
            p = np.asarray(pred_arr[case_idx], dtype=np.float64)
            m = masks[case_idx]
            t_vals, p_vals = _masked_flat(t, p, m)
            n_points = int(t_vals.size)
            invalid_reason = (
                "empty_region" if n_points == 0 else
                "nonfinite_active_values" if not (np.all(np.isfinite(t_vals)) and np.all(np.isfinite(p_vals))) else ""
            )
            if invalid_reason:
                rows.append(
                    {
                        "case_id": str(case_keys[case_idx]),
                        "case_index": float(case_idx),
                        "var": str(name),
                        "target_region": str(target_region),
                        "n_points": float(n_points),
                        "unavailable_reason": invalid_reason,
                        "metric_unavailable_reasons": json.dumps({"all_metrics": invalid_reason}),
                        "integral_true": float("nan"),
                        "integral_pred": float("nan"),
                        "integral_rel_error": float("nan"),
                        "p95_true": float("nan"),
                        "p95_pred": float("nan"),
                        "p95_rel_error": float("nan"),
                        "p99_true": float("nan"),
                        "p99_pred": float("nan"),
                        "p99_rel_error": float("nan"),
                        "peak_location_error_px": float("nan"),
                        "center_of_mass_error_px": float("nan"),
                        "profile_rmse_r": float("nan"),
                        "profile_rmse_z": float("nan"),
                        "grad_rmse": float("nan"),
                        "top10_rmse": float("nan"),
                        "shape_corr": float("nan"),
                        "distribution_error_score": float("nan"),
                        "physical_rel_l2": float("nan"),
                        "gradient_rel_l2": float("nan"),
                        "multiscale_rel_l2_s2": float("nan"),
                        "multiscale_rel_l2_s4": float("nan"),
                        "mean_rel_error": float("nan"),
                        "physical_bound_fraction": float("nan"),
                        "transformed_huber": float("nan"),
                    }
                )
                continue
            integral_true = float(np.sum(t_vals))
            integral_pred = float(np.sum(p_vals))
            p95_true = float(np.percentile(t_vals, 95.0))
            p95_pred = float(np.percentile(p_vals, 95.0))
            p99_true = float(np.percentile(t_vals, 99.0))
            p99_pred = float(np.percentile(p_vals, 99.0))
            peak_t = _peak_location(t, m)
            peak_p = _peak_location(p, m)
            peak_err = (
                float(np.hypot(float(peak_p[0]) - float(peak_t[0]), float(peak_p[1]) - float(peak_t[1])))
                if peak_t is not None and peak_p is not None
                else float("nan")
            )
            com_t = _center_of_mass(t, m)
            com_p = _center_of_mass(p, m)
            com_err = (
                float(np.hypot(float(com_p[0]) - float(com_t[0]), float(com_p[1]) - float(com_t[1])))
                if com_t is not None and com_p is not None
                else float("nan")
            )
            profile_r = _profile_rmse(t, p, m, reduce_axis=0)
            profile_z = _profile_rmse(t, p, m, reduce_axis=1)
            grad = _grad_rmse(t, p, m)
            top_rmse = _top_fraction_rmse(t, p, m, fraction=top_fraction)
            corr = _shape_corr(t_vals, p_vals)
            physical_rel_l2 = _relative_l2(t_vals, p_vals)
            gradient_rel_l2 = _gradient_relative_l2(t, p, m)
            multiscale_errors: dict[int, float] = {}
            for scale in (2, 4):
                t_pool, pool_mask = _masked_pool2d(t, m, scale=scale)
                p_pool, _ = _masked_pool2d(p, m, scale=scale)
                multiscale_errors[scale] = _relative_l2(
                    t_pool[pool_mask],
                    p_pool[pool_mask],
                )
            true_mean = float(np.mean(t_vals))
            pred_mean = float(np.mean(p_vals))
            mean_rel_error = _safe_rel_abs(pred_mean, true_mean)
            transform_spec = dict((target_transforms or {}).get(name, {}) or {})
            if transform_spec:
                true_transformed = transform_target_with_artifact(
                    t,
                    var=name,
                    scaler_artifact=dict((target_scalers or {}).get(name, {}) or {}),
                    transform_artifact=transform_spec,
                )
                pred_transformed = transform_target_with_artifact(
                    p,
                    var=name,
                    scaler_artifact=dict((target_scalers or {}).get(name, {}) or {}),
                    transform_artifact=transform_spec,
                )
                transformed_error = np.abs(pred_transformed[m] - true_transformed[m])
                transformed_huber = float(
                    np.mean(np.where(transformed_error <= 1.0, 0.5 * transformed_error**2, transformed_error - 0.5))
                )
            else:
                transformed_huber = float("nan")
            clip_spec = dict(transform_spec.get("clip", {}) or {})
            if str(clip_spec.get("mode", "none")).strip().lower() == "physical_bounds":
                lo, hi = float(clip_spec["min"]), float(clip_spec["max"])
                tolerance = abs(hi - lo) * 1.0e-6
                physical_bound_fraction = float(np.mean((p_vals <= lo + tolerance) | (p_vals >= hi - tolerance)))
            else:
                physical_bound_fraction = float("nan")
            true_std = float(np.std(t_vals))
            top_nrmse = float(top_rmse / true_std) if np.isfinite(top_rmse) and true_std > 0.0 else float("nan")
            score_parts = [
                _safe_rel_abs(integral_pred, integral_true),
                _safe_rel_abs(p99_pred, p99_true),
                top_nrmse,
                float(peak_err / max(h, w)) if np.isfinite(peak_err) else float("nan"),
                float(com_err / max(h, w)) if np.isfinite(com_err) else float("nan"),
                float(max(0.0, 1.0 - corr)) if np.isfinite(corr) else float("nan"),
            ]
            finite_parts = [v for v in score_parts if np.isfinite(float(v))]
            row = {
                "case_id": str(case_keys[case_idx]),
                "case_index": float(case_idx),
                "var": str(name),
                "target_region": str(target_region),
                "n_points": float(n_points),
                "integral_true": integral_true,
                "integral_pred": integral_pred,
                "integral_rel_error": _safe_rel_abs(integral_pred, integral_true),
                "p95_true": p95_true,
                "p95_pred": p95_pred,
                "p95_rel_error": _safe_rel_abs(p95_pred, p95_true),
                "p99_true": p99_true,
                "p99_pred": p99_pred,
                "p99_rel_error": _safe_rel_abs(p99_pred, p99_true),
                "peak_location_error_px": peak_err,
                "center_of_mass_error_px": com_err,
                "profile_rmse_r": profile_r,
                "profile_rmse_z": profile_z,
                "grad_rmse": grad,
                "top10_rmse": top_rmse,
                "shape_corr": corr,
                "distribution_error_score": float(np.mean(finite_parts)) if len(finite_parts) == len(score_parts) else float("nan"),
                "physical_rel_l2": physical_rel_l2,
                "gradient_rel_l2": gradient_rel_l2,
                "multiscale_rel_l2_s2": multiscale_errors[2],
                "multiscale_rel_l2_s4": multiscale_errors[4],
                "mean_rel_error": mean_rel_error,
                "physical_bound_fraction": physical_bound_fraction,
                "transformed_huber": transformed_huber,
            }
            reasons = {
                "integral_rel_error": "zero_truth_integral",
                "p95_rel_error": "zero_truth_percentile",
                "p99_rel_error": "zero_truth_percentile",
                "physical_rel_l2": "zero_truth_norm",
                "gradient_rel_l2": "zero_truth_gradient_norm_or_no_neighbor_pairs",
                "multiscale_rel_l2_s2": "empty_coarse_region_or_zero_truth_norm",
                "multiscale_rel_l2_s4": "empty_coarse_region_or_zero_truth_norm",
                "mean_rel_error": "zero_truth_mean",
                "physical_bound_fraction": "physical_bounds_not_configured",
                "transformed_huber": "transform_not_configured_or_nonfinite_transform",
                "shape_corr": "constant_or_insufficient_field",
                "center_of_mass_error_px": "zero_field_mass",
                "grad_rmse": "no_finite_in_domain_gradient_stencil",
                "distribution_error_score": "undefined_distribution_component",
            }
            row["unavailable_reason"] = ""
            row["metric_unavailable_reasons"] = json.dumps({
                key: reasons.get(key, "undefined_for_active_region")
                for key, value in row.items()
                if isinstance(value, float) and not np.isfinite(value)
            }, sort_keys=True)
            rows.append(row)
    return rows


def build_spatial_distribution_summary_rows(
    by_case_rows: list[dict[str, float | str]],
) -> list[dict[str, float | str]]:
    metric_names = [
        "integral_rel_error",
        "p95_rel_error",
        "p99_rel_error",
        "peak_location_error_px",
        "center_of_mass_error_px",
        "profile_rmse_r",
        "profile_rmse_z",
        "grad_rmse",
        "top10_rmse",
        "shape_corr",
        "distribution_error_score",
        "physical_rel_l2",
        "gradient_rel_l2",
        "multiscale_rel_l2_s2",
        "multiscale_rel_l2_s4",
        "mean_rel_error",
        "physical_bound_fraction",
        "transformed_huber",
    ]
    rows: list[dict[str, float | str]] = []
    vars_seen = sorted({str(r.get("var", "")) for r in by_case_rows if str(r.get("var", ""))})
    for name in vars_seen:
        var_rows = [r for r in by_case_rows if str(r.get("var", "")) == name]
        regions_seen = sorted({str(r.get("target_region", "")) for r in var_rows if str(r.get("target_region", ""))})
        row: dict[str, float | str] = {
            "var": name,
            "target_region": regions_seen[0] if len(regions_seen) == 1 else "|".join(regions_seen),
            "n_cases": float(len(var_rows)),
        }
        for metric_name in metric_names:
            values = np.asarray(
                [float(r.get(metric_name, float("nan"))) for r in var_rows if np.isfinite(float(r.get(metric_name, float("nan"))))],
                dtype=np.float64,
            )
            row[f"{metric_name}_n_valid"] = float(values.size)
            if values.size == 0:
                row[f"{metric_name}_mean"] = float("nan")
                row[f"{metric_name}_median"] = float("nan")
                row[f"{metric_name}_p90"] = float("nan")
                row[f"{metric_name}_max"] = float("nan")
                continue
            row[f"{metric_name}_mean"] = float(np.mean(values))
            row[f"{metric_name}_median"] = float(np.median(values))
            row[f"{metric_name}_p90"] = float(np.percentile(values, 90.0))
            row[f"{metric_name}_max"] = float(np.max(values))
        rows.append(row)
    return rows


def build_structure_residual_correlation_rows(
    *,
    pred_eval: dict[str, np.ndarray],
    true_eval: dict[str, np.ndarray],
    structure_features: dict[str, np.ndarray],
    mask_plasma: np.ndarray | None,
    case_ids: list[str] | None = None,
) -> list[dict[str, float | str]]:
    """Correlate residual-gradient magnitude with structure-feature gradients."""

    common_targets = sorted(set(pred_eval) & set(true_eval))
    if not common_targets or not structure_features:
        return []
    reference = to_bhw(true_eval[common_targets[0]], key="true_eval")
    n_cases, h, w = reference.shape
    masks = _mask_as_nhw(mask_plasma, n_cases=n_cases, shape=(h, w))
    case_keys = _case_keys(case_ids, n_cases)
    ignored = {"x", "y", "mask_plasma", "valid_field_mask", "outside_mask"}
    rows: list[dict[str, float | str]] = []
    for feature_name, raw_feature in sorted(structure_features.items()):
        if feature_name in ignored:
            continue
        feature = to_bhw(raw_feature, key=f"structure_features[{feature_name}]")
        if int(feature.shape[0]) == 1 and n_cases > 1:
            feature = np.repeat(feature, n_cases, axis=0)
        if feature.shape != (n_cases, h, w):
            raise ValueError(
                f"structure feature shape mismatch for {feature_name}: expected={(n_cases, h, w)}, got={feature.shape}"
            )
        for target_name in common_targets:
            true_arr = to_bhw(true_eval[target_name], key=f"true_eval[{target_name}]")
            pred_arr = to_bhw(pred_eval[target_name], key=f"pred_eval[{target_name}]")
            for case_idx in range(n_cases):
                residual = np.asarray(pred_arr[case_idx] - true_arr[case_idx], dtype=np.float64)
                res_y, res_x = np.gradient(residual, edge_order=1)
                feat_y, feat_x = np.gradient(np.asarray(feature[case_idx], dtype=np.float64), edge_order=1)
                res_mag = np.hypot(res_y, res_x)
                feat_mag = np.hypot(feat_y, feat_x)
                active = masks[case_idx] & np.isfinite(res_mag) & np.isfinite(feat_mag)
                correlation = _shape_corr(res_mag[active], feat_mag[active]) if np.any(active) else float("nan")
                rows.append(
                    {
                        "case_id": case_keys[case_idx],
                        "case_index": float(case_idx),
                        "var": target_name,
                        "feature": feature_name,
                        "residual_gradient_feature_correlation": correlation,
                        "absolute_correlation": abs(correlation) if np.isfinite(correlation) else float("nan"),
                    }
                )
    return rows


__all__ = [
    "build_spatial_distribution_by_case_rows",
    "build_spatial_distribution_summary_rows",
    "build_spatial_error_rows",
    "evaluation_regions",
    "build_structure_residual_correlation_rows",
]
