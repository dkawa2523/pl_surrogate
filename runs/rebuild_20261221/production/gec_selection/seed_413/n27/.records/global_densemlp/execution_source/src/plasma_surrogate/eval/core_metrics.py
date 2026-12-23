"""Core leaderboard metrics and quality score builders."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.core.artifact_store import dumps_json
from plasma_surrogate.eval.group_metrics import build_target_group_metric_columns
from plasma_surrogate.eval.metrics import r2, rmse, selected_pairs
from plasma_surrogate.eval.positive_diagnostics import (
    positive_diagnostic_columns,
    positive_targets_from_schema,
)
from plasma_surrogate.eval.quality_score import (
    abs_log_ratio,
    build_spatial_huber_quality_components,
    build_surrogate_quality_components,
    finite_mean,
    quality_score_protocol_metadata,
    resolve_quality_score_protocol,
    target_std_for_score,
)
from plasma_surrogate.eval.sanity_checks import evaluate_target_metrics
from plasma_surrogate.core.spatial_regions import to_bhw
from plasma_surrogate.eval.spatial_metrics import _mask_as_nhw, evaluation_regions


def _continuity_ratios(
    *,
    pred: np.ndarray,
    true: np.ndarray,
    mask: np.ndarray | None,
) -> tuple[float, float, dict[str, Any]]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    meta: dict[str, Any] = {"gradient_n_eligible": 0, "laplacian_n_eligible": 0, "unavailable_reasons": {}}
    if p.ndim != 3 or p.shape != t.shape or min(p.shape[-2:]) < 2:
        meta["unavailable_reasons"] = {"gradient": "unsupported_grid_shape", "laplacian": "unsupported_grid_shape"}
        return float("nan"), float("nan"), meta
    m = np.ones(p.shape[-2:], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if m.ndim == 2:
        m = np.repeat(m[None, ...], int(p.shape[0]), axis=0)
    elif m.ndim == 3 and int(m.shape[0]) == 1 and int(p.shape[0]) > 1:
        m = np.repeat(m, int(p.shape[0]), axis=0)
    if m.shape != p.shape:
        meta["unavailable_reasons"] = {"gradient": "mask_shape_mismatch", "laplacian": "mask_shape_mismatch"}
        return float("nan"), float("nan"), meta
    grad_support = m.copy()
    grad_support[:, 1:-1, :] &= m[:, :-2, :] & m[:, 2:, :]
    grad_support[:, :, 1:-1] &= m[:, :, :-2] & m[:, :, 2:]
    grad_support[:, 0, :] &= m[:, 1, :]
    grad_support[:, -1, :] &= m[:, -2, :]
    grad_support[:, :, 0] &= m[:, :, 1]
    grad_support[:, :, -1] &= m[:, :, -2]
    lap_support = np.zeros_like(m)
    lap_support[:, 1:-1, 1:-1] = (
        m[:, 1:-1, 1:-1] & m[:, 1:-1, :-2] & m[:, 1:-1, 2:]
        & m[:, :-2, 1:-1] & m[:, 2:, 1:-1]
    )
    # Excluded values never participate in an eligible derivative stencil.
    p = np.where(m, p, 0.0)
    t = np.where(m, t, 0.0)
    pg_y, pg_x = np.gradient(p, axis=(1, 2), edge_order=1)
    tg_y, tg_x = np.gradient(t, axis=(1, 2), edge_order=1)
    pg, tg = np.hypot(pg_x, pg_y), np.hypot(tg_x, tg_y)
    # Keep physical-density reductions in float64, including the Laplacian.
    p_lap = np.zeros_like(p)
    t_lap = np.zeros_like(t)
    for source, dest in ((p, p_lap), (t, t_lap)):
        dest[:, 1:-1, 1:-1] = np.abs(
            source[:, 1:-1, 2:] + source[:, 1:-1, :-2]
            + source[:, 2:, 1:-1] + source[:, :-2, 1:-1]
            - 4.0 * source[:, 1:-1, 1:-1]
        )

    def ratio(name, predicted, reference, support):
        meta[f"{name}_n_eligible"] = int(np.count_nonzero(support))
        if not np.any(support):
            meta["unavailable_reasons"][name] = "no_in_region_stencil"
            return float("nan")
        if not np.isfinite(predicted[support]).all() or not np.isfinite(reference[support]).all():
            meta["unavailable_reasons"][name] = "nonfinite_stencil_values"
            return float("nan")
        predicted_mean = float(np.mean(predicted[support]))
        reference_mean = float(np.mean(reference[support]))
        if reference_mean == 0.0:
            meta["unavailable_reasons"][name] = "zero_reference_norm"
            return float("nan")
        return predicted_mean / reference_mean

    return ratio("gradient", pg, tg, grad_support), ratio("laplacian", p_lap, t_lap, lap_support), meta


def _safe_ratio(num: float | None, den: float | None) -> float:
    if num is None or den is None:
        return float("nan")
    num_f = float(num)
    den_f = float(den)
    if not np.isfinite(num_f) or not np.isfinite(den_f) or abs(den_f) <= 1.0e-12:
        return float("nan")
    return float(num_f / den_f)


def _safe_diff(left: float | None, right: float | None) -> float:
    if left is None or right is None:
        return float("nan")
    left_f = float(left)
    right_f = float(right)
    if not np.isfinite(left_f) or not np.isfinite(right_f):
        return float("nan")
    return float(left_f - right_f)


def _json_dump_compact(payload: dict[str, Any]) -> str:
    return dumps_json(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def build_region_metrics(
    case_key: str,
    mask_plasma: np.ndarray,
    mask_bulk: np.ndarray,
    mask_boundary: np.ndarray,
    density: np.ndarray | None = None,
    density_key: str = "density",
) -> dict[str, float | str | bool | None]:
    density_arr = np.asarray(density, dtype=np.float32)
    return {
        "case_key": case_key,
        "density_key": str(density_key),
        "plasma_mean_density": float(np.mean(density_arr[mask_plasma])) if np.any(mask_plasma) else None,
        "bulk_mean_density": float(np.mean(density_arr[mask_bulk])) if np.any(mask_bulk) else None,
        "boundary_mean_density": float(np.mean(density_arr[mask_boundary])) if np.any(mask_boundary) else None,
    }


def build_benchmark_eval_row(
    model_id: str,
    metrics: dict[str, float],
    r2_scores: dict[str, float] | None,
    pred_eval: dict[str, np.ndarray],
    single_diagnostics: dict[str, Any],
    true_eval: dict[str, np.ndarray] | None = None,
    mask_plasma: np.ndarray | None = None,
    region_mask_plasma: np.ndarray | None = None,
    distance_any: np.ndarray | None = None,
    distance_signed: np.ndarray | None = None,
    bc_dir_mask: np.ndarray | None = None,
    wafer_mask: np.ndarray | None = None,
    target_vars_for_score: list[str] | None = None,
    region_band_cfg: dict[str, Any] | None = None,
    quality_score_cfg: dict[str, Any] | None = None,
    target_role_schema: dict[str, Any] | None = None,
    target_scalers: dict[str, Any] | None = None,
    target_transforms: dict[str, Any] | None = None,
    output_vars: list[str] | None = None,
    extended_diagnostics_enabled: bool = False,
    boundary_type_breakdown: bool = True,
) -> dict[str, Any]:
    r2_scores = dict(r2_scores or {})
    quality_protocol = resolve_quality_score_protocol(quality_score_cfg)
    quality_score_cfg_effective = dict(quality_protocol["effective_config"])
    quality_protocol_meta = quality_score_protocol_metadata(quality_protocol)
    target_vars_effective = [str(v) for v in list(target_vars_for_score or [])]
    eval_truth = true_eval or {}
    expected_targets = list(dict.fromkeys([*(output_vars or eval_truth), *target_vars_effective]))
    core_eval_keys = [name for name in expected_targets if name in eval_truth and name in pred_eval]
    score_keys_for_quality = target_vars_effective or expected_targets

    def _metric_val(src: dict[str, float], name: str | None, *, default: float = float("nan")) -> float:
        if name is None:
            return float(default)
        if name not in src:
            return float(default)
        return float(src[name])

    evaluated_rmse, evaluated_r2, finite_stats, validity_flags = evaluate_target_metrics(
        target_vars=expected_targets, true_eval=eval_truth, pred_eval=pred_eval, mask_plasma=mask_plasma
    )
    metrics_plasma = evaluated_rmse if mask_plasma is not None else {}
    r2_plasma = evaluated_r2 if mask_plasma is not None else {}
    finite_stats_plasma = finite_stats if mask_plasma is not None else {}

    continuity_grad_ratios: dict[str, float] = {}
    continuity_lap_ratios: dict[str, float] = {}
    continuity_support: dict[str, Any] = {}
    regions, types = {}, {}
    if core_eval_keys:
        first = core_eval_keys[0]
        regions, types = evaluation_regions(
            n_cases=eval_truth[first].shape[0] if eval_truth[first].ndim > 2 else 1,
            mask_plasma=region_mask_plasma if region_mask_plasma is not None else mask_plasma,
            distance_any=distance_any, distance_signed=distance_signed,
            bc_dir_mask=bc_dir_mask, wafer_mask=wafer_mask,
            region_band_cfg=region_band_cfg, boundary_type_breakdown=boundary_type_breakdown,
        )

    def region_errors(mask: np.ndarray | None, *, include_r2: bool = True):
        rmses, scores = {}, {}
        if mask is not None and np.any(mask):
            for name in core_eval_keys:
                pair = selected_pairs(eval_truth[name], pred_eval[name], mask)
                rmses[name] = rmse(*pair)
                if include_r2:
                    scores[name] = r2(*pair)
        return rmses, scores

    boundary_rmse, boundary_r2 = region_errors(regions.get("boundary_in"))
    deep_rmse, deep_r2 = region_errors(regions.get("plasma_deep"))
    chamber_near_rmse, _ = region_errors(regions.get("chamber_near"), include_r2=False)
    outside = regions["chamber_near"] | regions["chamber_far"] if regions else None
    outside_rmse, _ = region_errors(outside, include_r2=False)
    boundary_rmse_by_type, boundary_r2_by_type = {}, {}
    for kind, mask in types.items():
        boundary_rmse_by_type[kind], boundary_r2_by_type[kind] = region_errors(mask)

    quality_nrmse_values: list[float] = []
    metric_src_for_quality = evaluated_rmse
    for key in score_keys_for_quality:
        if true_eval is None or key not in true_eval or key not in metric_src_for_quality:
            continue
        rmse_val = float(metric_src_for_quality[key])
        scale = target_std_for_score(
            true_eval[key],
            mask_plasma if (metrics_plasma and mask_plasma is not None) else None,
        )
        if np.isfinite(rmse_val) and np.isfinite(scale):
            quality_nrmse_values.append(float(rmse_val / scale))

    neg_ratio_plasma = {}
    if mask_plasma is not None:
        for name in core_eval_keys:
            arr = to_bhw(pred_eval[name], key=name)
            active = _mask_as_nhw(mask_plasma, n_cases=len(arr), shape=arr.shape[-2:])
            values = arr[active]
            if values.size and np.isfinite(values).all():
                neg_ratio_plasma[name] = float(np.mean((values < 0.0).astype(np.float32)))

    if true_eval is not None:
        continuity_mask = np.asarray(mask_plasma, dtype=np.float32) > 0.5 if mask_plasma is not None else None
        for name in score_keys_for_quality:
            if name not in true_eval or name not in pred_eval:
                continuity_support[name] = {"unavailable_reasons": {"gradient": "missing_target", "laplacian": "missing_target"}}
                continue
            pred_arr = np.asarray(pred_eval[name], dtype=np.float32)
            true_arr = np.asarray(true_eval[name], dtype=np.float32)
            if pred_arr.ndim == 4 and int(pred_arr.shape[1]) == 1:
                pred_arr = pred_arr[:, 0]
            if true_arr.ndim == 4 and int(true_arr.shape[1]) == 1:
                true_arr = true_arr[:, 0]
            g_ratio, l_ratio, support = _continuity_ratios(pred=pred_arr, true=true_arr, mask=continuity_mask)
            continuity_grad_ratios[name] = g_ratio
            continuity_lap_ratios[name] = l_ratio
            continuity_support[name] = support
    grad_valid = sum(np.isfinite(value) for value in continuity_grad_ratios.values())
    lap_valid = sum(np.isfinite(value) for value in continuity_lap_ratios.values())
    continuity_grad_ratio_all = (
        float(np.mean(list(continuity_grad_ratios.values())))
        if score_keys_for_quality and grad_valid == len(score_keys_for_quality) else float("nan")
    )
    continuity_lap_ratio_all = (
        float(np.mean(list(continuity_lap_ratios.values())))
        if score_keys_for_quality and lap_valid == len(score_keys_for_quality) else float("nan")
    )
    boundary_deep_rmse_ratio: dict[str, float] = {}
    boundary_deep_r2_gap: dict[str, float] = {}
    for name in core_eval_keys:
        boundary_deep_rmse_ratio[name] = _safe_ratio(boundary_rmse.get(name), deep_rmse.get(name))
        boundary_deep_r2_gap[name] = _safe_diff(boundary_r2.get(name), deep_r2.get(name))
    boundary_to_deep_rmse_ratio_mean = finite_mean(list(boundary_deep_rmse_ratio.values()))
    mean_nrmse_plasma_by_target = (
        finite_mean(quality_nrmse_values) if len(quality_nrmse_values) == len(score_keys_for_quality) else float("nan")
    )
    abs_log_continuity_grad_ratio = abs_log_ratio(continuity_grad_ratio_all)
    abs_log_continuity_lap_ratio = abs_log_ratio(continuity_lap_ratio_all)
    positive_targets = positive_targets_from_schema(target_role_schema)
    positive_columns, positive_violation_rate, _ = positive_diagnostic_columns(
        pred_eval=pred_eval,
        target_role_schema=target_role_schema,
        mask=mask_plasma,
    )
    selected_negative_ratio = neg_ratio_plasma if mask_plasma is not None else positive_violation_rate
    positive_target_negative_ratio_penalty = finite_mean(
        [selected_negative_ratio[name] for name in sorted(positive_targets) if name in selected_negative_ratio],
        default=0.0,
    )
    quality_components: dict[str, float] = {}
    if validity_flags["target_metrics_valid"]:
        if quality_score_cfg_effective["mode"] == "spatial_huber":
            quality_components = build_spatial_huber_quality_components(
                true_eval=eval_truth,
                pred_eval=pred_eval,
                mask_plasma=mask_plasma,
                distance_any=distance_any,
                target_vars=score_keys_for_quality,
                target_scalers=target_scalers,
                target_transforms=target_transforms,
                target_role_schema=target_role_schema,
                cfg=quality_score_cfg_effective,
            )
        else:
            quality_components = build_surrogate_quality_components(
                mean_nrmse_plasma_by_target=mean_nrmse_plasma_by_target,
                boundary_to_deep_rmse_ratio_mean=boundary_to_deep_rmse_ratio_mean,
                continuity_grad_ratio=continuity_grad_ratio_all,
                continuity_lap_ratio=continuity_lap_ratio_all,
                positive_target_negative_ratio_penalty=positive_target_negative_ratio_penalty,
                quality_score_cfg=quality_score_cfg_effective,
            )
    validity_flags["quality_score_valid"] = bool(
        np.isfinite(quality_components.get("surrogate_quality_score", float("nan")))
    )
    if not validity_flags["quality_score_valid"]:
        quality_components["surrogate_quality_score"] = float("inf")

    diagnostics: dict[str, Any] = {
        **positive_columns,
        "continuity_grad_ratio_all_plasma": float(continuity_grad_ratio_all),
        "continuity_lap_ratio_all_plasma": float(continuity_lap_ratio_all),
        "continuity_target_count": len(score_keys_for_quality),
        "continuity_gradient_n_valid_targets": int(grad_valid),
        "continuity_laplacian_n_valid_targets": int(lap_valid),
        "continuity_support": _json_dump_compact(continuity_support),
        "sdf_boundary_to_deep_rmse_ratio_mean": boundary_to_deep_rmse_ratio_mean,
        "mean_nrmse_plasma_by_target": mean_nrmse_plasma_by_target,
        "boundary_to_deep_rmse_ratio_mean": boundary_to_deep_rmse_ratio_mean,
        "abs_log_continuity_grad_ratio": abs_log_continuity_grad_ratio,
        "abs_log_continuity_lap_ratio": abs_log_continuity_lap_ratio,
        "probe_potential_grid_laplacian_mae": single_diagnostics.get("potential_grid_laplacian_mae"),
        "probe_boundary_operator_proxy_loss": single_diagnostics.get("boundary_operator_proxy_loss"),
        "positive_target_negative_ratio_penalty": positive_target_negative_ratio_penalty,
        "sdf_boundary_minus_deep_r2_mean": finite_mean(list(boundary_deep_r2_gap.values())),
        "quality_components": _json_dump_compact(quality_components),
        "validity_flags": _json_dump_compact(validity_flags),
        "target_metrics_invalid_vars": "|".join(str(v) for v in validity_flags["invalid_target_vars"]),
        **quality_protocol_meta,
        **quality_components,
    }
    row: dict[str, Any] = {
        "model_id": model_id,
        "surrogate_quality_score": float(quality_components.get("surrogate_quality_score", float("nan"))),
        "target_metrics_valid": bool(validity_flags["target_metrics_valid"]),
        "evaluation_region": validity_flags["evaluation_region"],
        **quality_protocol_meta,
        "_diagnostics": diagnostics,
    }
    for name in core_eval_keys:
        row[f"test_rmse_{name}"] = _metric_val(metrics, name)
        row[f"test_r2_{name}"] = _metric_val(r2_scores, name)
        row[f"test_rmse_{name}_plasma"] = _metric_val(metrics_plasma, name)
        row[f"test_r2_{name}_plasma"] = _metric_val(r2_plasma, name)
        if extended_diagnostics_enabled and name in boundary_rmse:
            row[f"test_rmse_{name}_boundary_band"] = float(boundary_rmse[name])
        if extended_diagnostics_enabled and name in deep_rmse:
            row[f"test_rmse_{name}_deep_plasma"] = float(deep_rmse[name])
        if extended_diagnostics_enabled and name in outside_rmse:
            row[f"test_rmse_{name}_outside"] = float(outside_rmse[name])
        if name in finite_stats_plasma:
            stats = finite_stats_plasma[name]
            diagnostics[f"test_active_count_{name}_plasma"] = float(stats["n_active"])
            diagnostics[f"test_nonfinite_count_{name}_plasma"] = float(stats["n_nonfinite"])
            diagnostics[f"test_finite_ratio_{name}_plasma"] = float(stats["finite_ratio"])
        diagnostics[f"test_rmse_{name}_boundary_in"] = _metric_val(boundary_rmse, name)
        diagnostics[f"test_r2_{name}_boundary_in"] = _metric_val(boundary_r2, name)
        diagnostics[f"test_rmse_{name}_plasma_deep"] = _metric_val(deep_rmse, name)
        diagnostics[f"test_r2_{name}_plasma_deep"] = _metric_val(deep_r2, name)
        diagnostics[f"test_rmse_{name}_boundary_to_deep_ratio"] = _metric_val(boundary_deep_rmse_ratio, name)
        diagnostics[f"test_r2_{name}_boundary_minus_deep"] = _metric_val(boundary_deep_r2_gap, name)
        diagnostics[f"test_rmse_{name}_chamber_near"] = _metric_val(chamber_near_rmse, name)
        diagnostics[f"test_rmse_{name}_outside"] = _metric_val(outside_rmse, name)
        diagnostics[f"test_neg_ratio_{name}_plasma"] = _metric_val(neg_ratio_plasma, name)
        for boundary_type in ("interface", "bc_dir", "wafer"):
            diagnostics[f"test_rmse_{name}_boundary_in_{boundary_type}"] = _metric_val(
                boundary_rmse_by_type.get(boundary_type, {}),
                name,
            )
            diagnostics[f"test_r2_{name}_boundary_in_{boundary_type}"] = _metric_val(
                boundary_r2_by_type.get(boundary_type, {}),
                name,
            )
    row.update(
        build_target_group_metric_columns(
            output_vars=output_vars,
            target_role_schema=target_role_schema,
            metrics=metrics,
            r2_scores=r2_scores,
            metrics_plasma=metrics_plasma,
            r2_plasma=r2_plasma,
            metrics_boundary_band=boundary_rmse if extended_diagnostics_enabled else None,
            metrics_deep_plasma=deep_rmse if extended_diagnostics_enabled else None,
            metrics_outside=outside_rmse if extended_diagnostics_enabled else None,
            positive_violation_rate=positive_violation_rate if extended_diagnostics_enabled else None,
        )
    )
    if extended_diagnostics_enabled:
        row.update(positive_columns)
    return row


__all__ = ["build_benchmark_eval_row", "build_region_metrics", "build_target_group_metric_columns"]
