"""Benchmark planning helpers for product mainline runs."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from typing import Any

from plasma_surrogate.core.contracts import EvaluationProtocol


def protocol_axes(settings: dict[str, Any]) -> EvaluationProtocol:
    cfg = settings.get("eval_protocol", {})
    mode = str(cfg.get("mode", "single")).strip().lower()
    if mode not in {"single", "primary_axis", "dual_axis"}:
        raise ValueError("eval_protocol.mode must be one of: single, primary_axis, dual_axis")
    primary = str(cfg.get("primary_split", "interp")).strip().lower()
    if primary not in {"interp", "extrap", "structure_holdout"}:
        raise ValueError("eval_protocol.primary_split must be one of: interp, extrap, structure_holdout")
    if mode == "dual_axis" and primary == "structure_holdout":
        raise ValueError("eval_protocol.primary_split=structure_holdout requires primary_axis")
    interp = float(cfg.get("interp_weight", 0.5))
    extrap = float(cfg.get("extrap_weight", 0.5))
    if mode == "dual_axis" and (not isfinite(interp + extrap) or min(interp, extrap) < 0 or interp + extrap <= 0):
        raise ValueError(
            "eval_protocol.interp_weight and extrap_weight must be finite, "
            "nonnegative and have a positive finite sum"
        )
    return EvaluationProtocol(mode=mode, primary_split=primary, interp_weight=interp, extrap_weight=extrap)

def evaluation_plan(settings: dict[str, Any], y_vars: list[str]) -> EvaluationProtocol:
    eval_protocol_cfg = dict(settings.get("eval_protocol", {}))
    eval_cfg = dict(settings.get("eval", {}))
    axes = protocol_axes(settings)
    if "scope" in eval_protocol_cfg or "target_family_for_score" in eval_cfg:
        raise ValueError("Declare models and eval.target_vars_for_score directly")
    target_vars_for_score = _resolve_target_vars_for_score(eval_cfg, y_vars)
    primary_metric, objective_mode = resolve_primary_metric_config(eval_cfg, target_vars=target_vars_for_score)
    return replace(
        axes,
        primary_metric=primary_metric,
        objective_mode=objective_mode,
        target_vars=tuple(target_vars_for_score),
        region_bands=_resolve_region_bands(eval_cfg),
    )


def resolve_primary_metric_config(eval_cfg: dict[str, Any], *, target_vars: list[str]) -> tuple[str, str]:
    cfg = dict(eval_cfg or {})
    if "primary_metric" in cfg:
        primary_metric = str(cfg["primary_metric"]).strip()
    elif len(target_vars) == 1:
        suffix = "_plasma" if str(cfg.get("mask_metrics", "none")).strip().lower() == "plasma_only" else ""
        primary_metric = f"test_rmse_{target_vars[0]}{suffix}"
    else:
        raise ValueError(
            "eval.primary_metric is required when scoring multiple targets; "
            f"available targets={target_vars}. Choose a target metric such as "
            f"'test_rmse_{target_vars[0] if target_vars else '<target>'}', or explicitly choose "
            "'surrogate_quality_score' with an appropriate eval.quality_score configuration."
        )
    if primary_metric == "":
        raise ValueError("eval.primary_metric must be a non-empty string")
    objective_mode = str(cfg.get("objective_mode", "min")).strip().lower()
    if objective_mode not in {"min", "max"}:
        raise ValueError("eval.objective_mode must be one of: min, max")
    return primary_metric, objective_mode


def _resolve_region_bands(eval_cfg: dict[str, Any]) -> dict[str, Any]:
    region_bands_cfg = dict(eval_cfg.get("region_bands", {}))
    mode = str(region_bands_cfg.get("mode", "fixed_px")).strip().lower()
    if mode not in {"fixed_px", "signed_quantile"}:
        raise ValueError("eval.region_bands.mode must be one of: fixed_px, signed_quantile")
    return {
        "mode": mode,
        "boundary_in_px": float(region_bands_cfg.get("boundary_in_px", 2.0)),
        "deep_plasma_px": float(region_bands_cfg.get("deep_plasma_px", 10.0)),
        "boundary_q": float(region_bands_cfg.get("boundary_q", 0.15)),
        "deep_q": float(region_bands_cfg.get("deep_q", 0.70)),
    }


def _resolve_target_vars_for_score(eval_cfg: dict[str, Any], y_vars: list[str]) -> list[str]:
    raw = eval_cfg.get("target_vars_for_score", "auto")
    if raw in (None, "auto", "all"):
        return list(y_vars)
    if not isinstance(raw, list) or len(raw) == 0:
        raise ValueError("eval.target_vars_for_score must be a non-empty list or 'auto'")
    resolved = [str(v) for v in raw]
    unknown = [v for v in resolved if v not in set(y_vars)]
    if unknown:
        raise ValueError(
            "eval.target_vars_for_score contains vars not present in output layout: "
            f"{unknown}; available={y_vars}"
        )
    if len(set(resolved)) != len(resolved):
        raise ValueError("eval.target_vars_for_score must not contain duplicates")
    return resolved
