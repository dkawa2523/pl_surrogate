"""Simulation sanity checks for surrogate evaluation summaries."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.eval.metrics import finite_pair_stats, r2, rmse, selected_pairs


def evaluate_target_metrics(
    *,
    target_vars: list[str],
    true_eval: dict[str, np.ndarray],
    pred_eval: dict[str, np.ndarray],
    mask_plasma: np.ndarray | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, dict[str, float]], dict[str, Any]]:
    """Evaluate the declared targets and report invalid pairs in the selected region."""
    rmse_scores: dict[str, float] = {}
    r2_scores: dict[str, float] = {}
    finite_stats: dict[str, dict[str, float]] = {}
    reasons: dict[str, list[str]] = {}
    undefined_r2: list[str] = []

    for name in target_vars:
        target_reasons = []
        if name not in true_eval:
            target_reasons.append("missing_truth")
        if name not in pred_eval:
            target_reasons.append("missing_prediction")
        if target_reasons:
            reasons[name] = target_reasons
            continue

        truth, prediction = selected_pairs(true_eval[name], pred_eval[name], mask_plasma)
        stats = finite_pair_stats(truth, prediction)
        finite_stats[name] = stats
        if stats["n_active"] == 0:
            target_reasons.append("empty_plasma_mask" if mask_plasma is not None else "empty_evaluation")
        if stats["n_nonfinite"] > 0:
            target_reasons.append("nonfinite_values")
        if target_reasons:
            rmse_scores[name] = r2_scores[name] = float("nan")
        else:
            rmse_scores[name], r2_scores[name] = rmse(truth, prediction), r2(truth, prediction)
        if not np.isfinite(rmse_scores[name]):
            target_reasons.append("nonfinite_rmse")
        if not np.isfinite(r2_scores[name]):
            if target_reasons:
                target_reasons.append("nonfinite_r2")
            else:
                undefined_r2.append(name)
        if target_reasons:
            reasons[name] = target_reasons

    masked_stats = finite_stats if mask_plasma is not None else {}
    flags = {
        "target_metrics_valid": bool(target_vars) and not reasons,
        "invalid_target_vars": list(reasons),
        "invalid_reasons": reasons,
        "undefined_r2_target_vars": undefined_r2,
        "evaluation_region": "plasma_only" if mask_plasma is not None else "all_domain",
        "plasma_mask_available": mask_plasma is not None,
        "min_active_count_plasma": min((stats["n_active"] for stats in masked_stats.values()), default=None),
        "min_finite_ratio_plasma": min((stats["finite_ratio"] for stats in masked_stats.values()), default=None),
    }
    if not target_vars:
        flags["evaluation_unavailable_reason"] = "no_expected_targets"
    return rmse_scores, r2_scores, finite_stats, flags


__all__ = ["evaluate_target_metrics"]
