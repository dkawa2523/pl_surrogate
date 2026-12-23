"""Evaluation payload builders for CLI outputs."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.eval.metrics import grid_laplacian_proxy
from plasma_surrogate.eval.sanity_checks import evaluate_target_metrics


def build_eval_metrics_payload(
    *,
    true_eval: dict[str, np.ndarray],
    pred_eval: dict[str, np.ndarray],
    expected_targets: list[str] | None = None,
    eps: np.ndarray | None = None,
    mask_plasma: np.ndarray | None = None,
    potential_key: str | None = None,
) -> dict[str, Any]:
    keys = list(true_eval) if expected_targets is None else list(expected_targets)
    rmse, r2, _, validity_flags_all = evaluate_target_metrics(
        target_vars=keys, true_eval=true_eval, pred_eval=pred_eval
    )
    validity_flags = validity_flags_all
    rmse_plasma: dict[str, float] = {}
    r2_plasma: dict[str, float] = {}
    if mask_plasma is not None:
        rmse_plasma, r2_plasma, _, validity_flags = evaluate_target_metrics(
            target_vars=keys,
            true_eval=true_eval,
            pred_eval=pred_eval,
            mask_plasma=mask_plasma,
        )
    diagnostics: dict[str, Any] = {}
    if potential_key is not None and potential_key in pred_eval:
        prediction = np.asarray(pred_eval[potential_key])
        if prediction.size and np.all(np.isfinite(prediction)):
            laplacian = grid_laplacian_proxy(prediction[:, 0], eps=eps)
            proxy = float(np.mean(np.abs(laplacian), dtype=np.float64)) if laplacian.size else float("nan")
            if np.isfinite(proxy):
                diagnostics["potential_grid_laplacian_mae"] = proxy
                diagnostics["potential_grid_laplacian_target"] = potential_key
        if not diagnostics:
            diagnostics["potential_grid_laplacian_unavailable_reason"] = "empty_or_nonfinite_prediction"
    return {
        "rmse": rmse,
        "r2": r2,
        "rmse_plasma": rmse_plasma,
        "r2_plasma": r2_plasma,
        "validity_flags": validity_flags,
        "validity_flags_all": validity_flags_all,
        "diagnostics": diagnostics,
    }
