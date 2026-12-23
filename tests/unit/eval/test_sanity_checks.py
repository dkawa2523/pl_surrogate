from __future__ import annotations

import numpy as np

from plasma_surrogate.eval.sanity_checks import evaluate_target_metrics


def test_metric_validity_flags_mark_empty_mask_and_nonfinite_metrics() -> None:
    field = np.ones((1, 1, 2, 2), dtype=np.float32)
    _, _, _, flags = evaluate_target_metrics(
        target_vars=["ne"],
        true_eval={"ne": field},
        pred_eval={"ne": field},
        mask_plasma=np.zeros((2, 2), dtype=np.float32),
    )

    assert flags["target_metrics_valid"] is False
    assert flags["invalid_target_vars"] == ["ne"]
    assert flags["invalid_reasons"]["ne"] == ["empty_plasma_mask", "nonfinite_rmse", "nonfinite_r2"]
    assert flags["min_active_count_plasma"] == 0.0
