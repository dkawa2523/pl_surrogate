import math

import numpy as np
import pytest

from plasma_surrogate.eval.metrics import finite_pair_stats, r2_masked, rmse_masked, uniformity


def test_masked_rmse_uses_float64_for_large_linear_density() -> None:
    y_true = np.full((2, 2), 1.0e18, dtype=np.float32)
    y_pred = np.full_like(y_true, 3.0e19)
    mask = np.ones((2, 2), dtype=np.float32)

    value = rmse_masked(y_true, y_pred, mask)

    assert value == pytest.approx(2.9e19)


def test_mask_broadcast_is_limited_to_cases_and_channels() -> None:
    truth = np.zeros((2, 3, 2, 2))
    pred = np.ones_like(truth)
    pred[1, :, 0, 0] = np.nan
    masks = np.array([[[1, 1], [1, 1]], [[0, 1], [1, 1]]])
    assert finite_pair_stats(truth, pred, masks)["n_active"] == 21
    assert rmse_masked(truth, pred, masks) == 1
    assert math.isnan(rmse_masked(truth, pred, masks[0]))
    with pytest.raises(ValueError, match="mask mismatch"):
        rmse_masked(truth[0, 0], pred[0, 0], np.ones((1, 2)))


def test_uniformity_uses_float64_for_large_linear_density() -> None:
    values = np.array([1.0e18, 1.1e18, 0.9e18], dtype=np.float32)

    value = uniformity(values)

    assert math.isfinite(value)
    assert value > 0.0


def test_masked_metrics_return_nan_when_active_prediction_is_nonfinite() -> None:
    y_true = np.ones((2, 2), dtype=np.float32)
    y_pred = np.ones((2, 2), dtype=np.float32)
    y_pred[0, 0] = np.inf
    mask = np.ones((2, 2), dtype=np.float32)

    assert math.isnan(rmse_masked(y_true, y_pred, mask))
    assert math.isnan(r2_masked(y_true, y_pred, mask))


def test_masked_metrics_return_nan_when_mask_has_no_active_points() -> None:
    y_true = np.ones((2, 2), dtype=np.float32)
    y_pred = np.ones((2, 2), dtype=np.float32)
    mask = np.zeros((2, 2), dtype=np.float32)

    assert math.isnan(rmse_masked(y_true, y_pred, mask))
    assert math.isnan(r2_masked(y_true, y_pred, mask))


def test_finite_pair_stats_counts_masked_nonfinite_values() -> None:
    y_true = np.ones((2, 2), dtype=np.float32)
    y_pred = np.ones((2, 2), dtype=np.float32)
    y_pred[0, 0] = np.nan
    mask = np.array([[1, 0], [1, 1]], dtype=np.float32)

    stats = finite_pair_stats(y_true, y_pred, mask)

    assert stats["n_active"] == 3.0
    assert stats["n_finite"] == 2.0
    assert stats["n_nonfinite"] == 1.0
    assert stats["finite_ratio"] == 2.0 / 3.0
