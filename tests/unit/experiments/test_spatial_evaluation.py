"""Analytic checks for the finite campaigns' physical validation report."""
import numpy as np
import pytest

from experiments.foundation.spatial_evaluation import physical_case_metrics


def example():
    x = np.asarray([0.0, .2, 1.0, 2.0, 3.5])
    y = np.asarray([0.0, .5, 1.0, 2.0, 4.0])
    xx, yy = np.meshgrid(x, y)
    truth = 2 + 3 * xx + 5 * yy
    coordinates = np.stack([xx, yy])
    return truth, np.ones_like(truth, dtype=bool), coordinates, np.ones_like(truth)


def test_nonuniform_physical_coordinates_and_scale_changes():
    truth, mask, coords, distance = example()
    a = physical_case_metrics(truth, 1.1 * truth, mask, coords, distance)
    b = physical_case_metrics(truth * 1e-20, 1.1e-20 * truth, mask, coords * 100, distance)
    for row in (a, b):
        assert row["relative_rmse"] == pytest.approx(.1)
        assert row["gradient_relative_l2"] == pytest.approx(.1)
        assert row["boundary_relative_rmse"] == pytest.approx(.1)
        assert row["spatial_score"] == pytest.approx(.135)
        assert row["gradient_points"] == 9


def test_only_complete_in_domain_stencils_with_inactive_nonfinite_values():
    truth, mask, coords, distance = example()
    mask[0, :] = False
    truth[~mask] = np.nan
    pred = 1.1 * truth
    row = physical_case_metrics(truth, pred, mask, coords, distance)
    assert row["n_points"] == 20
    assert row["gradient_points"] == 6
    assert row["gradient_relative_l2"] == pytest.approx(.1)
    pred[2, 2] = np.nan
    with pytest.raises(ValueError, match="nonfinite values inside"):
        physical_case_metrics(truth, pred, mask, coords, distance)


def test_zero_gradient_is_unavailable_and_zero_required_norm_is_error():
    truth, mask, coords, distance = example()
    row = physical_case_metrics(np.ones_like(truth), np.ones_like(truth) * 2, mask, coords, distance)
    assert row["gradient_relative_l2"] is None
    assert row["gradient_unavailable_reason"] == "zero_true_gradient_norm"
    assert row["relative_rmse"] == pytest.approx(1)
    with pytest.raises(ValueError, match="zero-norm true field"):
        physical_case_metrics(truth * 0, truth, mask, coords, distance)


def test_signed_predictions_are_measured_without_clipping():
    truth, mask, coords, distance = example()
    pred = truth.copy()
    pred[2, 2] = -5
    row = physical_case_metrics(truth, pred, mask, coords, distance)
    assert row["pred_min"] == -5
    assert row["negative_fraction"] == pytest.approx(1 / 25)
    assert row["rmse"] > 0
    np.testing.assert_array_equal(pred[2, 2], -5)
