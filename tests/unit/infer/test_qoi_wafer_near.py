from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from plasma_surrogate.eval.metrics import uniformity
from plasma_surrogate.infer.objectives import evaluate_objective
from plasma_surrogate.infer.qoi import axisymmetric_weighted_cv, uniformity_values_for_region


def test_wafer_near_region_selects_only_adjacent_plasma_layers() -> None:
    target = np.arange(25, dtype=np.float32).reshape(5, 5)
    plasma = np.ones((5, 5), dtype=np.float32)
    wafer = np.zeros((5, 5), dtype=np.float32)
    wafer[4, :] = 1.0
    plasma[wafer > 0.5] = 0.0

    values, meta = uniformity_values_for_region(
        target,
        mask_plasma=plasma,
        wafer_mask=wafer,
        region="wafer_near",
        mid_height_band_px=1,
    )

    np.testing.assert_array_equal(values, target[3, :])
    assert meta["uniformity_region"] == "wafer_near"
    assert meta["uniformity_wafer_near_layers"] == 1.0


def test_axisymmetric_weighted_cv_uses_annular_radius_weights() -> None:
    mean, cv = axisymmetric_weighted_cv(
        np.array([1.0, 3.0], dtype=np.float32),
        np.array([1.0, 3.0], dtype=np.float32),
    )
    assert mean == 2.5
    assert np.isclose(cv, np.sqrt(0.75) / 2.5)


@pytest.mark.parametrize("scale", [1.0e-20, 1.0, 1.0e20])
def test_cv_and_optimization_objective_are_invariant_to_positive_unit_rescaling(scale):
    values = np.array([1.0, 3.0]) * scale
    weights = np.array([1.0, 3.0])
    mean, weighted = axisymmetric_weighted_cv(values, weights)
    assert mean == pytest.approx(2.5 * scale, rel=1e-12, abs=0.0)
    assert uniformity(values) == pytest.approx(0.5)
    assert weighted == pytest.approx(np.sqrt(0.75) / 2.5)
    result = SimpleNamespace(qoi={"uniformity": uniformity(values), "weighted_cv": weighted}, diagnostics={})
    objective = evaluate_objective(result, {"terms": [{"key": "weighted_cv", "weight": 1.0}]})
    assert objective.feasible and objective.objective_value == pytest.approx(np.sqrt(0.75) / 2.5)


@pytest.mark.parametrize("values", [np.array([0.0, 0.0]), np.array([-1.0, 1.0]), np.array([1.0, np.nan])])
def test_undefined_cv_remains_nonfinite_and_ineligible_for_optimization(values):
    _, weighted = axisymmetric_weighted_cv(values, np.ones_like(values))
    assert np.isnan(uniformity(values)) and np.isnan(weighted)
    with pytest.raises(ValueError, match="not found or non-finite"):
        evaluate_objective(SimpleNamespace(qoi={"uniformity": uniformity(values)}, diagnostics={}))
