from __future__ import annotations

import numpy as np

from experiments.icp_stage4.conference_continuity_v45.evaluate_unknown_structures import (
    _bohm_profile,
    _bootstrap_ci,
    _cosine,
    _gain,
    _relative_l2,
)


def test_response_metrics_have_direct_ideal_values() -> None:
    truth = np.asarray([1.0, -2.0, 3.0])
    np.testing.assert_allclose(_relative_l2(truth, truth), 0.0)
    np.testing.assert_allclose(_cosine(truth, truth), 1.0)
    np.testing.assert_allclose(_gain(truth, truth), 1.0)
    np.testing.assert_allclose(_gain(truth, 0.5 * truth), 0.5)


def test_uniform_ni_te_produce_uniform_bohm_profile() -> None:
    mask = np.zeros((8, 40), dtype=bool)
    mask[1:, 0] = True
    mask[1:, -1] = True
    mask[2:, 2:-2] = True
    r = np.broadcast_to(np.linspace(0.0, 30.0, 40)[None, :], mask.shape)
    ni = np.full(mask.shape, 2.0e17, dtype=np.float64)
    te = np.full(mask.shape, 3.0, dtype=np.float64)

    centers, profile, field, uniformity = _bohm_profile(
        ni, te, mask, r, radial_bins=4
    )

    assert centers.shape == (4,)
    assert profile.shape == (4,)
    assert field.shape == mask.shape
    np.testing.assert_allclose(profile, profile[0], rtol=1.0e-12)
    np.testing.assert_allclose(uniformity, 0.0, atol=1.0e-10)


def test_bootstrap_interval_is_deterministic_and_contains_median() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    first = _bootstrap_ci(values, seed=1237, repeats=500)
    second = _bootstrap_ci(values, seed=1237, repeats=500)
    assert first == second
    assert first[0] <= np.median(values) <= first[1]
