from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from experiments.conference.scripts import run_icp_conditional_volterra_jacobian_v41 as v41


def test_condition_crossfit_uses_only_within_group_variation() -> None:
    groups = np.asarray([f"g{group}" for group in range(8) for _ in range(4)])
    splits = np.asarray(["train"] * 24 + ["val"] * 4 + ["test"] * 4)
    rng = np.random.default_rng(17)
    condition = rng.normal(size=(32, 3))
    weights = np.asarray([[0.8, -0.2], [0.1, 0.4], [-0.3, 0.5]])
    group_offset = np.asarray([[group, -0.5 * group] for group in range(8) for _ in range(4)])
    targets = condition @ weights + group_offset

    effect, fitted, diagnostics = v41._crossfit_condition_effect(
        condition.astype(np.float32),
        targets.astype(np.float32),
        groups,
        splits,
        folds=3,
    )

    assert effect.shape == targets.shape
    assert fitted.shape == weights.shape
    assert diagnostics["train_structure_count"] == 6
    np.testing.assert_allclose(fitted, weights, atol=2.5e-2)


def test_volterra_operator_is_permutation_invariant() -> None:
    torch.manual_seed(5)
    model = v41.ConditionalVolterraJacobian(
        source_dim=11,
        condition_dim=4,
        source_width=12,
        rank=7,
        condition_width=8,
        use_pair=True,
        use_condition_gate=True,
    )
    source = torch.randn(3, 6, 11)
    active = torch.tensor(
        [[True, True, True, False, False, False], [True] * 6, [True, True, False, False, False, False]]
    )
    condition = torch.randn(3, 4)
    indices = torch.arange(3)
    expected = model(source, active, indices, condition)
    permutation = torch.tensor([5, 2, 0, 4, 1, 3])
    actual = model(source[:, permutation], active[:, permutation], indices, condition)
    torch.testing.assert_close(actual, expected, atol=1.0e-6, rtol=1.0e-6)


def test_external_anchor_delta_decoding_is_exactly_zero() -> None:
    state = {
        "coefficient_std": np.ones(v41.OUTPUT_MODES, dtype=np.float32),
        "output_components": np.eye(v41.OUTPUT_MODES, 20, dtype=np.float32),
        "pod_mean": np.zeros(20, dtype=np.float32),
    }
    coefficients = np.arange(3 * v41.OUTPUT_MODES, dtype=np.float64).reshape(3, -1)
    delta = coefficients - coefficients[0:1]
    decoded = v41._decode_coefficients(delta, state, include_mean=False)
    np.testing.assert_array_equal(decoded[0], np.zeros(20))
