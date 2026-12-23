from __future__ import annotations

import numpy as np
import pytest

from plasma_surrogate.infer.derived_fields import (
    compute_configured_derived_fields,
    negative_gradient,
    vector_magnitude,
)


def _linear_potential() -> np.ndarray:
    yy, xx = np.mgrid[0:4, 0:5]
    return (xx + 2.0 * yy)[None, ...].astype(np.float32)


def test_electric_field_magnitude_resolves_potential_from_target_roles() -> None:
    fields = {"plasma_potential": _linear_potential()}
    schema = {
        "targets": [
            {
                "id": "plasma_potential",
                "role": "potential",
                "field_family": "electrostatic",
            }
        ]
    }

    derived = compute_configured_derived_fields(
        fields, [{"operator": "electric_field_magnitude"}], target_role_schema=schema
    )

    assert set(derived) == {"E_mag"}
    assert derived["E_mag"].shape == (1, 4, 5)
    assert np.allclose(derived["E_mag"], np.sqrt(5.0), rtol=1e-6, atol=1e-6)


def test_electric_field_magnitude_skips_or_rejects_unresolved_potential() -> None:
    fields = {"unlabeled_field": _linear_potential()}

    configs = [{"operator": "electric_field_magnitude"}]
    assert compute_configured_derived_fields(fields, configs) == {}
    with pytest.raises(ValueError, match="symbols unresolved"):
        compute_configured_derived_fields(fields, configs, strict=True)


def test_configured_negative_gradient_and_vector_magnitude_are_sequential() -> None:
    fields = {"plasma_potential": _linear_potential()}
    configs = [
        {
            "id": "electric_field",
            "operator": "negative_gradient",
            "source": "plasma_potential",
        },
        {
            "id": "electric_field_magnitude",
            "operator": "vector_magnitude",
            "sources": ["electric_field_x", "electric_field_y"],
        },
    ]

    derived = compute_configured_derived_fields(fields, configs)

    assert set(derived) == {"electric_field_x", "electric_field_y", "electric_field_magnitude"}
    assert np.allclose(derived["electric_field_x"], -1.0, rtol=1e-6, atol=1e-6)
    assert np.allclose(derived["electric_field_y"], -2.0, rtol=1e-6, atol=1e-6)
    assert np.allclose(derived["electric_field_magnitude"], np.sqrt(5.0), rtol=1e-6, atol=1e-6)


def test_configured_electric_field_magnitude_can_resolve_potential_from_symbols() -> None:
    fields = {"logical_potential": _linear_potential()}
    configs = [{"operator": "electric_field_magnitude"}]

    derived = compute_configured_derived_fields(fields, configs, symbols={"potential": "logical_potential"})

    assert set(derived) == {"E_mag"}
    assert np.allclose(derived["E_mag"], np.sqrt(5.0), rtol=1e-6, atol=1e-6)


def test_configured_missing_source_can_skip_or_fail_fast() -> None:
    configs = [{"id": "electric_field", "operator": "negative_gradient", "source": "missing"}]

    assert compute_configured_derived_fields({}, configs, strict=False) == {}
    with pytest.raises(ValueError, match="source not found"):
        compute_configured_derived_fields({}, configs, strict=True)


def test_configured_unknown_operator_rejects_config() -> None:
    with pytest.raises(ValueError, match="unsupported derived field operator"):
        compute_configured_derived_fields({}, [{"operator": "curl"}])


@pytest.mark.parametrize("scale", [1.0e-30, 1.0e-20, 1.0, 1.0e20])
def test_vector_magnitude_scales_without_intermediate_float32_overflow_or_underflow(scale):
    x = np.full((1, 2, 2), 3.0 * scale, dtype=np.float32)
    y = np.full_like(x, 4.0 * scale)
    magnitude = vector_magnitude([x, y])
    assert magnitude.dtype == np.float32
    assert np.isfinite(magnitude).all()
    np.testing.assert_allclose(magnitude, 5.0 * scale, rtol=1e-6, atol=0.0)


def test_large_finite_gradient_and_magnitude_chain_match_analytic_result():
    potential = _linear_potential() * np.float32(1.0e20)
    configs = [
        {"id": "gradient", "operator": "negative_gradient", "source": "density"},
        {"id": "magnitude", "operator": "vector_magnitude", "sources": ["gradient_x", "gradient_y"]},
    ]
    result = compute_configured_derived_fields({"density": potential}, configs, strict=True)
    np.testing.assert_allclose(result["gradient_x"], -1.0e20, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(result["gradient_y"], -2.0e20, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(result["magnitude"], np.sqrt(5.0) * 1.0e20, rtol=1e-6, atol=0.0)


def test_gradient_uses_finite_wide_intermediate_before_final_float32_cast():
    potential = np.tile(np.array([-2e38, 0.0, 2e38], dtype=np.float32), (3, 1))[None]
    result = negative_gradient(potential, output_id="gradient")
    assert np.isfinite(result["gradient_x"]).all()
    np.testing.assert_allclose(result["gradient_x"], -2e38, rtol=1e-6, atol=0.0)


def test_true_output_overflow_and_nonfinite_components_are_not_clipped_to_finite_values():
    maximum = np.full((1, 2, 2), np.finfo(np.float32).max, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        assert np.isinf(vector_magnitude([maximum, maximum])).all()
        assert np.isnan(vector_magnitude([np.full_like(maximum, np.nan), maximum])).all()
        assert np.isinf(vector_magnitude([np.full_like(maximum, np.inf), maximum])).all()
