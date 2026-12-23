from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from plasma_surrogate.infer.batch import aggregate_inference_results
from plasma_surrogate.infer.diagnostics import collect_inference_diagnostics
from plasma_surrogate.infer import InferenceResult


def _diagnostics(values, mask, *, domain_kind="plasma"):
    geometry = SimpleNamespace(
        mask_plasma=np.asarray(mask, dtype=np.float32), coord_source="normalized",
        domain_kind=domain_kind, permittivity_source="not_requested", regions={},
    )
    return collect_inference_diagnostics(
        fields_phys={"temperature_custom": np.asarray(values, dtype=np.float32)},
        geom_ctx=geometry, potential_field=None, band_mask=np.zeros_like(mask),
        op_inputs=None, bo_cfg={}, physics_enabled=False,
    )[0]


def test_negative_outside_values_keep_all_grid_and_domain_statistics_distinct():
    mask = np.array([[0, 1], [1, 0]], dtype=np.float32)
    field = np.array([[[-3.0, 2.0], [4.0, -1.0]]], dtype=np.float32)
    original = field.copy()
    result = _diagnostics(field, mask)
    assert result["min_temperature_custom"] == -3.0
    assert result["domain_min_temperature_custom"] == 2.0
    assert result["domain_max_temperature_custom"] == 4.0
    assert result["domain_finite_ratio_temperature_custom"] == 1.0
    assert result["domain_nonfinite_count_temperature_custom"] == 0
    assert result["field_statistics_scope"] == "all_grid"
    assert result["domain_statistics_scope"] == "declared_domain"
    assert result["statistics_aggregation"] == "single_case"
    np.testing.assert_array_equal(field, original)


def test_outside_nan_remains_visible_without_invalidating_domain_statistics():
    mask = np.array([[0, 1], [1, 0]], dtype=np.float32)
    result = _diagnostics(np.array([[np.nan, 2.0], [4.0, -1.0]]), mask)
    assert result["finite_ratio_temperature_custom"] == 0.75
    assert result["min_temperature_custom"] == -1.0
    assert result["domain_min_temperature_custom"] == 2.0
    assert result["domain_finite_ratio_temperature_custom"] == 1.0
    assert result["domain_nonfinite_count_temperature_custom"] == 0


def test_active_nan_does_not_become_a_finite_subset_domain_minimum():
    mask = np.array([[0, 1], [1, 0]], dtype=np.float32)
    result = _diagnostics(np.array([[-3.0, np.nan], [4.0, -1.0]]), mask)
    assert np.isnan(result["domain_min_temperature_custom"])
    assert np.isnan(result["domain_max_temperature_custom"])
    assert result["domain_finite_ratio_temperature_custom"] == 0.5
    assert result["domain_nonfinite_count_temperature_custom"] == 1
    assert result["diagnostic_unavailable_reasons"]["domain_min_temperature_custom"] == "nonfinite_values_in_declared_domain"
    # The legacy all-grid finite-subset check remains explicitly available.
    assert result["min_temperature_custom"] == -3.0


def test_all_domain_statistics_use_the_full_grid_support():
    mask = np.ones((2, 2), dtype=np.float32)
    result = _diagnostics(np.array([[-3.0, 2.0], [4.0, -1.0]]), mask, domain_kind="all_domain")
    assert result["domain_kind"] == "all_domain"
    assert result["n_active"] == 4
    assert result["domain_min_temperature_custom"] == result["min_temperature_custom"] == -3.0
    assert result["domain_max_temperature_custom"] == result["max_temperature_custom"] == 4.0


def test_empty_domain_reports_unavailable_statistics_instead_of_zero_values():
    result = _diagnostics(np.ones((2, 2)), np.zeros((2, 2), dtype=np.float32))
    assert result["n_active"] == 0
    assert np.isnan(result["domain_min_temperature_custom"])
    assert np.isnan(result["domain_finite_ratio_temperature_custom"])
    assert result["diagnostic_unavailable_reasons"]["domain_min_temperature_custom"] == "empty_declared_domain"


def _window_result(field, mask):
    values = np.asarray(field, dtype=np.float32)
    return InferenceResult(fields_model={"temperature_custom": values},
        fields_phys={"temperature_custom": values}, derived={}, qoi={},
        diagnostics=_diagnostics(values, mask), geometry={"mask_plasma": mask})


def test_window_mean_labels_mean_of_sample_statistics_and_preserves_scope():
    mask = np.array([[0, 1], [1, 0]], dtype=np.float32)
    samples = [_window_result([[-1, 1], [5, -1]], mask), _window_result([[-1, 5], [1, -1]], mask)]
    result = aggregate_inference_results(samples, "window_mean")
    assert result.diagnostics["field_statistics_scope"] == "all_grid"
    assert result.diagnostics["domain_statistics_scope"] == "declared_domain"
    assert result.diagnostics["statistics_aggregation"] == "mean_of_sample_statistics"
    assert result.diagnostics["domain_min_temperature_custom"] == 1.0
    assert np.min(result.fields_phys["temperature_custom"][mask > 0.5]) == 3.0


def test_window_mean_does_not_overflow_finite_float32_fields():
    values = np.full((2, 2), 2e38, dtype=np.float32)
    sample = _window_result(values, np.ones_like(values))
    result = aggregate_inference_results([sample, sample], "window_mean")
    np.testing.assert_array_equal(result.fields_phys["temperature_custom"], values, strict=True)


def test_window_mean_propagates_unavailable_domain_range_and_nonfinite_count():
    mask = np.array([[0, 1], [1, 0]], dtype=np.float32)
    samples = [_window_result([[-1, 1], [5, -1]], mask), _window_result([[-1, np.nan], [1, -1]], mask)]
    result = aggregate_inference_results(samples, "window_mean")
    assert "domain_min_temperature_custom" not in result.diagnostics
    assert result.diagnostics["diagnostic_unavailable_reasons"]["domain_min_temperature_custom"] == "not_available_for_every_axis_sample"
    assert result.diagnostics["domain_nonfinite_count_temperature_custom"] == 0.5
    assert result.diagnostics["axis_sample_unavailable_reasons"]["1"]["domain_max_temperature_custom"] == "nonfinite_values_in_declared_domain"
