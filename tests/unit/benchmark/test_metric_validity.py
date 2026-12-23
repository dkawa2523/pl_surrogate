import math

import pytest

from plasma_surrogate.benchmark.runner import (
    BenchmarkRunner,
    _attach_primary_metric_status,
)
from plasma_surrogate.benchmark.planning import resolve_primary_metric_config


def test_r2_plasma_mean_requires_all_requested_targets_to_be_finite() -> None:
    row = {
        "test_r2_electron_density_plasma": float("-inf"),
        "test_r2_ion_density_plasma": 0.1,
        "test_r2_electron_temperature_plasma": 0.2,
        "test_r2_potential_plasma": 0.3,
    }

    value, valid, invalid = BenchmarkRunner._r2_plasma_mean_status(
        row,
        target_vars=["electron_density", "ion_density", "electron_temperature", "potential"],
    )

    assert math.isnan(value)
    assert valid is False
    assert invalid == ["electron_density"]


def test_r2_plasma_mean_uses_all_requested_targets_when_valid() -> None:
    row = {
        "test_r2_electron_density_plasma": 0.1,
        "test_r2_ion_density_plasma": 0.3,
        "test_r2_electron_temperature_plasma": 0.5,
        "test_r2_potential_plasma": 0.7,
    }

    value, valid, invalid = BenchmarkRunner._r2_plasma_mean_status(
        row,
        target_vars=["electron_density", "ion_density", "electron_temperature", "potential"],
    )

    assert value == 0.4
    assert valid is True
    assert invalid == []


def test_primary_metric_reliability_uses_target_metric_validity() -> None:
    row = {
        "surrogate_quality_score": 0.4,
        "test_rmse_electron_density_plasma": 1.0,
        "test_r2_electron_density_plasma": 0.1,
        "test_rmse_ion_density_plasma": 1.0,
        "test_r2_ion_density_plasma": 0.2,
    }

    _attach_primary_metric_status(
        row,
        primary_metric="surrogate_quality_score",
        model_name="ffno",
        target_vars=["electron_density", "ion_density"],
    )

    assert row["primary_metric_value"] == 0.4
    assert row["target_metrics_valid"] is True
    assert row["primary_metric_reliable"] is True


def test_primary_rmse_remains_reliable_when_r2_is_undefined() -> None:
    row = {
        "evaluation_region": "all_domain",
        "test_rmse_target": 2.0,
        "test_rmse_target_plasma": float("nan"),
        "test_r2_target": float("nan"),
    }

    _attach_primary_metric_status(row, primary_metric="test_rmse_target", model_name="example", target_vars=["target"])
    assert row["primary_metric_reliable"] is True

    _attach_primary_metric_status(row, primary_metric="test_r2_target", model_name="example", target_vars=["target"])
    assert row["primary_metric_reliable"] is False


def test_explicit_unknown_primary_metric_is_a_setting_error() -> None:
    with pytest.raises(ValueError, match="benchmark.eval.primary_metric='test_rmse_typo'.*not available"):
        _attach_primary_metric_status(
            {"test_rmse_target": 2.0}, primary_metric="test_rmse_typo", model_name="example", target_vars=["target"],
        )


def test_primary_metric_default_is_single_target_rmse_min() -> None:
    primary_metric, objective_mode = resolve_primary_metric_config({}, target_vars=["target"])

    assert primary_metric == "test_rmse_target"
    assert objective_mode == "min"


def test_primary_metric_accepts_explicit_product_metric() -> None:
    primary_metric, objective_mode = resolve_primary_metric_config(
        {"primary_metric": "surrogate_quality_score", "objective_mode": "min"}, target_vars=["a", "b"],
    )

    assert primary_metric == "surrogate_quality_score"
    assert objective_mode == "min"


def test_dual_axis_row_combines_interp_and_extrap_metrics() -> None:
    split_rows = {
        "interp": {
            "model_id": "global_mlp",
            "surrogate_quality_score": 1.0,
            "test_r2_ne_plasma": 0.8,
            "test_r2_Te_plasma": 0.6,
            "validation_selection_value": 0.9,
            "validation_selection_mode": "max",
            "validation_selection_reliable": True,
            "validation_selected_epoch": 154,
            "target_metrics_valid": True,
            "scaler_train_only": True,
            "quality_score_definition_hash": "same-contract",
            "_diagnostics": {"surrogate_quality_score": 1.0, "quality_component": 0.1},
        },
        "extrap": {
            "model_id": "global_mlp",
            "surrogate_quality_score": 3.0,
            "test_r2_ne_plasma": 0.4,
            "test_r2_Te_plasma": 0.2,
            "validation_selection_value": 0.5,
            "validation_selection_mode": "max",
            "validation_selection_reliable": True,
            "validation_selected_epoch": 52,
            "target_metrics_valid": True,
            "scaler_train_only": True,
            "quality_score_definition_hash": "same-contract",
            "_diagnostics": {"surrogate_quality_score": 3.0, "quality_component": 0.3},
        },
    }

    row = BenchmarkRunner._combine_dual_axis_rows(
        split_rows=split_rows,
        primary_split="interp",
        interp_weight=0.25,
        extrap_weight=0.75,
        target_vars=["ne", "Te"],
    )

    assert math.isclose(row["surrogate_quality_score"], 2.5)
    assert math.isclose(row["surrogate_quality_score_dual"], 2.5)
    assert row["quality_score_dual_reliable"] is True
    assert row["surrogate_quality_score_interp"] == 1.0
    assert row["surrogate_quality_score_extrap"] == 3.0
    assert math.isclose(row["test_r2_plasma_mean_interp"], 0.7)
    assert math.isclose(row["test_r2_plasma_mean_extrap"], 0.3)
    assert math.isclose(row["test_r2_plasma_mean_dual"], 0.4)
    assert math.isclose(row["validation_selection_value"], 0.6)
    assert math.isclose(row["validation_selection_value_dual"], 0.6)
    assert row["validation_selection_mode"] == "max"
    assert row["validation_selection_reliable"] is True
    assert row["validation_selected_epoch"] == 154
    assert row["validation_selected_epoch_interp"] == 154.0
    assert row["validation_selected_epoch_extrap"] == 52.0
    assert row["scaler_train_only"] is True
    assert row["scaler_train_only_interp"] is True
    assert row["scaler_train_only_extrap"] is True
    assert "surrogate_quality_score" not in row["_diagnostics"]
    assert row["_diagnostics"]["surrogate_quality_score_interp"] == 1.0
    assert row["_diagnostics"]["surrogate_quality_score_extrap"] == 3.0

    split_rows["extrap"]["validation_selection_objective_version"] = "different"
    split_rows["extrap"]["probe_failed"] = True
    mixed = BenchmarkRunner._combine_dual_axis_rows(
        split_rows=split_rows, primary_split="interp", interp_weight=0.25, extrap_weight=0.75,
        target_vars=("ne", "Te"),
    )
    assert not mixed["validation_selection_reliable"]
    assert math.isnan(mixed["validation_selection_value"])
    assert mixed["probe_failed"]


def test_dual_axis_quality_and_validation_fail_closed_when_one_lane_is_invalid() -> None:
    split_rows = {
        "interp": {
            "model_id": "fno",
            "surrogate_quality_score": 0.1,
            "test_r2_ne_plasma": 0.9,
            "validation_selection_value": 0.8,
            "validation_selection_mode": "max",
            "validation_selection_reliable": True,
            "target_metrics_valid": True,
            "quality_score_definition_hash": "same-contract",
        },
        "extrap": {
            "model_id": "fno",
            "surrogate_quality_score": 0.9,
            "test_r2_ne_plasma": 0.2,
            "validation_selection_value": 0.2,
            "validation_selection_mode": "max",
            "validation_selection_reliable": False,
            "target_metrics_valid": False,
            "quality_score_definition_hash": "same-contract",
        },
    }

    row = BenchmarkRunner._combine_dual_axis_rows(
        split_rows=split_rows,
        primary_split="interp",
        interp_weight=0.5,
        extrap_weight=0.5,
        target_vars=["ne"],
    )

    assert math.isnan(float(row["surrogate_quality_score"]))
    assert math.isnan(float(row["surrogate_quality_score_dual"]))
    assert row["quality_score_dual_reliable"] is False
    assert math.isnan(float(row["validation_selection_value"]))
    assert math.isnan(float(row["validation_selection_value_dual"]))
    assert row["validation_selection_reliable"] is False
    assert row["target_metrics_valid"] is False
