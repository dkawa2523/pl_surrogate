import pytest

from plasma_surrogate.benchmark.planning import evaluation_plan, protocol_axes
from plasma_surrogate.pipeline.runtime_context import model_names, read_data
from tests._config_presets import runtime_table_only


def test_dual_axes_and_explicit_targets():
    plan = evaluation_plan({
        "eval_protocol": {"mode": "dual_axis"},
        "eval": {"primary_metric": "surrogate_quality_score", "target_vars_for_score": ["ne", "phi"],
                 "region_bands": {"boundary_in_px": 3.0}},
    }, ["ne", "ni", "phi"])
    assert plan.split_names == ("interp", "extrap")
    assert plan.target_vars == ("ne", "phi")
    assert plan.region_bands["boundary_in_px"] == 3.0


def test_unknown_target_and_mixed_units_require_explicit_selection():
    with pytest.raises(ValueError, match="target_vars_for_score"):
        evaluation_plan({"eval": {"target_vars_for_score": ["missing"]}}, ["ne"])
    with pytest.raises(ValueError, match="primary_metric.*multiple targets"):
        evaluation_plan({}, ["ne", "phi"])


def test_check_all_model_inputs_and_allow_distinct_runs_of_same_model():
    cfg = {"runtime": runtime_table_only(), "models": {"a": {"kind": "global_mlp"}, "b": {"kind": "global_mlp"}}}
    assert model_names(cfg) == ["a", "b"]
    with pytest.raises(ValueError, match="model/input_mode mismatch.*fno"):
        model_names({**cfg, "models": {**cfg["models"], "fno": {}}})
    for models in ({}, {"../bad": {}}, ["global_mlp"]):
        with pytest.raises(ValueError, match="models"):
            model_names({**cfg, "models": models})


def test_comparison_requires_explicit_data_and_supported_split(tmp_path):
    request = {"run_dir": str(tmp_path), "runtime": runtime_table_only()}
    with pytest.raises(ValueError, match="dataset"):
        read_data(request)
    with pytest.raises(ValueError, match="cv.enabled"):
        read_data({**request, "cv": {"enabled": True}})


def test_single_target_defaults_to_requested_region_rmse():
    for settings, expected in [({}, "test_rmse_field"), ({"mask_metrics": "plasma_only"}, "test_rmse_field_plasma")]:
        plan = evaluation_plan({"eval": settings}, ["field"])
        assert plan.primary_metric == expected
        assert plan.objective_mode == "min"


@pytest.mark.parametrize("a,b", [(0, 0), (1, -0.1), (float("nan"), 1), (1, float("inf"))])
def test_invalid_dual_weights(a, b):
    with pytest.raises(ValueError, match="interp_weight and extrap_weight"):
        protocol_axes({"eval_protocol": {"mode": "dual_axis", "interp_weight": a, "extrap_weight": b}})
