from __future__ import annotations

import copy
import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[3] / "experiments/foundation/run_gec_spatial_accuracy.py"


def _runner(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("gec_spatial_accuracy", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _physical_result(score=1.0):
    return {"score": score, "per_target": {name: {
        "relative_rmse_mean": 0.02, "gradient_relative_l2_mean": 0.2,
        "negative_fraction_mean": 0.0, "floor_hit_count": 0, "true_floor_hit_count": 0,
    } for name in ("ne", "ni", "Te", "phi")}}


def test_validation_requires_density_gradient_improvement_even_with_lower_aggregate(monkeypatch):
    runner = _runner(monkeypatch)
    baseline = _physical_result()
    candidate = _physical_result(0.8)
    candidate["per_target"]["ni"]["gradient_relative_l2_mean"] = 0.1
    assert runner.validation_eligibility(candidate, baseline) == ["ne:physical_gradient_not_improved"]
    candidate["per_target"]["ne"]["gradient_relative_l2_mean"] = 0.1
    assert runner.validation_eligibility(candidate, baseline) == []


def test_validation_preserves_each_target_accuracy_and_rejects_floor_actions(monkeypatch):
    runner = _runner(monkeypatch)
    baseline = _physical_result()
    candidate = copy.deepcopy(baseline)
    candidate["score"] = 0.8
    for target in ("ne", "ni"):
        candidate["per_target"][target]["gradient_relative_l2_mean"] = 0.1
    candidate["per_target"]["Te"]["relative_rmse_mean"] = 0.02100001
    candidate["per_target"]["ne"]["floor_hit_count"] = 1
    assert set(runner.validation_eligibility(candidate, baseline)) == {
        "Te:validation_relative_rmse_exceeds_baseline_times1.05", "ne:negative_or_floor_action",
    }


def test_nan_aggregate_does_not_become_a_validation_success(monkeypatch):
    runner = _runner(monkeypatch)
    baseline = _physical_result()
    candidate = _physical_result(float("nan"))
    for target in ("ne", "ni"):
        candidate["per_target"][target]["gradient_relative_l2_mean"] = 0.1
    assert runner.validation_eligibility(candidate, baseline) == ["physical_spatial_score_not_improved"]


def test_spatial_acceptance_rejects_temperature_sign_regression_despite_rmse_pass(monkeypatch):
    runner = _runner(monkeypatch)
    baseline = _physical_result()
    candidate = _physical_result(0.8)
    for target in ("ne", "ni"):
        candidate["per_target"][target]["gradient_relative_l2_mean"] = 0.1
    candidate["per_target"]["Te"]["negative_fraction_mean"] = 0.0001
    gate = runner.spatial_acceptance(candidate, baseline, {"status": "passed"})
    assert gate["status"] == "failed"
    assert gate["reasons"] == ["Te:negative_temperature"]


def test_spatial_acceptance_keeps_original_rmse_and_per_target_preservation_gates(monkeypatch):
    runner = _runner(monkeypatch)
    baseline = _physical_result()
    candidate = _physical_result(0.8)
    for target in ("ne", "ni"):
        candidate["per_target"][target]["gradient_relative_l2_mean"] = 0.1
    candidate["per_target"]["phi"]["relative_rmse_mean"] = 0.03
    candidate["per_target"]["ne"]["true_floor_hit_count"] = 1
    gate = runner.spatial_acceptance(candidate, baseline, {"status": "failed"})
    assert gate["status"] == "failed"
    assert set(gate["reasons"]) == {
        "phi:known_regression_relative_rmse_exceeds_baseline_times1.05",
        "original_four_rmse_gate_not_passed", "ne:active_truth_floor_action",
    }


def test_spatial_acceptance_requires_observed_improvement_instead_of_completed_training(monkeypatch):
    runner = _runner(monkeypatch)
    baseline = _physical_result()
    unchanged = copy.deepcopy(baseline)
    gate = runner.spatial_acceptance(unchanged, baseline, {"status": "passed"})
    assert gate["status"] == "failed"
    assert set(gate["reasons"]) == {
        "physical_spatial_score_not_improved", "ne:physical_gradient_not_improved", "ni:physical_gradient_not_improved",
    }
    improved = _physical_result(0.8)
    for target in ("ne", "ni"):
        improved["per_target"][target]["gradient_relative_l2_mean"] = 0.1
    assert runner.spatial_acceptance(improved, baseline, {"status": "passed"})["status"] == "passed"
