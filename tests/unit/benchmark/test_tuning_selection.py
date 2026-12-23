from __future__ import annotations

import math

import pytest

from plasma_surrogate.benchmark.tuning_selection import (
    require_validation_objective,
    validation_selection_from_history,
)


def test_validation_selection_uses_val_loss_for_last_mode() -> None:
    out = validation_selection_from_history([{"epoch": 3, "val_loss": 0.25}])

    assert out["validation_selection_value"] == 0.25
    assert out["validation_selection_mode"] == "min"
    assert out["validation_selection_reliable"] is True


def test_validation_selection_uses_spatial_score_with_min_direction() -> None:
    out = validation_selection_from_history(
        [
            {
                "epoch": 2,
                "val_loss": 0.01,
                "selected_epoch_flag": 1,
                "selected_epoch_score": 0.42,
                "selection_mode_effective": "best_val_spatial_objective",
                "selection_objective_version": "case_macro_spatial_rmse_v1",
                "selection_valid_flag": 1,
            }
        ]
    )

    assert out["validation_selection_metric"] == "selected_epoch_score"
    assert out["validation_selection_value"] == 0.42
    assert out["validation_selection_mode"] == "min"
    assert out["validation_selection_objective_version"] == "case_macro_spatial_rmse_v1"
    assert out["validation_selection_reliable"] is True


def test_require_validation_objective_requires_recorded_validation() -> None:
    with pytest.raises(ValueError, match="validation_selection_value"):
        require_validation_objective({"surrogate_quality_score": 0.01})


def test_empty_history_is_not_a_finite_outer_objective() -> None:
    out = validation_selection_from_history([])
    assert math.isnan(out["validation_selection_value"])
    assert out["validation_selection_reliable"] is False


def test_real_zero_selected_validation_score_is_not_dropped_for_unmeasured_epochs():
    rows = [
        {"epoch": 0, "val_loss": 0.1, "selection_evaluated": 0,
         "selected_epoch_score": float("nan"), "selection_mode_effective": "best_val_spatial_objective"},
        {"epoch": 1, "val_loss": 0.2, "selection_evaluated": 1, "selection_valid_flag": 1,
         "selected_epoch_flag": 1, "selected_epoch_score": 0.0,
         "selection_mode_effective": "best_val_spatial_objective"},
        {"epoch": 2, "val_loss": 0.0, "selection_evaluated": 0,
         "selected_epoch_score": float("nan"), "selection_mode_effective": "best_val_spatial_objective"},
    ]
    objective = validation_selection_from_history(rows)
    assert require_validation_objective(objective) == (0.0, "min")
    assert objective["validation_selected_epoch"] == 1


def test_unmeasured_selected_metric_is_not_a_reliable_zero_score():
    objective = validation_selection_from_history([{
        "epoch": 0, "selected_epoch_flag": 1, "selected_epoch_score": 0.0,
        "selection_mode_effective": "best_val_spatial_objective", "selection_evaluated": 0,
    }])
    assert objective["validation_selection_reliable"] is False
    assert objective["validation_selection_invalid_reason"] == "selection_metric_not_measured"
    with pytest.raises(ValueError, match="unavailable or unreliable"):
        require_validation_objective(objective)


def test_training_history_distinguishes_measured_zero_from_unmeasured_scores(tmp_path, monkeypatch):
    import csv
    import numpy as np
    from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
    from plasma_surrogate.train import selection, trainer as trainer_module

    scores = iter([0.0, 1.0])

    def measured_score(**kwargs):
        score = next(scores)
        return score, {"spatial_field": score, "spatial_effective_weight_field": 1.0}

    monkeypatch.setattr(selection, "case_macro_spatial_objective", measured_score)
    model = GlobalMLP(input_dim=2, grid_shape=(3, 3), out_channels=1, output_keys=["field"], hidden=[4], seed=7)
    cond = np.zeros((4, 2), dtype=np.float32)
    target = np.ones((4, 9), dtype=np.float32)
    out = trainer_module.Trainer(tmp_path / "train").run_global(
        model, cond[:2], target[:2], cond[2:], target[2:], epochs=5,
        selection_cfg={"mode": "best_val_spatial_objective", "warmup_epochs": 1,
                       "eval_every_n_epochs": 2, "spatial": {"boundary_weight": 0.0}},
    )
    assert [int(row["selection_evaluated"]) for row in out.history] == [0, 1, 0, 1, 0]
    for epoch in (0, 2, 4):
        assert np.isnan(out.history[epoch]["val_balance_score"])
        assert np.isnan(out.history[epoch]["selection_score_field"])
        assert np.isnan(out.history[epoch]["selection_effective_weight_field"])
    assert out.history[1]["val_balance_score"] == out.history[1]["selected_epoch_score"] == 0.0
    assert out.history[1]["selection_effective_weight_field"] == 1.0
    assert all(np.isnan(row["selected_epoch_score"]) for row in out.history if not row["selected_epoch_flag"])
    assert require_validation_objective(validation_selection_from_history(out.history)) == (0.0, "min")
    with (tmp_path / "train/scalars/metrics.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert require_validation_objective(validation_selection_from_history(saved)) == (0.0, "min")
