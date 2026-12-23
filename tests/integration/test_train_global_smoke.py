from __future__ import annotations

import csv
import numpy as np

from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.train import selection
from plasma_surrogate.train.trainer import Trainer


def test_run_global_saves_optimization_diagnostics(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(12, 3)).astype(np.float32)
    y = rng.normal(size=(12, 3 * 4 * 4)).astype(np.float32)
    model = GlobalMLP(
        input_dim=3,
        grid_shape=(4, 4),
        out_channels=3,
        output_keys=["density", "temperature", "potential"],
        seed=2,
    )
    trainer = Trainer(tmp_path / "train")
    out = trainer.run_global(
        model,
        x[:8],
        y[:8],
        x[8:10],
        y[8:10],
        epochs=2,
        lr=1e-2,
        batch_size_cases=3,
        shuffle_cases=True,
        seed=5,
        loss_cfg={"supervised": {"normalization": "sample_mean"}},
    )
    assert len(out.history) == 2
    diag_csv = tmp_path / "train" / "scalars" / "optimization_diagnostics.csv"
    with diag_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(out.history)


def test_run_global_spatial_selection_minimizes_and_restores_best_epoch(tmp_path, monkeypatch):
    rng = np.random.default_rng(11)
    x = rng.normal(size=(10, 2)).astype(np.float32)
    y = rng.normal(size=(10, 2 * 3 * 3)).astype(np.float32)
    model = GlobalMLP(
        input_dim=2,
        grid_shape=(3, 3),
        out_channels=2,
        output_keys=["density", "potential"],
        hidden=[4],
        dropout=0.0,
        seed=11,
    )
    scores = iter([3.0, 1.0, 2.0])
    epoch_predictions = []
    seen_distance: list[np.ndarray] = []
    seen_group_weights: list[dict[str, float]] = []

    def fake_spatial_objective(**kwargs):
        seen_distance.append(np.asarray(kwargs["distance_any"], dtype=np.float32))
        seen_group_weights.append(dict(kwargs["group_weights"] or {}))
        epoch_predictions.append(kwargs["pred"].copy())
        score = next(scores)
        return score, {
            "spatial_density": score + 0.1,
            "spatial_potential": score + 0.2,
            "spatial_group_density": score + 0.1,
            "spatial_group_electrostatic": score + 0.2,
        }

    monkeypatch.setattr(selection, "case_macro_spatial_objective", fake_spatial_objective)
    distance = np.ones((3, 3), dtype=np.float32)
    out = Trainer(tmp_path / "train_spatial_select").run_global(
        model,
        x[:7],
        y[:7],
        x[7:],
        y[7:],
        epochs=3,
        lr=1e-2,
        supervised_mask=np.ones((3, 3), dtype=np.float32),
        supervised_distance=distance,
        selection_cfg={
            "mode": "best_val_spatial_objective",
            "warmup_epochs": 0,
            "eval_every_n_epochs": 1,
            "target_role_schema": {
                "targets": [
                    {"id": "density", "field_family": "density"},
                    {"id": "potential", "field_family": "electrostatic"},
                ]
            },
        },
    )

    assert len(seen_distance) == 3
    assert all(item.shape == (3, *distance.shape) for item in seen_distance)
    assert all(np.array_equal(item, np.broadcast_to(distance, item.shape)) for item in seen_distance)
    assert seen_group_weights == [{"density": 0.5, "electrostatic": 0.5}] * 3
    assert out.history[1]["selected_epoch_flag"] == 1.0
    assert out.history[1]["selected_epoch_score"] == 1.0
    assert all(np.isnan(row["selected_epoch_score"]) for row in out.history if not row["selected_epoch_flag"])
    assert out.history[-1]["selection_mode_effective"] == "best_val_spatial_objective"
    assert out.history[-1]["selection_objective_version"] == "case_macro_spatial_rmse_v3"
    assert out.history[1]["selection_score_density"] == 1.1
    assert out.history[1]["selection_score_group_electrostatic"] == 1.2
    restored = model.forward(x[7:]).reshape(epoch_predictions[1].shape)
    np.testing.assert_array_equal(restored, epoch_predictions[1])
    assert not np.array_equal(restored, epoch_predictions[-1])
