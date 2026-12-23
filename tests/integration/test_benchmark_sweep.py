"""Public sweeps select comparable validation fits, then reuse their saved models."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.benchmark import runner as benchmark_module
from plasma_surrogate.cli.main import main
from tests._config_presets import runtime_table_only


@pytest.fixture(autouse=True)
def independent_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _request(tmp_path: Path, mode: str = "primary_axis") -> dict:
    dataset = tmp_path / "data"
    dataset.mkdir()
    yy, xx = np.mgrid[:6, :6]
    with (dataset / "index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "axis", "drive", "fields_npz"])
        for i in range(12):
            field = (300 + 15 * i + 2 * xx - 3 * yy + i * xx).astype(np.float32)
            np.savez(dataset / f"c{i}.npz", temperature=field)
            writer.writerow([f"c{i}", 0, i, f"c{i}.npz"])
    return {
        "run_dir": str(tmp_path / "result"),
        "seed": 19,
        "runtime": runtime_table_only(),
        "dataset": {
            "type": "csv_npz",
            "root": str(dataset),
            "cond_columns": ["drive"],
            "targets": [{"id": "temperature", "units": "K"}],
        },
        "eval_protocol": {"mode": mode, "primary_split": "interp"},
        "preprocessing": {
            "split": {"seed": 9, "ratios": [0.6, 0.2, 0.2]},
            "scalers": {
                "target_transforms": {
                    "temperature": {
                        "value_transform": "identity",
                        "scaler": "zscore",
                        "fit_scope": "all",
                        "clip": {"mode": "none"},
                    },
                }
            },
        },
        "eval": {"mask_metrics": "none", "save_test_predictions": False},
        "inference": {"benchmark_probe": {"enabled": False}},
        "sweep": {"params": {"models.global_mlp.lr": [0.01, 0.02]}},
        "models": {
            "global_mlp": {
                "epochs": 2,
                "lr": 0.01,
                "model_cfg": {"hidden": [4]},
                "selection": {"mode": "best_val_loss"},
            }
        },
        "train": {"loss": {"supervised": {"mask": "none"}}},
    }


def _write(tmp_path: Path, cfg: dict) -> Path:
    path = tmp_path / "request.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "mode,lanes",
    [
        ("single", ["random"]),
        ("primary_axis", ["interp"]),
        ("dual_axis", ["interp", "extrap"]),
    ],
)
def test_public_sweep_defers_test_and_reuses_selected_checkpoint(tmp_path, monkeypatch, mode, lanes):
    cfg = _request(tmp_path, mode)
    training, evaluations = [], []
    train = benchmark_module.train_split
    evaluate = benchmark_module.evaluate_fitted_checkpoint

    def observe_training(**kwargs):
        assert kwargs["evaluate_test"] is False
        result = train(**kwargs)
        assert result.pred_eval == result.true_eval == result.metrics == {}
        assert result.held_out_path is None
        training.append((kwargs["model_dir"], result.checkpoint_meta))
        return result

    def observe_evaluation(**kwargs):
        checkpoint = kwargs["model_dir"] / "checkpoints"
        before = {p.name: p.read_bytes() for p in checkpoint.iterdir() if p.is_file()}
        result = evaluate(**kwargs)
        assert before == {p.name: p.read_bytes() for p in checkpoint.iterdir() if p.is_file()}
        evaluations.append((kwargs["model_dir"], result.checkpoint_meta))
        return result

    monkeypatch.setattr(benchmark_module, "train_split", observe_training)
    monkeypatch.setattr(benchmark_module, "evaluate_fitted_checkpoint", observe_evaluation)
    path = _write(tmp_path, cfg)
    assert main(["fit", "--config", str(path)]) == 0
    assert len(training) == 2 * len(lanes)
    assert len(evaluations) == len(lanes)
    root = Path(cfg["run_dir"]) / "sweep"
    winner = json.loads((root / "best_trial.json").read_text())
    selected = Path(winner["output_dir"])
    locked = json.loads((root / "winner_lock.json").read_text())
    final = json.loads((root / "locked_best_result.json").read_text())
    assert final["retrained_for_test"] is False
    assert Path(final["locked_leaderboard"]) == selected / "leaderboard.csv"
    assert not (root / "best_locked_run").exists()
    assert {p for p, _ in evaluations} == {p for p, _ in training if p.is_relative_to(selected)}
    assert len(list(root.glob("trials/*/models/**/test_predictions.npz"))) == len(lanes)
    for directory, metadata in evaluations:
        assert metadata["test_evaluation"]["status"] == "not_requested"
        identity = locked["checkpoints"][f"global_mlp/{metadata['scaler_fit_split']}"]
        assert identity["training_run_id"] == metadata["training_run_id"]
        assert identity["weights_sha256"] == metadata["weights_sha256"]
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["test_evaluation"]["status"] == "completed"
        with np.load(directory / "eval/test_predictions.npz") as pairs:
            truth, prediction = pairs["true_0"], pairs["pred_0"]
            for i, case_id in enumerate(pairs["case_ids"].tolist()):
                with np.load(tmp_path / "data" / f"{case_id}.npz") as raw:
                    np.testing.assert_array_equal(truth[i, 0], raw["temperature"])
            expected_rmse = float(np.sqrt(np.mean((truth.astype(float) - prediction) ** 2)))
            assert summary["rmse"]["temperature"] == pytest.approx(expected_rmse)
        request = final["evaluation_requests"][f"global_mlp/{metadata['scaler_fit_split']}"]
        assert main(["evaluate", "--config", request]) == 0
    # A repeat must preserve the first run rather than overwrite selected assets.
    with pytest.raises(FileExistsError, match="overwrite existing sweep"):
        main(["fit", "--config", str(path)])


@pytest.mark.parametrize("change", ["membership", "objective", "scale"])
def test_public_sweep_rejects_incomparable_values_before_final_test(tmp_path, change):
    cfg = _request(tmp_path, "single")
    cfg["sweep"]["params"] = {
        "membership": {"preprocessing.split.seed": [9, 12]},
        "objective": {
            "models.global_mlp.selection": [
                {"mode": "best_val_loss"},
                {
                    "mode": "best_val_spatial_objective",
                    "warmup_epochs": 0,
                    "eval_every_n_epochs": 1,
                    "spatial": {"boundary_weight": 0.0},
                },
            ]
        },
        "scale": {"preprocessing.scalers.target_transforms.temperature.scaler": ["zscore", "minmax"]},
    }[change]
    with pytest.raises(ValueError, match="identical.*membership|comparison conditions differ"):
        main(["fit", "--config", str(_write(tmp_path, cfg))])
    root = Path(cfg["run_dir"]) / "sweep"
    assert not (root / "best_trial.json").exists()
    assert not list(root.glob("trials/*/models/**/test_predictions.npz"))


@pytest.mark.torch_runtime
def test_sweep_reports_every_explicit_model_of_selected_trial(tmp_path):
    from tests._runtime_requirements import require_torch_runtime

    require_torch_runtime()
    cfg = _request(tmp_path)
    cfg["sweep"]["objective"] = {"model_id": "global_mlp"}
    cfg["models"]["global_densemlp"] = {
        "epochs": 2,
        "model_cfg": {"width": 4, "blocks": 1, "growth_rate": 2},
    }
    assert main(["fit", "--config", str(_write(tmp_path, cfg))]) == 0
    root = Path(cfg["run_dir"]) / "sweep"
    locked = json.loads((root / "winner_lock.json").read_text())
    assert set(locked["final_models"]) == {"global_mlp", "global_densemlp"}
    assert set(locked["checkpoints"]) == {"global_mlp/interp", "global_densemlp/interp"}
    selected = Path(locked["best_trial"]["output_dir"])
    assert len(list(selected.glob("models/**/test_predictions.npz"))) == 2
    for trial in (root / "trials").iterdir():
        if trial != selected:
            assert not list(trial.glob("models/**/test_predictions.npz"))


@pytest.mark.parametrize("key", ["run_dir", "sweep.params"])
def test_sweep_does_not_treat_output_control_as_a_search_parameter(tmp_path, key):
    cfg = _request(tmp_path)
    cfg["sweep"]["params"] = {key: [str(tmp_path / "existing")]}
    with pytest.raises(ValueError, match="reserved run_dir or sweep"):
        main(["fit", "--config", str(_write(tmp_path, cfg))])
    assert not (tmp_path / "existing").exists()
    assert not (tmp_path / "result" / "sweep").exists()
    assert not (tmp_path / "result" / "models").exists()
