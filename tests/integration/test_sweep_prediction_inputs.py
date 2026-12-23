"""The ordinary sweep winner remains usable through public inference/evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.benchmark import runner as benchmark_module
from plasma_surrogate.cli.main import main
from tests._config_presets import default_target_transforms_four_field_example, runtime_table_plus_structure
from tests._runtime_requirements import require_torch_runtime


pytestmark = pytest.mark.torch_runtime


@pytest.mark.parametrize(
    "name,model_cfg",
    [
        ("ffno", {"n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}}),
        (
            "coord_mlp_fourier",
            {
                "cond_hidden": [4],
                "latent_dim": 4,
                "decoder_hidden": [4],
                "embedding": {"type": "fourier", "n_frequencies": 2},
            },
        ),
        ("deeponet_plasma", {"hidden_dim": 8, "latent_dim": 4, "branch_mode": "cond_only"}),
    ],
)
def test_public_sweep_selected_spatial_and_geometry_inputs_are_reusable(tmp_path, monkeypatch, name, model_cfg):
    require_torch_runtime()
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    selected_cfg = {
        "epochs": 2,
        "lr": 0.001,
        "model_cfg": model_cfg,
        "input_features": {
            "mode": "geom_feature_pack",
            "features": ["x", "y", "mask_plasma", "distance_signed", "distance_any"],
            "distance_transform": {"mode": "raw"},
        },
        "selection": {"mode": "best_val_loss"},
    }
    if name == "deeponet_plasma":
        selected_cfg["operator_mode"] = "plain"
    output = tmp_path / "result"
    cfg = {
        "run_dir": str(output),
        "seed": 7,
        "runtime": runtime_table_plus_structure(adapter_mode="auto"),
        "dataset": {"type": "synthetic", "n_cases": 12, "height": 8, "width": 8, "cond_dim": 3, "seed": 9},
        "eval_protocol": {"mode": "single"},
        "preprocessing": {
            "split": {"seed": 1, "ratios": [0.6, 0.2, 0.2]},
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
            "coord_features": {
                "enabled": True,
                "channels_from_profile": "geom_v1_mainline",
                "scaling": {"enabled": True},
            },
        },
        "eval": {"primary_metric": "test_rmse_ne", "mask_metrics": "plasma_only", "save_test_predictions": False},
        "inference": {"benchmark_probe": {"enabled": False}},
        "sweep": {"params": {f"models.{name}.lr": [0.001, 0.002]}, "objective": {"model_id": name}},
        "models": {name: selected_cfg},
        "train": {"loss": {"supervised": {"mask": "plasma_only"}}, "physics": {"enabled": False}},
    }
    observed = {}
    train = benchmark_module.train_split

    def observe_training(**kwargs):
        assert kwargs["evaluate_test"] is False
        result = train(**kwargs)
        assert result.pred_eval == result.true_eval == result.metrics == {}
        checkpoint = kwargs["model_dir"] / "checkpoints"
        observed[str(kwargs["model_dir"])] = {
            "checkpoint": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()
            },
            "cases": {case["case_id"]: case for case in kwargs["dataset"].cases},
            "mask": np.array(kwargs["geom_ctx"].mask_plasma, copy=True),
        }
        return result

    monkeypatch.setattr(benchmark_module, "train_split", observe_training)
    config = tmp_path / "sweep.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["fit", "--config", str(config)]) == 0
    assert len(observed) == 2
    root = output / "sweep"
    final = json.loads((root / "locked_best_result.json").read_text(encoding="utf-8"))
    winner = Path(final["best_trial"]["output_dir"])
    directory = winner / "models" / name
    expected = observed[str(directory)]
    checkpoint = directory / "checkpoints"
    assert final["status"] == "succeeded" and final["retrained_for_test"] is False
    assert json.loads((checkpoint / "meta.json").read_text())["test_evaluation"]["status"] == "not_requested"
    for trial in (root / "trials").iterdir():
        if trial != winner:
            assert not list(trial.glob("models/**/test_predictions.npz"))
    archive_path = directory / "eval/test_predictions.npz"
    with np.load(archive_path) as pairs:
        case_ids, targets = pairs["case_ids"].tolist(), pairs["targets"].tolist()
        assert targets == ["ne", "ni", "Te", "phi"]
        for index, case_id in enumerate(case_ids):
            for target_index, target in enumerate(targets):
                np.testing.assert_array_equal(
                    pairs[f"true_{target_index}"][index, 0], expected["cases"][case_id]["y"][target]
                )
            np.testing.assert_array_equal(pairs["mask_plasma"][index], expected["mask"])
        predicted = {target: pairs[f"pred_{index}"].copy() for index, target in enumerate(targets)}
    selected_request = Path(final["evaluation_requests"][f"{name}/random"])
    assert main(["evaluate", "--config", str(selected_request)]) == 0
    evaluation = json.loads((directory / "eval/summary.json").read_text(encoding="utf-8"))
    assert evaluation["status"] == "succeeded"
    assert evaluation["n_cases"] == len(case_ids) and evaluation["targets"] == targets
    request = yaml.safe_load(selected_request.read_text(encoding="utf-8"))
    request["inference"] = {
        "batch": {
            "cases": [
                {
                    "case_id": case_id,
                    "cond": expected["cases"][case_id]["cond"],
                    "geom": {"geom_id": "default"},
                    "axis": {"mode": "steady", "value": float(expected["cases"][case_id]["axis"])},
                }
                for case_id in case_ids
            ]
        },
        "qoi": {"enabled": False},
        "derived_fields": [],
    }
    inference_config = tmp_path / "infer_selected.yaml"
    inference_config.write_text(yaml.safe_dump(request), encoding="utf-8")
    assert main(["predict", "--config", str(inference_config)]) == 0
    prediction_root = directory / "predictions"
    rows = json.loads((prediction_root / "cases_summary.json").read_text(encoding="utf-8"))["cases"]
    assert [row["case_id"] for row in rows] == case_ids
    for index, row in enumerate(rows):
        with np.load(prediction_root / row["artifacts"]["fields_phys"]) as fields:
            for target in targets:
                np.testing.assert_allclose(fields[target], predicted[target][index], rtol=1e-6, atol=1e-6)
        with np.load(prediction_root / row["artifacts"]["geometry"]) as geometry:
            np.testing.assert_array_equal(np.squeeze(geometry["mask_plasma"]), expected["mask"])
    assert {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()
    } == expected["checkpoint"]


def test_public_sweep_replays_case_material_inputs_and_varying_domains(tmp_path, monkeypatch, case_structure_dataset):
    require_torch_runtime()
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    dataset, case_ids, held_out_cond = case_structure_dataset
    y, x = np.indices((8, 8), dtype=np.float32)
    masks = {}
    for index, case_id in enumerate(case_ids):
        structure_file = dataset / f"{case_id}-structure.npz"
        with np.load(structure_file) as raw:
            arrays = {name: raw[name] for name in raw.files if name not in {"valid_field_mask", "outside_mask"}}
        masks[case_id] = (y > index % 3).astype(np.float32)
        arrays["mask_plasma"] = masks[case_id]
        arrays["material_coefficient"] = (0.5 + index * 0.1 + 0.4 * (x >= 2 + index % 3)).astype(np.float32)
        np.savez(structure_file, **arrays)
    membership = {"train": case_ids[:6], "val": case_ids[6:8], "test": case_ids[8:]}
    output = tmp_path / "varying_sweep"
    cfg = {
        "run_dir": str(output),
        "seed": 7,
        "runtime": runtime_table_plus_structure(adapter_mode="auto"),
        "dataset": {
            "type": "csv_npz",
            "root": str(dataset),
            "cond_columns": ["power"],
            "structure_npz_column": "structure_npz",
            "targets": [
                {"id": "voltage", "source_key": "potential_v", "units": "V", "role": "potential"},
                {"id": "electrons", "source_key": "density_m3", "units": "m^-3", "role": "density_electron"},
            ],
        },
        "eval_protocol": {"mode": "primary_axis", "primary_split": "interp"},
        "preprocessing": {
            "split": {"seed": 1, "fixed_interp": {"membership": membership, "only": True}},
            "scalers": {
                "target_transforms": {
                    name: {
                        "value_transform": "identity",
                        "scaler": "zscore",
                        "fit_scope": "plasma_only",
                        "clip": {"mode": "none"},
                    }
                    for name in ("voltage", "electrons")
                }
            },
            "coord_features": {
                "enabled": True,
                "channels_from_profile": "geom_v1_mainline",
                "case_varying_domain": True,
                "case_input_fields": {"material_coefficient": "1"},
                "scaling": {"enabled": True, "fit_scope": "train_split"},
            },
        },
        "eval": {"primary_metric": "test_rmse_voltage_plasma", "mask_metrics": "plasma_only"},
        "inference": {"benchmark_probe": {"enabled": False}},
        "sweep": {"params": {"models.ffno.lr": [0.001, 0.002]}, "objective": {"model_id": "ffno"}},
        "models": {
            "ffno": {
                "epochs": 2,
                "selection": {"mode": "best_val_loss"},
                "model_cfg": {"n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}},
            }
        },
        "train": {"loss": {"supervised": {"mask": "plasma_only"}}, "physics": {"enabled": False}},
    }
    config = tmp_path / "varying_sweep.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["fit", "--config", str(config)]) == 0
    root = output / "sweep"
    final = json.loads((root / "locked_best_result.json").read_text(encoding="utf-8"))
    winner = Path(final["best_trial"]["output_dir"])
    directory = winner / "models/ffno/eval_protocol/interp"
    checkpoint = directory / "checkpoints"
    original = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
    metadata = json.loads((checkpoint / "meta.json").read_text())
    assert metadata["test_evaluation"]["status"] == "not_requested"
    assert "material_coefficient" in metadata["input_feature_channels"]
    assert final["retrained_for_test"] is False
    for trial in (root / "trials").iterdir():
        if trial != winner:
            assert not list(trial.glob("models/**/test_predictions.npz"))
    with np.load(directory / "eval/test_predictions.npz") as archive:
        assert archive["case_ids"].tolist() == membership["test"]
        assert archive["targets"].tolist() == ["voltage", "electrons"]
        active = np.stack([masks[case_id] for case_id in membership["test"]]) > 0.5
        assert not np.array_equal(active[0], active[1])
        np.testing.assert_array_equal(archive["mask_plasma"] > 0.5, active)
        predictions = {}
        rmse = {}
        for column, (target, source) in enumerate((("voltage", "potential_v"), ("electrons", "density_m3"))):
            predictions[target] = archive[f"pred_{column}"].copy()
            for row, case_id in enumerate(membership["test"]):
                with np.load(dataset / f"{case_id}-fields.npz") as raw:
                    np.testing.assert_array_equal(archive[f"true_{column}"][row, 0], raw[source])
            error = (predictions[target][:, 0].astype(np.float64) - archive[f"true_{column}"][:, 0])[active]
            rmse[target] = float(np.sqrt(np.mean(error**2)))
    request_file = Path(final["evaluation_requests"]["ffno/interp"])
    assert main(["evaluate", "--config", str(request_file)]) == 0
    summary = json.loads((directory / "eval/summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "succeeded" and summary["metric_region"] == "plasma_only"
    for target, expected_rmse in rmse.items():
        assert summary["rmse_plasma"][target] == pytest.approx(expected_rmse)
    request = yaml.safe_load(request_file.read_text(encoding="utf-8"))
    request["inference"] = {
        "qoi": {"enabled": False},
        "derived_fields": [],
        "batch": {
            "cases": [
                {
                    "case_id": case_id,
                    "cond": held_out_cond,
                    "geom": {"structure_npz": str(dataset / f"{case_id}-structure.npz")},
                }
                for case_id in membership["test"]
            ]
        },
    }
    infer_request = tmp_path / "varying_infer.yaml"
    infer_request.write_text(yaml.safe_dump(request), encoding="utf-8")
    assert main(["predict", "--config", str(infer_request)]) == 0
    prediction_root = directory / "predictions"
    rows = json.loads((prediction_root / "cases_summary.json").read_text(encoding="utf-8"))["cases"]
    assert [row["case_id"] for row in rows] == membership["test"]
    for row_index, row in enumerate(rows):
        with np.load(prediction_root / row["artifacts"]["fields_phys"]) as fields:
            for target, values in predictions.items():
                np.testing.assert_allclose(fields[target], values[row_index], rtol=1e-6, atol=1e-6)
        with np.load(prediction_root / row["artifacts"]["geometry"]) as geometry:
            np.testing.assert_array_equal(np.squeeze(geometry["mask_plasma"]), masks[row["case_id"]])
    assert {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()
    } == original
