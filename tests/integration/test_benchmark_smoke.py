from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.benchmark.runner import BenchmarkRunner
from plasma_surrogate.cli.main import main
from plasma_surrogate.core.input_modes import input_mode_metadata_keys
from plasma_surrogate.core.run_bundle import RunBundleLoader
from plasma_surrogate.data.geometry_context import build_coord_grid
from plasma_surrogate.features.geometry_feature_store import hash_json
from plasma_surrogate.models.checkpoint import load_checkpoint
from tests._config_presets import (
    default_target_transforms_four_field_example,
    runtime_table_only,
    runtime_table_plus_structure,
)
from tests._runtime_requirements import require_torch_runtime


def test_benchmark_runner_smoke(tmp_path: Path):
    cfg = {
        "run_dir": str(tmp_path / "bench"),
        "runtime": runtime_table_only(),
        "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "cond_dim": 3, "seed": 0},
        "seed": 7,
        "inference": {
            "benchmark_probe": {"enabled": True},
            "diagnostics": {"maps": {"enabled": True}},
            "derived_fields": [{"id": "probe", "operator": "negative_gradient", "source": "phi"}],
            "derived_fields_strict": True,
            "qoi": {"uniformity": {"target": "ne"}},
            "optimize": {"n_trials": 1, "seed": 123, "space": {f"c{i}": [0.1, 0.1] for i in range(3)}},
        },
        "preprocessing": {
            "split": {"seed": 9, "ratios": [0.6, 0.2, 0.2]},
            "scalers": {
                "target_transforms": {
                    "ne": {
                        "value_transform": "identity",
                        "scaler": "zscore",
                        "fit_scope": "plasma_only",
                        "clip": {"mode": "none"},
                    },
                    "ni": {
                        "value_transform": "identity",
                        "scaler": "zscore",
                        "fit_scope": "plasma_only",
                        "clip": {"mode": "none"},
                    },
                    "Te": {
                        "value_transform": "identity",
                        "scaler": "zscore",
                        "fit_scope": "plasma_only",
                        "clip": {"mode": "none"},
                    },
                    "phi": {
                        "value_transform": "identity",
                        "scaler": "zscore",
                        "fit_scope": "all",
                        "clip": {"mode": "none"},
                    },
                }
            },
        },
        "models": {"global_mlp": {}},
        "eval_protocol": {"mode": "single"},
    }
    for typo in ({"benchmark_probe": {"enable": True}}, {"optimise": {}}):
        with pytest.raises(ValueError, match="benchmark.inference"):
            BenchmarkRunner({**cfg, "inference": typo})
    cfg_path = tmp_path / "bench.yaml"
    cfg["eval"] = {"mask_metrics": "plamsa_only", "primary_metric": "test_rmse_ne_plasma"}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="benchmark.eval.mask_metrics"):
        BenchmarkRunner.from_yaml(cfg_path).run()
    assert not (tmp_path / "bench" / "preprocessing").exists()

    cfg["eval"]["mask_metrics"] = "plasma_only"
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    runner = BenchmarkRunner.from_yaml(cfg_path)
    result = runner.run()
    assert result.leaderboard_path.exists()
    assert result.leaderboard[0]["evaluation_region"] == "plasma_only"
    probe_summary = json.loads((tmp_path / "bench" / "models" / "global_mlp" / "summary.json").read_text())
    single = tmp_path / "bench/models/global_mlp/inference/single"
    assert list(single.glob("*/diagnostics_maps.npz"))
    with np.load(next(single.glob("*/derived.npz"))) as derived:
        assert {"probe_x", "probe_y"} <= set(derived.files)
    assert probe_summary["batch_count"] > 0
    assert probe_summary["optimize"]["status"] == "succeeded"
    trials = tmp_path / "bench/models/global_mlp/inference/optimize/trials.json"
    (trial,) = json.loads(trials.read_text())["trials"]
    assert trial["cond"] == {"c0": 0.1, "c1": 0.1, "c2": 0.1}
    with (tmp_path / "bench" / "manifest.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    assert "model" not in manifest
    assert manifest["training"]["evaluation_protocol"]["primary_metric"] == "test_rmse_ne_plasma"
    assert manifest["artifacts"]["split_config"]["seed"] == 9
    assert manifest["artifacts"]["split_config"]["ratios"] == [0.6, 0.2, 0.2]
    assert set(manifest["artifacts"]["split"]["random"]) == {"train", "val", "test"}
    assert result.active_splits == manifest["artifacts"]["split"]
    assert result.lock_hash == manifest["artifacts"]["artifact_hashes"]["lock_hash"]
    assert "artifact_hashes" in manifest["artifacts"]
    assert manifest["artifacts"]["artifact_hashes"]["preprocessing"]["random"]
    assert not (tmp_path / "bench" / "resolved_benchmark.json").exists()
    for key in input_mode_metadata_keys():
        assert key in manifest["input_mode"]

    # A requested search can fail independently of valid test metrics.
    cfg["run_dir"] = str(tmp_path / "failure")
    cfg["inference"]["optimize"]["objective"] = {
        "terms": [{"key": "unavailable_measurement", "direction": "min"}],
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["fit", "--config", str(cfg_path)]) == 1
    failed = json.loads((tmp_path / "failure/summary.json").read_text())
    assert failed["invalid_models"][0]["probe_failed"]
    assert failed["invalid_models"][0]["primary_metric_reliable"]

    run_dir = tmp_path / "bench"
    checkpoint = run_dir / "models" / "global_mlp" / "checkpoints"
    meta_path = checkpoint / "meta.json"
    saved_meta = meta_path.read_bytes()
    cond = {"c0": 0.2, "c1": 0.4, "c2": 0.8}
    # An available coordinate file must not replace the normalized grid used by training.
    np.save(run_dir / "dataset" / "geometry" / "coord_grid.npy", 10 * build_coord_grid((8, 8)))
    request = tmp_path / "predict.yaml"
    request.write_text(
        yaml.safe_dump(
            {
                "run_dir": str(run_dir),
                "inference": {
                    "batch": {"enabled": True, "cases": [{"case_id": "requested", "cond": cond}]},
                    "qoi": {"enabled": False},
                },
                "checkpoint_dir": checkpoint.relative_to(run_dir).as_posix(),
            }
        ),
        encoding="utf-8",
    )
    assert main(["predict", "--config", str(request)]) == 0
    assert not (checkpoint.parent / "eval" / "test_predictions.npz").exists()
    with pytest.raises(FileNotFoundError, match="eval.save_test_predictions"):
        main(["evaluate", "--config", str(request)])
    prediction_dir = checkpoint.parent / "predictions"
    rows = json.loads((prediction_dir / "cases_summary.json").read_text(encoding="utf-8"))["cases"]
    assert [(row["role"], row["case_id"]) for row in rows] == [("batch", "requested")]
    assert meta_path.read_bytes() == saved_meta
    assert not (run_dir / "checkpoints").exists()
    bundle = RunBundleLoader.load(run_dir, load_model=False)
    meta = json.loads(saved_meta)
    transforms = bundle.transform_bundle(meta["scaler_fit_split"])
    cond_matrix = bundle.cond_schema_obj().encode(cond)[None, :]
    model = load_checkpoint(checkpoint)
    expected = transforms.inverse_field_dict(model.predict_fields(transforms.transform_cond(cond_matrix)))
    with np.load(prediction_dir / "single" / rows[0]["case_key"] / "fields_phys.npz") as fields:
        for target in meta["output_keys"]:
            np.testing.assert_allclose(fields[target], expected[target][0], rtol=1e-6)
    grid_path = run_dir / "featurization" / "geometry_cache" / "default" / "x_grid.npy"
    np.testing.assert_array_equal(np.load(grid_path)[:2], build_coord_grid((8, 8)))
    scaler_path = run_dir / "preprocessing" / "scalers" / "by_split" / "random" / "y_scalers.json"
    scalers = json.loads(scaler_path.read_text(encoding="utf-8"))
    scalers["ne"]["mean"][0] += 1.0
    scaler_path.write_text(json.dumps(scalers), encoding="utf-8")
    with pytest.raises(ValueError, match="transforms do not match the checkpoint"):
        main(["predict", "--config", str(request)])


@pytest.mark.torch_runtime
def test_common_profile_compares_same_family_with_actual_model_options(tmp_path: Path) -> None:
    require_torch_runtime()
    run_dir = tmp_path / "comparison"
    models_and_modes = {"fno": 3, "ffno": 4}
    interp_membership = {
        "train": [f"case_{i:03d}" for i in range(6)],
        "val": ["case_006", "case_007"],
        "test": ["case_008", "case_009"],
    }
    cfg = {
        "run_dir": str(run_dir),
        "runtime": runtime_table_plus_structure(),
        "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "seed": 3},
        "eval": {"interp_mode": "overlap", "primary_metric": "test_rmse_ne"},
        "eval_protocol": {"mode": "primary_axis", "primary_split": "interp"},
        "preprocessing": {
            "split": {
                "seed": 1,
                "ratios": [0.6, 0.2, 0.2],
                "fixed_interp": {"membership": interp_membership},
            },
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
            "coord_features": {"enabled": True, "channels_from_profile": "geom_v1_mainline"},
        },
        "models": {
            **{
                name: {"model_cfg": {"n_modes": modes, "spectral_cfg": {"width": 4, "n_layers": 1}}}
                for name, modes in models_and_modes.items()
            }
        },
        "train": {"epochs": 1},
    }
    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    assert main(["fit", "--config", str(config_path)]) == 0

    preprocessing = run_dir / "preprocessing"
    split = json.loads((preprocessing / "split" / "split_interp_v1.json").read_text(encoding="utf-8"))
    assert split == interp_membership
    scaler = json.loads(
        (preprocessing / "scalers" / "by_split" / "interp" / "cond_scaler.json").read_text(encoding="utf-8")
    )
    assert scaler["fit_train_case_ids_hash"] == hash_json({"case_ids": interp_membership["train"]})
    preprocessing_hashes = set()
    for model_name, n_modes in models_and_modes.items():
        model_dir = run_dir / "models" / model_name / "eval_protocol" / "interp"
        meta = json.loads((model_dir / "checkpoints" / "meta.json").read_text(encoding="utf-8"))
        summary = json.loads((model_dir / "summary.json").read_text(encoding="utf-8"))
        assert meta["model_cfg"]["n_modes"] == n_modes
        assert meta["scaler_fit_split"] == "interp"
        preprocessing_hashes.add(meta["preprocessing_hash"])
        assert math.isfinite(summary["rmse"]["ne"])
        assert summary["probe_skip_reason"] == "benchmark_probe_disabled"
        assert summary["batch_count"] == 0 and summary["single_qoi"] == {}
        assert summary["optimize"]["status"] == "skipped"
        assert summary["optimize"]["objective_value"] is None
        assert summary["optimize"]["search_value"] is None
        assert summary["optimize"]["feasible"] is False
        assert meta["model_id"] == model_name
        request = tmp_path / f"predict-{model_name}.yaml"
        checkpoint = model_dir / "checkpoints"
        request.write_text(
            yaml.safe_dump(
                {
                    "run_dir": str(run_dir),
                    "inference": {"single": {"cond": {"c0": 0.2, "c1": 0.4, "c2": 0.8}}, "qoi": {"enabled": False}},
                    "checkpoint_dir": checkpoint.relative_to(run_dir).as_posix(),
                }
            ),
            encoding="utf-8",
        )
        assert main(["predict", "--config", str(request)]) == 0
        prediction_dir = model_dir / "predictions"
        prediction = json.loads((prediction_dir / "summary.json").read_text(encoding="utf-8"))
        assert prediction["scaler_fit_split"] == "interp"
        assert prediction["weights_sha256"] == meta["weights_sha256"]
        with np.load(next(prediction_dir.glob("single/*/fields_phys.npz"))) as fields:
            assert fields["ne"].shape == (1, 8, 8)
            assert np.isfinite(fields["ne"]).all()
    assert len(preprocessing_hashes) == 1
