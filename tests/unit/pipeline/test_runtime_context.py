from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
import yaml

from plasma_surrogate.cli.main import main
from plasma_surrogate.pipeline.workflows import execute
from plasma_surrogate.data.geometry_context import build_coord_grid
from plasma_surrogate.core.config import read_config, write_config
from plasma_surrogate.infer import Predictor
from plasma_surrogate.pipeline.runtime_context import prepare_data, read_data
from tests._config_presets import default_target_transforms_four_field_example, runtime_table_only


@pytest.fixture
def run_cfg(tmp_path):
    path, run_dir = tmp_path / "cfg.yaml", tmp_path / "run"
    cfg = {
        "run_dir": str(run_dir),
        "runtime": runtime_table_only(),
        "dataset": {"type": "synthetic", "n_cases": 8, "height": 8, "width": 8, "cond_dim": 3, "seed": 3},
        "preprocessing": {
            "split": {"seed": 1, "ratios": [0.6, 0.2, 0.2]},
            "axis_schema": {"mode": "steady", "harmonics": 1},
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
        },
        "models": {"global_mlp": {"kind": "global_mlp", "phi_mode": "direct", "epochs": 2, "lr": 0.01}},
        "inference": {"single": {"cond": {"c0": 0.2, "c1": 0.4, "c2": 0.6}}},
    }
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path, run_dir


def _temperature_dataset(root: Path, values, shape=(4, 4)) -> dict:
    """Minimal table-only CSV input with temperature in kelvin."""
    dataset = root / "inputs"
    dataset.mkdir()
    rows = ["case_id,axis,power,fields_npz"]
    for i, value in enumerate(values):
        np.savez(dataset / f"{i}.npz", temperature=np.full(shape, value, dtype=np.float32))
        rows.append(f"c{i},0,{100 + 20 * i},{i}.npz")
    (dataset / "index.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {
        "run_dir": str(root / "run"), "runtime": runtime_table_only(),
        "dataset": {"type": "csv_npz", "root": str(dataset), "cond_columns": ["power"],
                    "targets": [{"id": "temperature", "units": "K"}]},
        "preprocessing": {"scalers": {"target_transforms": {"temperature": {"scaler": "zscore", "fit_scope": "all"}}}},
        "models": {"global_mlp": {"epochs": 2, "model_cfg": {"hidden": [4]}}},
        "train": {"loss": {"supervised": {"mask": "none"}}},
    }


def test_generated_paths_keep_split_and_warm_start_sources_from_another_cwd(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "generated" / "nested" / "config.yaml"
    source.mkdir()
    membership = source / "split.json"
    weights = source / "weights.npz"
    membership.write_text('{"train": ["a"], "val": ["b"], "test": ["c"]}')
    np.savez(weights, x=np.asarray([3.0]))
    write_config(destination, {
        "run_dir": "results",
        "preprocessing": {"split": {"fixed_interp": {"path": "split.json"}}},
        "models": {"global_resmlp": {"initial_weights_path": "weights.npz"}},
        "inference": {"batch": {"geom": {"structure_npz": "material.npz"}}},
        "evaluation": {"predictions_path": "paired_predictions.npz"},
    }, base_dir=source)
    monkeypatch.chdir(tmp_path)
    resolved = read_config(destination)
    assert Path(resolved["preprocessing"]["split"]["fixed_interp"]["path"]) == membership
    assert Path(resolved["models"]["global_resmlp"]["initial_weights_path"]) == weights
    assert Path(resolved["run_dir"]) == source / "results"
    assert Path(resolved["inference"]["batch"]["geom"]["structure_npz"]) == source / "material.npz"
    assert Path(resolved["evaluation"]["predictions_path"]) == source / "paired_predictions.npz"


@pytest.mark.parametrize("value", [None, "", 7])
def test_evaluation_archive_requires_a_nonempty_path(tmp_path, value):
    path = tmp_path / "evaluate.yaml"
    path.write_text(yaml.safe_dump({"evaluation": {"predictions_path": value}}), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation.predictions_path must be a nonempty path"):
        read_config(path)


def test_cli_evaluate_external_archive_keeps_identity_and_does_not_copy(run_cfg, tmp_path, monkeypatch, capsys):
    config, run = run_cfg
    execute("fit", config)
    capsys.readouterr()
    assert main(["evaluate", "--config", str(config)]) == 0
    default = json.loads((run / "eval/summary.json").read_text())
    assert json.loads(capsys.readouterr().out)["predictions_path"] == str(run / "eval/test_predictions.npz")
    weights_before = (run / "checkpoints/weights.npz").read_bytes()
    meta_before = (run / "checkpoints/meta.json").read_bytes()
    # Only this temporary fixture is relocated; evaluation itself never copies pairs.
    external = tmp_path / "separately_saved/paired_predictions.npz"
    external.parent.mkdir()
    (run / "eval/test_predictions.npz").replace(external)
    original = external.read_bytes()
    request = tmp_path / "requests/evaluate.yaml"
    write_config(request, {"run_dir": str(run), "evaluation": {"predictions_path": str(external)}}, base_dir=tmp_path)
    assert not Path(yaml.safe_load(request.read_text())["evaluation"]["predictions_path"]).is_absolute()
    elsewhere = tmp_path / "another_working_directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert main(["evaluate", "--config", str(request)]) == 0
    assert json.loads(capsys.readouterr().out)["predictions_path"] == str(external)
    actual = json.loads((run / "eval/summary.json").read_text())
    assert actual == {**default, "predictions_path": str(external)}
    assert not (run / "eval/test_predictions.npz").exists()
    assert external.read_bytes() == original
    with np.load(external) as archive:
        arrays = {key: archive[key] for key in archive.files}
    # The external selector retains the normal helper's identity and content checks.
    for name, value, message in (
        ("checkpoint_hash", np.asarray("another-checkpoint"), "different checkpoint"),
        ("case_ids", arrays["case_ids"][::-1], "case.*target order"),
        ("targets", arrays["targets"][::-1], "case.*target order"),
        ("metric_region", np.asarray("all_domain" if arrays["metric_region"].item() == "plasma_only" else "plasma_only"), "payload hash"),
    ):
        wrong = external.parent / f"wrong_{name}.npz"
        np.savez_compressed(wrong, **{**arrays, name: value})
        write_config(request, {"run_dir": str(run), "evaluation": {"predictions_path": str(wrong)}}, base_dir=tmp_path)
        with pytest.raises(ValueError, match=message):
            main(["evaluate", "--config", str(request)])
    missing = external.parent / "missing.npz"
    write_config(request, {"run_dir": str(run), "evaluation": {"predictions_path": str(missing)}}, base_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="evaluation.predictions_path"):
        main(["evaluate", "--config", str(request)])
    assert external.read_bytes() == original
    assert (run / "checkpoints/weights.npz").read_bytes() == weights_before
    assert (run / "checkpoints/meta.json").read_bytes() == meta_before


def test_benchmark_and_sweep_cli_report_undefined_required_metric(tmp_path):
    cfg = _temperature_dataset(tmp_path, [300.0] * 8)
    output = Path(cfg["run_dir"])
    cfg["preprocessing"]["split"] = {"fixed_interp": {"only": True, "membership": {
        "train": ["c0", "c1", "c2", "c3"], "val": ["c4", "c5"], "test": ["c6", "c7"],
    }}}
    cfg["eval_protocol"] = {"mode": "primary_axis", "primary_split": "interp"}
    cfg["eval"] = {"primary_metric": "test_r2_temperature", "objective_mode": "max", "save_test_predictions": True}
    path = tmp_path / "benchmark.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["fit", "--config", str(path)]) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "invalid"
    assert summary["invalid_models"][0]["invalid_targets"] == ""
    assert summary["invalid_models"][0]["primary_metric_reliable"] is False
    cfg["sweep"] = {"params": {"models.global_mlp.lr": [0.01, 0.02]}}
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["fit", "--config", str(path)]) == 1
    report = json.loads((output / "sweep" / "locked_best_result.json").read_text())
    assert report["status"] == "invalid"
    scripted = tmp_path / "runs"
    run = scripted / "seed_411/n8/global_mlp"
    script_config = scripted / "configs/seed_411/n8/global_mlp.yaml"
    cfg.update(seed=411, run_dir=str(run))
    write_config(script_config, cfg, base_dir=tmp_path)
    command = [
        sys.executable, str(Path(__file__).resolve().parents[3] / "scripts/run_benchmarkrun_ext0520.py"),
        "--sizes", "8", "--models", "global_mlp", "--seeds", "411",
        "--run-root", str(scripted), "--load-profile", "normal", "--stop-on-failure",
    ]
    record = run.parent / ".records/global_mlp/execution.json"
    for attempt in ("initial", "retry"):
        completed = subprocess.run(command, capture_output=True, text=True)
        assert completed.returncode == 1, completed.stdout + completed.stderr
        if attempt == "initial":
            first = record.read_bytes()
            assert json.loads(first)["status"] == "failed"
            assert json.loads((run / "sweep/locked_best_result.json").read_text())["status"] == "invalid"
        else:
            assert record.read_bytes() == first
            assert "Different or failed run" in completed.stderr


def test_preparation_reuses_loaded_cases_and_fitted_split(run_cfg):
    config, run = run_cfg
    ctx = read_data(read_config(config))
    assert ctx.run_dir == run and ctx.axis_mode == "steady"
    assert len(ctx.dataset.cases) == 8
    bundle = prepare_data(ctx, reuse=True)
    assert ctx.feature_meta["feature_hash"]
    assert set(bundle.split("random")) == {"train", "val", "test"}
    assert prepare_data(ctx) is bundle


def test_training_does_not_save_a_checkpoint_without_an_epoch(run_cfg) -> None:
    cfg_path, run_dir = run_cfg
    cfg = read_config(cfg_path)
    cfg["models"]["global_mlp"]["epochs"] = 0
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match=r"models\.global_mlp\.epochs.*at least one epoch"):
        execute("fit", cfg_path)
    assert not (run_dir / "checkpoints" / "weights.npz").exists()


def test_audit_cannot_relabel_preprocessing_from_another_split(run_cfg) -> None:
    cfg_path, run_dir = run_cfg
    execute("prepare", cfg_path)
    resolved_path = run_dir / "resolved_config.yaml"
    previous_config = resolved_path.read_text(encoding="utf-8")

    cfg = read_config(cfg_path)
    cfg["preprocessing"]["split"]["seed"] = 17
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    execute("audit", cfg_path)

    assert resolved_path.read_text(encoding="utf-8") == previous_config
    with pytest.raises(ValueError, match="preprocessing differs.*run prepare again"):
        execute("fit", cfg_path)


def test_failed_preprocess_cannot_publish_partial_artifacts(run_cfg, tmp_path) -> None:
    cfg_path, run_dir = run_cfg
    execute("fit", cfg_path)

    failing_path = tmp_path / "failing.yaml"
    cfg = read_config(cfg_path)
    cfg["preprocessing"]["coord_grid_source"] = "coord_grid"
    failing_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="coord_grid_source"):
        execute("prepare", failing_path)
    for operation in ("predict", "evaluate"):
        with pytest.raises(FileNotFoundError, match="resolved_config.yaml"):
            execute(operation, cfg_path)
    assert execute("fit", cfg_path)["status"] == "succeeded"
    assert execute("evaluate", cfg_path)["target_metrics_valid"] is True


def test_preprocess_rejects_target_grid_that_differs_from_geometry(tmp_path: Path) -> None:
    cfg = _temperature_dataset(tmp_path, range(8), shape=(8, 8))
    geometry = tmp_path / "inputs/geometry"
    geometry.mkdir()
    mask = np.ones((6, 6), dtype=np.float32)
    mask[0] = 0
    np.save(geometry / "mask_plasma.npy", mask)
    config = tmp_path / "config.yaml"
    write_config(config, cfg, base_dir=tmp_path)
    with pytest.raises(ValueError, match="shape") as error:
        main(["prepare", "--config", str(config)])
    assert "c0" in str(error.value)
    assert not (tmp_path / "run/resolved_config.yaml").exists()


def test_public_model_reuse_paths_physical_values_and_visualization(run_cfg, tmp_path, monkeypatch):
    cfg_path, run_dir = run_cfg
    cfg = read_config(cfg_path)
    cond = cfg["inference"]["single"]["cond"]
    cfg["inference"]["qoi"] = {"enabled": False}
    write_config(cfg_path, cfg, base_dir=tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    execute("fit", cfg_path)
    engine = Predictor.load(run_dir, inference={"qoi": {"enabled": False}})
    with pytest.raises(ValueError, match="inference.*qoii"):
        Predictor.load(run_dir, inference={"qoii": {"enabled": False}})
    predicted = engine.predict(cond)
    inputs = np.asarray([[cond[key] for key in engine.cond_schema.order]], dtype=np.float32)
    raw = engine.model.predict_fields(engine.transforms.transform_cond(inputs))
    expected = engine.transforms.inverse_field_dict({"phi": raw["phi"]})["phi"][0]
    np.testing.assert_allclose(predicted.fields_phys["phi"], expected, rtol=1e-6)
    result = execute("predict", cfg_path)
    row, = json.loads(Path(result["cases_summary"]["json"]).read_text(encoding="utf-8"))["cases"]
    with np.load(run_dir / "inference" / row["artifacts"]["fields_phys"]) as fields:
        np.testing.assert_allclose(fields["phi"], expected, rtol=1e-6)
    with np.load(run_dir / "inference" / row["artifacts"]["geometry"]) as geometry:
        np.testing.assert_array_equal(geometry["coord_grid"], predicted.geometry["coord_grid"])
    assert main(["plot", "--config", str(cfg_path)]) == 0
    assert (run_dir / "viz" / "summary.json").is_file()
    missing_request = tmp_path / "missing-input.yaml"
    missing_request.write_text(yaml.safe_dump({"run_dir": str(run_dir)}), encoding="utf-8")
    with pytest.raises(ValueError, match="inference requires"):
        execute("predict", missing_request)


def test_cli_distinguishes_failed_objectives_and_no_feasible_solution(run_cfg) -> None:
    config, run_dir = run_cfg
    execute("fit", config)
    cfg = read_config(config)
    cfg["inference"] = {"qoi": {"uniformity": {"target": "ne"}}, "optimize": {
        "backend": "random", "n_trials": 2,
        "space": {name: [0.0, 1.0] for name in ("c0", "c1", "c2")},
        "objective": {"mode": "weighted_sum", "terms": [{"key": "unavailable_measurement", "direction": "min"}]},
        "output": {"save_fields": "top_k", "top_k": 1},
    }}
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["predict", "--config", str(config)]) == 1
    summary = json.loads((run_dir / "inference/summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    optimize = cfg["inference"]["optimize"]
    optimize.pop("objective")
    optimize["constraints"] = [{"key": "uniformity", "upper": -1e30}]
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["predict", "--config", str(config)]) == 0
    best = json.loads((run_dir / "inference/optimize/best.json").read_text(encoding="utf-8"))
    assert best["status"] == "no_feasible"
    assert best["feasible"] is False
    assert best["best_cond"] == {}
    assert best["objective_value"] is None


def test_runtime_metadata_contract_flows_to_checkpoint_infer_and_evaluate(
    run_cfg, tmp_path,
    assert_input_mode_metadata_keys,
) -> None:
    cfg_path, run_dir = run_cfg

    execute("fit", cfg_path)

    checkpoint_meta = json.loads((run_dir / "checkpoints" / "meta.json").read_text(encoding="utf-8"))
    assert_input_mode_metadata_keys(checkpoint_meta)
    assert checkpoint_meta["input_mode_effective"] == "table_only"
    assert checkpoint_meta["structure_feature_profile_effective"] == "none"
    assert checkpoint_meta["structure_adapter_mode_effective"] == "none"
    assert checkpoint_meta["geometry_provider_mode_effective"] == "fixed"
    assert checkpoint_meta["target_schema_hash"]
    assert checkpoint_meta["feature_schema_hash"]

    infer_out = execute("predict", cfg_path)
    infer_summary = json.loads(Path(infer_out["summary"]).read_text(encoding="utf-8"))
    assert_input_mode_metadata_keys(infer_summary)

    evaluate_out = execute("evaluate", cfg_path)
    evaluate_summary = json.loads(Path(evaluate_out["summary"]).read_text(encoding="utf-8"))
    assert_input_mode_metadata_keys(evaluate_summary)
    assert evaluate_summary["source"] == "held_out_predictions"
    assert evaluate_summary["model_type"] == "global_mlp"
    with np.load(run_dir / "eval" / "test_predictions.npz") as pairs:
        assert pairs["targets"][0] == "ne"
        expected = np.sqrt(np.mean((pairs["true_0"] - pairs["pred_0"]) ** 2))
        reference, variant = pairs["case_ids"][:2].tolist()
        mask = (pairs["mask_plasma"][0] > 0.5) & (pairs["mask_plasma"][1] > 0.5)
        true_delta = np.diff(pairs["true_0"][:2, 0].astype(np.float64), axis=0)[0][mask]
        pred_delta = np.diff(pairs["pred_0"][:2, 0].astype(np.float64), axis=0)[0][mask]
    assert evaluate_summary["rmse"]["ne"] == pytest.approx(expected)
    pair_cfg = tmp_path / "case-pair.yaml"
    pair_cfg.write_text(yaml.safe_dump({
        "run_dir": str(run_dir), "evaluation": {"case_pairs": [{"reference": reference, "variant": variant}]},
    }), encoding="utf-8")
    pair_out = execute("evaluate", pair_cfg)
    pair_summary = json.loads(Path(pair_out["summary"]).read_text(encoding="utf-8"))["case_pairs"]
    metrics = pair_summary["pairs"][0]["targets"]["ne"]
    assert pair_summary["region"] == "plasma_intersection"
    assert metrics["relative_l2"] == pytest.approx(np.linalg.norm(pred_delta - true_delta) / np.linalg.norm(true_delta))

    # Evaluation uses the paired fields even if the previously reported metric changed.
    (run_dir / "eval" / "test_metrics.json").write_text('{"rmse":{"ne":0}}', encoding="utf-8")
    assert execute("evaluate", cfg_path)["target_metrics_valid"] is True
    assert json.loads(Path(evaluate_out["summary"]).read_text(encoding="utf-8"))["rmse"]["ne"] == pytest.approx(expected)

    pairs_path = run_dir / "eval" / "test_predictions.npz"
    with np.load(pairs_path) as pairs:
        incomplete = {name: pairs[name] for name in pairs.files if name != "pred_0"}
    np.savez_compressed(pairs_path, **incomplete)
    pipeline_config = tmp_path / "evaluate-only.yaml"
    pipeline_config.write_text(
        yaml.safe_dump({"run_dir": str(run_dir), "steps": ["evaluate"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="payload hash"):
        main(["run", "--config", str(pipeline_config)])

    previous_pairs = pairs_path.read_bytes()
    execute("fit", cfg_path)
    assert execute("evaluate", cfg_path)["status"] == "succeeded"
    pairs_path.write_bytes(previous_pairs)
    with pytest.raises(ValueError, match="different checkpoint"):
        execute("evaluate", cfg_path)


def test_runtime_rejects_incompatible_model_schema_and_weights(run_cfg, tmp_path) -> None:
    cfg_path, run_dir = run_cfg
    execute("fit", cfg_path)

    cfg = read_config(cfg_path)
    cfg["models"] = {"global_resmlp": {"kind": "global_resmlp"}}
    wrong_model = tmp_path / "wrong-model.yaml"
    wrong_model.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for operation in ("predict", "evaluate"):
        with pytest.raises(ValueError, match="does not match checkpoint"):
            execute(operation, wrong_model)

    role_path = run_dir / "preprocessing/schema.json"
    original = role_path.read_text(encoding="utf-8")
    roles = json.loads(original)
    roles["targets"][0]["positive"] = False
    role_path.write_text(json.dumps(roles), encoding="utf-8")
    with pytest.raises(ValueError, match="schema contents"):
        execute("predict", cfg_path)
    role_path.write_text(original, encoding="utf-8")

    scaler_path = run_dir / "preprocessing" / "scalers" / "by_split" / "random" / "y_scalers.json"
    original = scaler_path.read_text(encoding="utf-8")
    scalers = json.loads(original)
    scalers["phi"]["mean"][0] += 10.0
    scaler_path.write_text(json.dumps(scalers), encoding="utf-8")
    with pytest.raises(ValueError, match="transforms do not match the checkpoint"):
        execute("predict", cfg_path)
    scaler_path.write_text(original, encoding="utf-8")

    with (run_dir / "checkpoints" / "weights.npz").open("ab") as weights:
        weights.write(b"old or replaced weights")
    with pytest.raises(ValueError, match="weights.npz does not match"):
        execute("evaluate", cfg_path)


def test_infer_rejects_changed_coordinates_and_reference_geometry(run_cfg) -> None:
    cfg_path, run_dir = run_cfg
    cfg = read_config(cfg_path)
    cfg["preprocessing"]["coord_grid_source"] = "coord_grid"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    coord_path = run_dir / "dataset" / "geometry" / "coord_grid.npy"
    coord_path.parent.mkdir(parents=True)
    coords = build_coord_grid((8, 8))
    np.save(coord_path, coords)
    execute("fit", cfg_path)
    assert "single_qoi" in execute("predict", cfg_path)

    coords[0, 0, 0] += 0.125
    np.save(coord_path, coords)
    with pytest.raises(ValueError, match="infer: geometry coordinate grid differs from the fitted preprocessing grid"):
        execute("predict", cfg_path)
    coords[0, 0, 0] -= 0.125
    np.save(coord_path, coords)

    mask_path = coord_path.with_name("mask_plasma.npy")
    mask = np.load(mask_path)
    mask[1, 0] = 0.0
    np.save(mask_path, mask)
    with pytest.raises(ValueError, match="infer: base geometry differs from the fitted preprocessing geometry"):
        execute("predict", cfg_path)


def test_preparation_rejects_unsupported_sampling_settings(run_cfg):
    config, run = run_cfg
    cfg = read_config(config)
    cfg["preprocessing"]["sampling"] = {"delta_edge": 1.0, "delta_bulk": 3.0}
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=r"preprocessing\.sampling.*delta_bulk.*delta_edge"):
        execute("prepare", config)
    assert not (run / "resolved_config.yaml").exists()


def test_training_and_scalers_use_the_same_fixed_split(run_cfg) -> None:
    cfg_path, run_dir = run_cfg
    execute("prepare", cfg_path)
    split_dir = run_dir / "preprocessing" / "split"
    random = json.loads((split_dir / "split_random_v1.json").read_text(encoding="utf-8"))
    fixed = {key: list(random[key]) for key in ("train", "val", "test")}
    fixed["train"][0], fixed["test"][0] = fixed["test"][0], fixed["train"][0]

    cfg = read_config(cfg_path)
    source = cfg_path.with_name("fixed.json")
    source.write_text(json.dumps(fixed), encoding="utf-8")
    cfg["preprocessing"]["split"]["fixed_interp"] = {"path": source.name}
    cfg["preprocessing"]["scalers"]["fit_split"] = "interp"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    execute("prepare", cfg_path)
    assert execute("fit", cfg_path)["split"] == "interp"
    with np.load(run_dir / "eval" / "test_predictions.npz") as evaluation:
        assert evaluation["case_ids"].tolist() == fixed["test"]

    saved = split_dir / "split_interp_v1.json"
    fixed["val"][0], fixed["test"][0] = fixed["test"][0], fixed["val"][0]
    source.write_text(json.dumps(fixed), encoding="utf-8")
    with pytest.raises(ValueError, match="fixed_interp.path membership changed.*run prepare"):
        execute("fit", cfg_path)
    source.unlink()
    assert execute("evaluate", cfg_path)["status"] == "succeeded"
    source.write_text(json.dumps(fixed), encoding="utf-8")
    execute("prepare", cfg_path)
    execute("fit", cfg_path)
    with np.load(run_dir / "eval" / "test_predictions.npz") as evaluation:
        assert evaluation["case_ids"].tolist() == fixed["test"]

    fixed["val"][0], fixed["test"][0] = fixed["test"][0], fixed["val"][0]
    saved.write_text(json.dumps(fixed), encoding="utf-8")
    with pytest.raises(ValueError, match="train/validation/test memberships"):
        execute("fit", cfg_path)
    saved.write_text(json.dumps(random), encoding="utf-8")
    with pytest.raises(ValueError, match="train cases do not match the fitted scalers"):
        execute("fit", cfg_path)


def test_infer_selected_checkpoint_validates_preprocessing_and_saved_prediction_config(run_cfg, tmp_path) -> None:
    cfg_path, run_dir = run_cfg
    execute("fit", cfg_path)

    lane = Path("models/global_mlp/checkpoints")
    checkpoint_dir = run_dir / lane
    copytree(run_dir / "checkpoints", checkpoint_dir)
    metadata_path = checkpoint_dir / "meta.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    request_path = tmp_path / "infer.yaml"
    write_config(request_path, {
        "run_dir": str(run_dir), "inference": read_config(cfg_path)["inference"], "checkpoint_dir": lane.as_posix(),
    }, base_dir=tmp_path)
    result = execute("predict", request_path)
    assert Path(result["cases_summary"]["json"]).is_file()

    for key in ("preprocessing_hash", "prediction_config", "scaler_fit_split"):
        metadata_path.write_text(json.dumps({k: v for k, v in metadata.items() if k != key}), encoding="utf-8")
        with pytest.raises(ValueError, match="missing required fields"):
            execute("predict", request_path)

    metadata_path.write_text(json.dumps({**metadata, "preprocessing_hash": "another-run"}), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match the checkpoint"):
        execute("predict", request_path)


def test_audit_does_not_generate_geometry_or_features(run_cfg) -> None:
    config, run_dir = run_cfg
    assert main(["audit", "--config", str(config)]) == 0
    assert (run_dir / "data_cleaning" / "report.json").is_file()
    assert not (run_dir / "dataset").exists()
    assert not (run_dir / "featurization").exists()


def test_feature_only_reads_declared_geometry(tmp_path: Path) -> None:
    geometry = tmp_path / "inputs" / "geometry"
    geometry.mkdir(parents=True)
    np.save(geometry / "mask_plasma.npy", np.ones((4, 4), dtype=np.float32))
    config = tmp_path / "features.yaml"
    run_dir = tmp_path / "run"
    config.write_text(yaml.safe_dump({
        "run_dir": str(run_dir), "runtime": runtime_table_only(),
        "dataset": {"type": "csv_npz", "root": "inputs"},
    }), encoding="utf-8")
    assert main(["features", "--config", str(config)]) == 0
    assert (run_dir / "featurization" / "geometry_cache_index.json").is_file()
    assert not (tmp_path / "inputs" / "index.csv").exists()


def test_table_only_full_domain_pipeline_needs_no_plasma_geometry(tmp_path: Path) -> None:
    cfg = _temperature_dataset(tmp_path, range(300, 312))
    cfg["preprocessing"]["split"] = {"seed": 7, "ratios": [0.6, 0.2, 0.2]}
    cfg["inference"] = {"single": {"cond": {"power": 150}}, "qoi": {"enabled": False}}
    config = tmp_path / "pipeline.yaml"
    run_dir = Path(cfg["run_dir"])
    write_config(config, cfg, base_dir=tmp_path)
    assert main(["run", "--config", str(config)]) == 0
    assert not (tmp_path / "inputs/geometry").exists()
    metadata = json.loads((run_dir / "preprocessing/schema.json").read_text(encoding="utf-8"))
    assert metadata["grid_spec"]["domain_kind"] == "all_domain"
    evaluation = json.loads((run_dir / "eval" / "summary.json").read_text())
    assert evaluation["status"] == "succeeded"
    assert evaluation["metric_region"] == "all_domain"
    scaler = json.loads((run_dir / "preprocessing/scalers/by_split/random/y_scalers.json").read_text())["temperature"]
    case_dir = next((run_dir / "inference/single").iterdir())
    with np.load(case_dir / "fields_model.npz") as model, np.load(case_dir / "fields_phys.npz") as physical:
        expected = model["temperature"] * scaler["std"][0] + scaler["mean"][0]
        np.testing.assert_allclose(physical["temperature"], expected, rtol=2e-6)
