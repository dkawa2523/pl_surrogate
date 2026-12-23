from __future__ import annotations

import copy
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml


@pytest.mark.parametrize("name,index_name", [
    ("table", "index_clean_550.csv"), ("sdf", "index_clean_550.csv"),
    ("controls50_table", "index_repeated_anchors_50.csv"), ("controls50_sdf", "index_sdf.csv"),
])
def test_production_recipe_dataset_paths_keep_their_owner_after_relocation(tmp_path, name, index_name):
    """Recipes use dataset-owned refs; moving the request must preserve their meaning."""
    from plasma_surrogate.core.config import read_config, write_config

    root = Path(__file__).resolve().parents[2]
    source = root / "experiments/foundation/icp_production/configs" / f"{name}.yaml"
    cfg = read_config(source)
    dataset = cfg["dataset"]
    assert (Path(dataset["root"]) / dataset["index_csv"]).resolve() == Path(dataset["root"]) / index_name
    assert (Path(dataset["root"]) / dataset["geometry_root"]).resolve() == (
        root / "data/outputs_icp_v43_structure_600_csv_npz_causal_em_pabs_v1/geometry")
    relocated = tmp_path / "elsewhere/request.yaml"
    write_config(relocated, cfg, base_dir=source.parent)
    assert read_config(relocated) == cfg


@pytest.mark.torch_runtime
def test_two_saved_source_lanes_defer_test_and_restore_without_retraining(tmp_path):
    """A small numerical execution checks experiment wiring, not ICP accuracy."""
    from tests._runtime_requirements import require_torch_runtime
    require_torch_runtime()
    from plasma_surrogate.infer import Predictor
    from plasma_surrogate.core.synthetic_data import build_synthetic_dataset

    script = Path(__file__).resolve().parents[2] / "experiments/foundation/run_icp_production.py"
    spec = importlib.util.spec_from_file_location("icp_production_test", script)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    targets = ["ne", "ni", "Te", "phi"]
    # Explicit CSV/NPZ fixture follows the same external-data path as production.
    # Its analytic values establish execution/reuse only, not unknown-geometry accuracy.
    source = tmp_path / "inputs"
    data = build_synthetic_dataset({"n_cases": 10, "height": 8, "width": 8, "cond_dim": 3, "seed": 9}, source)
    records = []
    for case in data.cases:
        path = source / f"{case['case_id']}.npz"
        np.savez(path, **case["y"])
        records.append({"case_id": case["case_id"], "axis": case["axis"], **case["cond"], "fields_npz": path.name})
    with (source / "index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    ids = [case["case_id"] for case in data.cases]
    membership = {"train": ids[:7], "val": ids[7:8], "test": ids[8:]}
    common = {
        "runtime": {"input_mode": "table_only", "structure": {
            "adapter_mode": "none", "provider_mode": "fixed", "feature_profile": "none", "descriptor_profile": "none"}},
        "dataset": {"type": "csv_npz", "root": str(source), "index_csv": "index.csv",
                    "geometry_root": str(data.geometry_root), "cond_columns": data.cond_order,
                    "targets": [{**row, "units": "1"} for row in data.target_metadata]},
        "task_spec": {"grid_spec": {"coord_units": {"x": "1", "y": "1"}}},
        "preprocessing": {"split": {"fixed_interp": {"only": True, "membership": membership}},
                          "scalers": {"fit_split": "interp", "cond": "zscore", "target_transforms": {
            name: {"value_transform": "log10_floor" if name in {"ne", "ni"} else "identity",
                   "floor": 1e-30, "scaler": "zscore", "fit_scope": "plasma_only", "clip": {"mode": "none"}}
            for name in targets}}},
        "train": {"physics": {"enabled": False}, "unet_like": {"batch_size_cases": 2},
                  "loss": {"protocol": "plasma_surrogate_v3", "group_weighting": {"mode": "uniform_by_target"},
                           "supervised": {"type": "huber", "mask": "plasma_only", "normalization": "sample_mean"}}},
    }
    lanes = []
    for name, model in (("table", "deeponet_pod"), ("sdf", "ffno")):
        cfg = copy.deepcopy(common)
        cfg["seed"] = 1237
        settings = {"epochs": 2, "lr": .001, "target_vars": targets,
                    "selection": {"mode": "best_val_spatial_objective", "eval_every_n_epochs": 1,
                                  "warmup_epochs": 0, "weights": {key: .25 for key in targets},
                                  "spatial": {"point_weight": 1., "gradient_weight": .1, "boundary_weight": 0.}},
                    "optimizer": {"type": "adamw", "lr": .001, "schedule": "cosine", "warmup_epochs": 0}}
        if name == "table":
            settings["model_cfg"] = {"backend": "torch", "hidden": [8, 8], "coeff_loss_weight": .02,
                "basis": {"rank": 2, "min_rank": 1, "fit_scope": "train_only"},
                "branch": {"descriptor": {"dim": 0, "condition_dim": 3, "mode": "raw", "normalization": "none"}}}
        else:
            cfg["runtime"]["input_mode"] = "table_plus_structure"
            cfg["runtime"]["structure"]["adapter_mode"] = "grid_pack"
            cfg["preprocessing"]["coord_features"] = {"enabled": True, "channels": ["x", "y"]}
            settings["model_cfg"] = {"backend": "torch", "n_modes": 2, "spectral_cfg": {"width": 8, "n_layers": 1}}
            settings["input_features"] = {"mode": "geom_feature_pack", "features": ["x", "y"]}
        cfg["models"] = {model: settings}
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        lanes.append({"id": name, "model": model, "epochs": 2, "config": path.name})
    plan = tmp_path / "plan.yaml"
    plan.write_text(yaml.safe_dump({"kind": "cpu_smoke", "seed": 1237, "host_threads": 1,
        "split": "interp", "expected_split_counts": {"train": 7, "val": 1, "test": 2},
        "max_total_epochs": 4, "lanes": lanes,
        "cohorts": {cohort: {"table_config": "table.yaml", "sdf_config": "sdf.yaml"}
                    for cohort in ("old75", "geometry10", "mixed30", "controls50")}}), encoding="utf-8")
    output = tmp_path / "campaign"
    driver.run_campaign(plan, output, cpu=True)
    record = json.loads((output / "execution.json").read_text())
    assert record["status"] == "training_complete_tests_deferred"
    for name in ("table", "sdf"):
        run = output / name
        lock = json.loads((run / "checkpoint_lock.json").read_text())
        assert lock["test_evaluation"]["evaluated_case_count"] == 0
        assert lock["test_evaluation"]["status"] == "not_requested"
        assert lock["validation_selection_reliable"]
        assert not (run / "eval/test_predictions.npz").exists()
        env = json.loads((run / "training_environment.json").read_text())
        assert Path(env["package_file"]).is_relative_to(output / "execution_source/src")
        assert not env["cuda_available"]
        eligibility = json.loads((run / "active_transform_eligibility.json").read_text())
        assert all(part["below_floor_count"] == 0 for row in eligibility["targets"].values() for part in row["splits"].values())
        engine = Predictor.load(run, inference={"qoi": {"enabled": False}, "derived_fields": []})
        cond = {key: .5 for key in engine.cond_schema.order}
        result = engine.predict(cond=cond, geom={"geom_id": "default"}, axis={"mode": "steady", "value": 0.}, save_outputs=False)
        assert all(np.isfinite(result.fields_phys[target]).all() for target in targets)
        assert np.min(result.fields_phys["ne"]) > 0
        assert np.min(result.fields_phys["ni"]) > 0
        for filename, checksum in lock["checkpoint_sha256"].items():
            assert driver.digest(run / "checkpoints" / filename) == checksum
    checksum = driver.digest(output / "execution.json")
    with pytest.raises(FileExistsError, match="new or empty"):
        driver.run_campaign(plan, output, cpu=True)
    assert driver.digest(output / "execution.json") == checksum
    before = {name: driver.digest(output / name / "checkpoint_lock.json") for name in ("table", "sdf")}
    subprocess.run([sys.executable, str(script), "--evaluate", str(output), "--cpu", "--no-plots"], check=True)
    assert driver.digest(output / "execution.json") == checksum
    evaluation = output / "evaluation"
    record = json.loads((evaluation / "execution.json").read_text())
    assert record["status"] == "completed_without_application_tolerance"
    for name in ("table", "sdf"):
        assert driver.digest(output / name / "checkpoint_lock.json") == before[name]
        summary = json.loads((evaluation / name / "summary.json").read_text())
        assert summary["retrained"] is False and summary["refitted"] is False
        assert {key: len(value["case_ids"]) for key, value in summary["cohorts"].items()} == {
            "old75": 2, "geometry10": 2, "mixed30": 2, "controls50": 10}
        for cohort, value in summary["cohorts"].items():
            source = json.loads((evaluation / name / cohort / "input_cases.json").read_text())
            assert [case["case_id"] for case in source["cases"]] == value["case_ids"]
            assert all(case["cond"] == data.cases[ids.index(case["case_id"])]["cond"] for case in source["cases"])
            with np.load(evaluation / name / cohort / "coordinates.npz") as geometry, np.load(
                evaluation / name / cohort / "test_predictions.npz"
            ) as pairs:
                np.testing.assert_array_equal(geometry["case_ids"], pairs["case_ids"])
                assert geometry["distance_any"].shape == pairs["mask_plasma"].shape
                details = json.loads((evaluation / name / cohort / "spatial_summary.json").read_text())
                for row in details["case_rows"]:
                    index = value["case_ids"].index(row["case_id"])
                    boundary = (pairs["mask_plasma"][index] > .5) & (abs(geometry["distance_any"][index]) <= 2)
                    assert int(boundary.sum()) == row["boundary_points"]
        env = json.loads((evaluation / name / "environment.json").read_text())
        assert Path(env["package_file"]).is_relative_to(output / "execution_source/src")
        assert Path(env["evaluation_helper"]).is_relative_to(evaluation / "evaluation_source")
        lock = json.loads((output / name / "checkpoint_lock.json").read_text())
        assert all(driver.digest(output / name / "checkpoints" / filename) == value
                   for filename, value in lock["checkpoint_sha256"].items())
