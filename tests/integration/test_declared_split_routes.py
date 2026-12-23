"""Declared partitions govern fitting, training and retained public results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.cli.main import main
from plasma_surrogate.core.run_bundle import RunBundleLoader
from plasma_surrogate.benchmark.planning import protocol_axes
from plasma_surrogate.features.geometry_feature_store import hash_json
from plasma_surrogate.core.dataset_io import load_dataset
from plasma_surrogate.preprocessing.runner import PreprocessRunner
from tests._config_presets import runtime_table_only


def _crossed_csv(tmp_path: Path) -> dict:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    with (dataset / "index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "axis", "power", "layout_id", "fields_npz"])
        for group in range(3):
            for power in range(3):
                name = f"g{group}_p{power}"
                values = np.arange(20, dtype=np.float32).reshape(4, 5) + 300 + 20 * group + 3 * power
                np.savez(dataset / f"{name}.npz", temperature=values)
                writer.writerow([name, 0, power, f"g{group}", f"{name}.npz"])
    return {
        "runtime": runtime_table_only(),
        "dataset": {"type": "csv_npz", "root": str(dataset), "cond_columns": ["power"],
                    "split_group_column": "layout_id", "base_case_id_column": "layout_id",
                    "targets": [{"id": "temperature", "units": "K"}]},
        "preprocessing": {"coord_features": {"enabled": False}, "scalers": {"target_transforms": {
            "temperature": {"value_transform": "identity", "scaler": "zscore", "fit_scope": "all", "clip": {"mode": "none"}},
        }}},
        "models": {"global_mlp": {"epochs": 1, "model_cfg": {"hidden": [4]}}},
        "train": {"loss": {"supervised": {"mask": "none"}}},
    }


@pytest.mark.parametrize("route", ["standalone", "benchmark"])
def test_public_structure_split_uses_only_declared_partition(tmp_path, route):
    cfg = _crossed_csv(tmp_path)
    split_cfg = {"structure_holdout": {"group_key": "split_group", "required": True}}
    run = tmp_path / "run"
    cfg["run_dir"] = str(run)
    cfg["preprocessing"]["split"] = split_cfg
    if route == "standalone":
        cfg["preprocessing"]["scalers"]["fit_split"] = "structure_holdout"
    else:
        cfg["eval_protocol"] = {"mode": "primary_axis", "primary_split": "structure_holdout"}
        cfg["eval"] = {"save_test_predictions": True}
    request = tmp_path / "request.yaml"
    request.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["fit", "--config", str(request)]) == 0
    bundle = RunBundleLoader.load(run, load_model=False)
    assert bundle.schemas["preprocess_report"]["protocol_scaler_fit_splits"] == ["structure_holdout"]
    split = bundle.split("structure_holdout")
    assert {p.name for p in (run / "preprocessing/split").glob("split_*_v1.json")} == {
        "split_structure_holdout_v1.json", "split_structure_holdout_meta_v1.json",
    }
    assert {p.name for p in (run / "preprocessing/scalers/by_split").iterdir()} == {"structure_holdout"}
    fit = json.loads((run / "preprocessing/scalers/by_split/structure_holdout/cond_scaler.json").read_text())
    assert fit["fit_train_case_count"] == len(split["train"])
    assert fit["fit_train_case_ids_hash"] == hash_json({"case_ids": sorted(split["train"])})
    raw = []
    for case_id in split["train"]:
        with np.load(tmp_path / "dataset" / f"{case_id}.npz") as values:
            raw.append(values["temperature"])
    scaler = bundle.transforms["structure_holdout"]["y_scalers"]["temperature"]
    assert np.isclose(np.asarray(scaler["mean"]).item(), np.mean(raw))
    model_root = run if route == "standalone" else run / "models/global_mlp/eval_protocol/structure_holdout"
    meta = json.loads((model_root / "checkpoints/meta.json").read_text())
    assert meta["scaler_fit_split"] == "structure_holdout"
    with np.load(model_root / "eval/test_predictions.npz") as pairs:
        assert pairs["case_ids"].tolist() == split["test"]


@pytest.mark.parametrize("mode,primary,expected", [
    ("single", "interp", ("random",)),
    ("primary_axis", "interp", ("interp",)),
    ("primary_axis", "extrap", ("extrap",)),
    ("primary_axis", "structure_holdout", ("structure_holdout",)),
    ("dual_axis", "extrap", ("interp", "extrap")),
])
def test_benchmark_split_selection_matches_declared_protocol(mode, primary, expected):
    assert protocol_axes({"eval_protocol": {"mode": mode, "primary_split": primary}}).split_names == expected


def test_benchmark_rejects_fit_split_outside_selected_protocol(tmp_path):
    cfg = _crossed_csv(tmp_path)
    cfg.update({"run_dir": str(tmp_path / "run"),
                "eval_protocol": {"mode": "primary_axis", "primary_split": "structure_holdout"}})
    cfg["preprocessing"]["scalers"]["fit_split"] = "random"
    path = tmp_path / "request.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=r"preprocessing.scalers.fit_split"):
        main(["fit", "--config", str(path)])


def test_direct_preprocess_runner_defaults_to_declared_fit_split(tmp_path):
    cfg = _crossed_csv(tmp_path)
    pre_cfg = cfg["preprocessing"]
    pre_cfg["split"] = {"structure_holdout": {"group_key": "split_group", "required": True}}
    pre_cfg["scalers"]["fit_split"] = "structure_holdout"
    dataset = load_dataset(cfg, tmp_path / "run")
    out = tmp_path / "preprocessing"
    result = PreprocessRunner(pre_cfg, out, runtime_cfg=cfg["runtime"]).run(
        cases=dataset.cases, geometry_root=dataset.geometry_root, target_metadata=dataset.target_metadata,
    )
    report = json.loads((out / "validation/report.json").read_text())
    assert report["protocol_scaler_fit_splits"] == ["structure_holdout"]
    assert sorted(map(len, result.split.values())) == [3, 3, 3]
    assert not (out / "split/split_random_v1.json").exists()
    train_values = []
    for case_id in result.split["train"]:
        with np.load(tmp_path / "dataset" / f"{case_id}.npz") as values:
            train_values.append(values["temperature"])
    scaler = json.loads((out / "scalers/by_split/structure_holdout/y_scalers.json").read_text())
    assert np.isclose(np.asarray(scaler["temperature"]["mean"]).item(), np.mean(train_values))
