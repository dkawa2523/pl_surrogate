from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from tests._config_presets import runtime_table_only


SCRIPT = Path(__file__).resolve().parents[2] / "experiments/foundation/run_frozen_task.py"


@pytest.mark.parametrize("task", [pytest.param("run", marks=pytest.mark.torch_runtime), "fit"])
def test_frozen_public_task_reads_own_csv_paths_targets_and_records_actual_process(tmp_path, monkeypatch, task):
    if task == "run":
        from tests._runtime_requirements import require_torch_runtime
        require_torch_runtime()
    data = tmp_path / "data"
    data.mkdir()
    y, x = np.indices((4, 5), dtype=np.float32)
    for i in range(10):
        np.savez(data / f"f{i}.npz", temperature_kelvin=280 + 4*i + x-y, pressure_pa=10 + .5*i + x*y)
    (data / "index.csv").write_text("case_id,axis,drive,fields_npz\n" + "".join(
        f"c{i},0,{i},f{i}.npz\n" for i in range(10)), encoding="utf-8")
    targets = [{"id": "temperature", "source_key": "temperature_kelvin", "units": "K"},
               {"id": "pressure", "source_key": "pressure_pa", "units": "Pa"}]
    transforms = {row["id"]: {"value_transform": "identity", "scaler": "zscore", "fit_scope": "all",
                              "clip": {"mode": "none"}} for row in targets}
    split = {"seed": 7, "ratios": [.6, .2, .2]}
    model = "global_resmlp" if task == "run" else "global_mlp"
    settings = {"epochs": 2, "lr": .01, "model_cfg": {"width": 4, "blocks": 1} if task == "run" else {"hidden": [4]},
                "selection": {"mode": "best_val_loss"}}
    cfg = {"runtime": runtime_table_only(), "dataset": {"type": "csv_npz", "root": "../data",
                "cond_columns": ["drive"], "targets": targets},
           "preprocessing": {"scalers": {"target_transforms": transforms}},
           "models": {model: settings}, "train": {"loss": {"supervised": {"mask": "none"}}}}
    cfg["preprocessing"]["split"] = split
    if task == "run":
        cfg.update(run_dir="../do_not_write",
                   inference={"single": {"cond": {"drive": 4}}, "qoi": {"enabled": False}, "derived_fields": []})
    else:
        cfg.update(run_dir="../do_not_write", seed=7,
                   eval_protocol={"mode": "single"},
                   eval={"primary_metric": "test_rmse_temperature", "mask_metrics": "none", "save_test_predictions": True},
                   inference={"benchmark_probe": {"enabled": False}},
                   sweep={"params": {"models.global_mlp.lr": [.01, .02]}})
    path = tmp_path / "configs/task.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    original = path.read_bytes()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    monkeypatch.chdir(tmp_path)
    process = subprocess.run([sys.executable, str(SCRIPT), "--task", task, "--config", str(path),
                              "--output-root", str(tmp_path / "record")],
                             capture_output=True, text=True)
    assert process.returncode == 0, process.stdout + process.stderr
    record = json.loads((tmp_path / "record/execution.json").read_text())
    assert record["status"] == "succeeded" and record["cli_exit_code"] == 0
    assert record["cli_argv"][:-2] == task.split("-")
    snapshot, run = tmp_path / "record/execution_source", tmp_path / "record/run"
    assert Path(record["source_import"]).is_relative_to(snapshot / "src")
    effective = yaml.safe_load((snapshot / "config.effective.yaml").read_text())
    assert Path(effective["dataset"]["root"]) == data
    assert effective["dataset"]["targets"] == targets
    assert path.read_bytes() == original and not (tmp_path / "do_not_write").exists()
    if task == "run":
        assert record["runtime_before"]["torch"]["imported"] is False
        assert record["runtime_after"]["torch"]["imported"] is True
        assert record["runtime_after"]["torch"]["threads"] == 1
        assert record["runtime_after"]["torch"]["cuda_available"] is False
        meta = json.loads((run / "checkpoints/meta.json").read_text())
        assert meta["output_keys"] == ["temperature", "pressure"]
        summary = json.loads((run / "inference/cases_summary.json").read_text())["cases"][0]
        assert summary["cond"] == {"drive": 4.0}
        assert summary["metadata"]["targets"] == [{"id": "temperature", "units": "K"}, {"id": "pressure", "units": "Pa"}]
    else:
        locked = json.loads((run / "sweep/locked_best_result.json").read_text())
        assert locked["status"] == "succeeded" and locked["retrained_for_test"] is False
        assert len(list((run / "sweep/trials").glob("trial_*"))) == 2
