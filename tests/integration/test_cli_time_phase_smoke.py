from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from plasma_surrogate.cli.main import main
from tests._config_presets import default_target_transforms_four_field_example, runtime_table_only


def test_cli_time_phase_pipeline_smoke(tmp_path: Path):
    run_dir = tmp_path / "time_phase_run"
    cfg = {
        "run_dir": str(run_dir),
        "runtime": runtime_table_only(),
        "dataset": {
            "type": "synthetic",
            "n_cases": 12,
            "height": 8,
            "width": 8,
            "cond_dim": 3,
            "seed": 7,
            "axis_mode": "phase_sincos",
        },
        "preprocessing": {
            "split": {"seed": 0, "ratios": [0.7, 0.15, 0.15]},
            "axis_schema": {"mode": "phase_sincos", "harmonics": 1},
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
        },
        "inference": {
            "qoi": {"uniformity": {"target": "ne"}},
            "single": {
                "enabled": True,
                "cond": {"c0": 0.2, "c1": 0.5, "c2": 0.8},
                "axis": {"mode": "phase_sincos", "value": 0.25},
            },
        },
        "models": {"global_mlp": {}},
        "train": {"epochs": 3, "lr": 0.01},
    }
    cfg_path = tmp_path / "time_phase.yaml"
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    assert main(["prepare", "--config", str(cfg_path)]) == 0
    assert main(["fit", "--config", str(cfg_path)]) == 0
    assert main(["predict", "--config", str(cfg_path)]) == 0

    with (run_dir / "preprocessing" / "schema.json").open("r", encoding="utf-8") as f:
        axis_schema = json.load(f)["axis_schema"]
    assert axis_schema["mode"] == "phase_sincos"

    with (run_dir / "preprocessing" / "scalers" / "by_split" / "random" / "cond_scaler.json").open(
        "r", encoding="utf-8"
    ) as f:
        cond_scaler = json.load(f)
    assert len(cond_scaler["mean"]) == 5  # cond(3) + phase sin/cos(2)

    with (run_dir / "preprocessing" / "sampling" / "pairs" / "phase_wrap_pairs.json").open("r", encoding="utf-8") as f:
        wrap_pairs = json.load(f)
    # These synthetic snapshots vary independently and have no trajectory ID.
    assert wrap_pairs["pairs"] == []
    assert wrap_pairs["axis_unit"] == "cycle"

    cfg["inference"]["single"]["axis"] = {
        "mode": "phase_sincos",
        "aggregation": "window_mean",
        "window": [0.0, 0.5],
        "n_points": 3,
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["predict", "--config", str(cfg_path)]) == 0
    infer_dir = run_dir / "inference"
    cases = json.loads((infer_dir / "cases_summary.json").read_text(encoding="utf-8"))["cases"]
    case = cases[0]
    assert case["case_key"]
    assert case["diagnostics"]["coord_grid_source_applied"] == "normalized"
    sample_fields = []
    for key in case["diagnostics"]["axis_sample_keys"]:
        with np.load(infer_dir / "single" / key / "fields_phys.npz") as sample:
            sample_fields.append(sample["ne"])
    assert len(sample_fields) == 3
    with np.load(infer_dir / "single" / case["case_key"] / "fields_phys.npz") as window:
        np.testing.assert_allclose(window["ne"], np.mean(sample_fields, axis=0, dtype=np.float64))
