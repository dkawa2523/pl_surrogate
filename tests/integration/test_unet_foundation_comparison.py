from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests._config_presets import default_target_transforms_four_field_example, runtime_table_plus_structure

SCRIPT = Path(__file__).resolve().parents[2] / "experiments/foundation/run_unet_foundation_comparison.py"


def _runner(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("fixed_unet_comparison", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_comparison_uses_finite_validation_then_parameter_count_and_candidate_order(monkeypatch):
    runner = _runner(monkeypatch)
    rows = [{"candidate": name, "validation_selection_value": score, "trainable_parameters": parameters,
             "validation_selection_mode": "min", "validation_selection_reliable": True,
             "validation_selection_metric": "selected_epoch_score",
             "validation_selection_objective_version": "case_macro_spatial_rmse_v3"}
            for name, score, parameters in [("A", 0.3, 2), ("B", 0.2, 4), ("C", 0.2, 3)]]
    assert runner.select_winner(rows)["candidate"] == "C"
    rows[1]["trainable_parameters"] = 3
    assert runner.select_winner(rows)["candidate"] == "B"
    rows[0]["validation_selection_value"] = float("nan")
    with pytest.raises(ValueError, match="unavailable or unreliable"):
        runner.select_winner(rows)


def test_conference_plan_retains_fixed_cohort_and_only_changes_declared_architecture(tmp_path, monkeypatch):
    runner = _runner(monkeypatch)
    plan = runner._load_plan(runner.DEFAULT_PLAN)
    request = {"output": str(tmp_path / "run"), "inputs": {
        row["id"]: {"path": str(runner.DEFAULT_PLAN.parent / row["config"]),
                    "original_path": str(runner.DEFAULT_PLAN.parent / row["config"])} for row in plan["candidates"]}}
    configs = runner._resolved_configs(request, plan)
    reference = json.loads((runner.DEFAULT_PLAN.parent / plan["frozen_reference"]).read_text(encoding="utf-8"))
    for row in plan["candidates"]:
        cfg = configs[row["id"]]
        assert cfg["preprocessing"]["split"]["fixed_interp"]["membership"] == reference["membership"]
        assert Path(cfg["dataset"]["root"]).resolve() == runner.ROOT / "data/outputs_merged_td_csv_periodic_ext0520_v2"
        assert cfg["models"][row["model"]]["epochs"] == 220
        assert cfg["models"][row["model"]]["selection"]["group_weights"] == {
            "density": 1, "temperature": 1, "electrostatic": 1}
    reference_csv = (runner.DEFAULT_PLAN.parent / plan["macro_reference"]).resolve()
    expected = {"ne": 4.456418407491732, "ni": 4.2561654361643635,
                "Te": 3.8756579733522134, "phi": 2.4965165224604084}
    gate = runner.regression_gate(expected, reference_csv)
    assert gate["status"] == "passed" and all(gate["passed_by_target"].values())
    for target, limit in expected.items():
        np.testing.assert_allclose(gate["limit_percent"][target], limit, rtol=1e-15)
        failed = runner.regression_gate({**expected, target: limit + 1e-8}, reference_csv)
        assert failed["status"] == "failed" and not failed["passed_by_target"][target]
    for invalid in ({}, {"ni": 1.0}, {**expected, "ni": float("nan")}):
        with pytest.raises(ValueError):
            runner.regression_gate(invalid, reference_csv)


@pytest.mark.torch_runtime
def test_saved_source_cpu_comparison_locks_one_winner_then_reuses_checkpoint_for_test(tmp_path, monkeypatch):
    from tests._runtime_requirements import require_torch_runtime

    require_torch_runtime()
    runner = _runner(monkeypatch)
    common = {
        "seed": 412,
        "runtime": runtime_table_plus_structure(),
        "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "cond_dim": 3, "seed": 9},
        "eval_protocol": {"mode": "single"},
        "preprocessing": {"split": {"seed": 11, "ratios": [0.6, 0.2, 0.2]},
                          "scalers": {"target_transforms": default_target_transforms_four_field_example()},
                          "coord_features": {"enabled": True, "channels_from_profile": "geom_v1_mainline"}},
        "eval": {"mask_metrics": "plasma_only", "save_test_predictions": False},
        "train": {"unet_like": {"batch_size_cases": 2}, "physics": {"enabled": False},
                  "loss": {"protocol": "plasma_surrogate_v3", "group_weighting": {"mode": "uniform_by_group"},
                           "supervised": {"type": "huber", "mask": "plasma_only", "normalization": "sample_mean"}}},
    }
    selected = {"epochs": 2, "lr": 0.001, "target_vars": ["ne", "ni", "Te", "phi"],
                "input_features": {"mode": "geom_feature_pack", "features": ["x", "y", "mask_plasma", "distance_signed", "distance_any"]},
                "selection": {"mode": "best_val_spatial_objective", "eval_every_n_epochs": 1, "warmup_epochs": 0,
                              "weights": {key: 0.25 for key in ("ne", "ni", "Te", "phi")},
                              "group_weights": {key: 1 for key in ("density", "temperature", "electrostatic")},
                              "spatial": {"boundary_weight": 0, "gradient_weight": 0.1}},
                "optimizer": {"type": "adamw", "lr": 0.001, "schedule": "cosine", "warmup_epochs": 0}}
    declarations = []
    for name, model, film in [("A", "unet", None), ("B", "unet_operator_v2", False), ("C", "unet_operator_v2", True)]:
        cfg = copy.deepcopy(common)
        settings = copy.deepcopy(selected)
        settings["model_cfg"] = {"backend": "torch", "conv_cfg": {"base_channels": 2, "depth": 2, "upsample_mode": "resize_conv"}} if film is None else {
            "backend": "torch", "unet_operator_v2_cfg": {"width": 2, "depth": 2, "blocks_per_level": 1,
                                                       "max_width": 4, "final_normalization": "none", "use_film": film}}
        cfg["models"] = {model: settings}
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        declarations.append({"id": name, "model": model, "config": path.name})
    plan_path = tmp_path / "plan.yaml"
    plan_path.write_text(yaml.safe_dump({"kind": "cpu_smoke", "seed": 412, "effective_seed": 413,
        "split": "random", "host_threads": 1, "expected_split_counts": {"train": 6, "val": 2, "test": 2},
        "max_total_epochs": 6, "candidates": declarations}), encoding="utf-8")
    output = tmp_path / "comparison"
    runner.run_comparison(plan_path, output, cpu=True)
    record = json.loads((output / "execution.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed" and record["quality_acceptance"] == "not_applicable_cpu_smoke"
    environment = json.loads((output / "training_process_environment.json").read_text(encoding="utf-8"))
    assert Path(environment["package_file"]).resolve().is_relative_to(output / "execution_source/src")
    assert not environment["cuda_available"]
    results = json.loads((output / "validation_results.json").read_text(encoding="utf-8"))["candidates"]
    lock = json.loads((output / "winner_lock.json").read_text(encoding="utf-8"))
    assert lock["candidate"] == runner.select_winner(results)["candidate"]
    for row in results:
        assert row["test_evaluation"]["status"] == "not_requested"
        assert not (output / "candidates" / row["candidate"] / "eval/test_predictions.npz").exists()
        for name, checksum in row["checkpoint_sha256"].items():
            assert runner.digest(output / row["checkpoint"] / name) == checksum
    acceptance = json.loads((output / "acceptance.json").read_text(encoding="utf-8"))
    assert acceptance["winner"] == lock["candidate"] and acceptance["fallback_candidates_evaluated"] == []
    assert acceptance["retrained_for_test"] is False
    with np.load(output / "winner_test/test_predictions.npz") as saved:
        mask = saved["mask_plasma"] > 0.5
        assert saved["case_ids"].tolist() == lock["split_membership"]["test"]
        for i, target in enumerate(saved["targets"].tolist()):
            relative = [100 * np.linalg.norm((saved[f"pred_{i}"][j, 0] - saved[f"true_{i}"][j, 0]).astype(np.float64)[mask[j]])
                        / np.linalg.norm(saved[f"true_{i}"][j, 0].astype(np.float64)[mask[j]]) for j in range(2)]
            np.testing.assert_allclose(acceptance["gate"]["case_macro_relative_rmse_percent"][target], np.mean(relative), rtol=2e-7)
    original = runner.digest(output / "execution.json")
    with pytest.raises(FileExistsError, match="new or empty"):
        runner.run_comparison(plan_path, output, cpu=True)
    assert runner.digest(output / "execution.json") == original
