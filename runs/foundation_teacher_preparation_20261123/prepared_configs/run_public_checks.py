"""Record actual preprocessing and two small public training/reuse checks."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

from plasma_surrogate.core.run_bundle import RunBundleLoader
from plasma_surrogate.features.geometry_feature_store import hash_json

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "runs/foundation_teacher_preparation_20261123"
CONFIGS = BASE / "prepared_configs"
RUNS = BASE / "prepared_runs"
LOGS = CONFIGS / "logs"
STATUS = CONFIGS / "public_check_status.json"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_full_preprocess():
    path = CONFIGS / "preprocess_table_clean550.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = Path(cfg["run_dir"])
    bundle = RunBundleLoader.load(root, load_model=False)
    membership = load_json(cfg["preprocessing"]["split"]["fixed_interp"]["path"])
    assert bundle.split("interp") == membership
    bundle.verify_scaler_training_cases("interp", membership["train"])
    assert {key: len(value) for key, value in membership.items()} == {"train": 400, "val": 75, "test": 75}
    assert bundle.schemas["output_layout"]["vars"] == ["ne", "ni", "Te", "phi"]
    assert bundle.cond_schema_obj().order == cfg["dataset"]["cond_columns"]
    assert len(bundle.cond_schema_obj().order) == 32
    assert bundle.task_spec.grid_spec.coord_source == "rz_linear"
    assert bundle.task_spec.grid_spec.coord_units == {"r": "cm", "z": "cm"}
    assert bundle.task_spec.units == {"ne": "m^-3", "ni": "m^-3", "Te": "eV", "phi": "V"}
    assert not (root / "checkpoints").exists()
    source = rows(cfg["dataset"]["index_csv"])
    train_set = set(membership["train"])
    selected = [row for row in source if row["case_id"] in train_set]
    # CondSchema encodes physical CSV values into float32 before fitting; use
    # that declared model representation, then accumulate independently in f64.
    cond = np.asarray([[float(row[key]) for key in cfg["dataset"]["cond_columns"]] for row in selected], dtype=np.float32).astype(float)
    scaler_path = root / "preprocessing/scalers/by_split/interp"
    cond_scaler = load_json(scaler_path / "cond_scaler.json")
    np.testing.assert_allclose(cond_scaler["mean"], cond.mean(axis=0), rtol=1e-12, atol=1e-12)
    y_scalers = load_json(scaler_path / "y_scalers.json")
    mask = np.load(Path(cfg["dataset"]["geometry_root"]) / "mask_plasma.npy") > .5
    total, squares, count = 0., 0., 0
    for row in selected:
        with np.load(row["fields_npz"], allow_pickle=False) as pack:
            values = pack["phi"][mask].astype(float)
        total += float(values.sum())
        squares += float(np.sum(values * values))
        count += len(values)
    mean = total / count
    std = np.sqrt(squares / count - mean * mean)
    np.testing.assert_allclose(y_scalers["phi"]["mean"], [mean], rtol=1e-12)
    np.testing.assert_allclose(y_scalers["phi"]["std"], [std], rtol=1e-12)
    return {"status": "passed", "n_cases": 550, "split_sizes": {k: len(v) for k, v in membership.items()},
            "cond_order": bundle.cond_schema_obj().order, "target_order": bundle.schemas["output_layout"]["vars"],
            "grid_units": bundle.task_spec.grid_spec.coord_units, "target_units": bundle.task_spec.units,
            "scaler_train_case_ids_hash": cond_scaler["fit_train_case_ids_hash"],
            "independent_train_condition_mean_match": True,
            "independent_phi_train_active_mean": mean, "independent_phi_train_active_std": std,
            "training_performed": False}


def run_cli(step, command, config, state):
    log_path = LOGS / f"{step}.txt"
    argv = [sys.executable, "-m", "plasma_surrogate", command, "--config", str(config)]
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(argv, cwd=BASE, env=os.environ.copy(), stdout=stream, stderr=subprocess.STDOUT)
        state["active"] = {"step": step, "pid": process.pid, "argv": argv, "log": str(log_path)}
        save_json(STATUS, state)
        print(f"running {step} pid={process.pid}", flush=True)
        code = process.wait()
    result = {"step": step, "argv": argv, "exit_code": code, "elapsed_seconds": time.monotonic() - start,
              "log": str(log_path)}
    state["steps"].append(result)
    state.pop("active", None)
    save_json(STATUS, state)
    if code:
        raise RuntimeError(f"Public CLI failed: {step}; see {log_path}")


def verify_smoke(label):
    cfg = yaml.safe_load((CONFIGS / f"smoke_{label}_12.yaml").read_text(encoding="utf-8"))
    root = Path(cfg["run_dir"])
    bundle = RunBundleLoader.load(root, load_model=False)
    membership = load_json(cfg["preprocessing"]["split"]["fixed_interp"]["path"])
    assert bundle.split("interp") == membership
    bundle.verify_scaler_training_cases("interp", membership["train"])
    source = {row["case_id"]: row for row in rows(cfg["dataset"]["index_csv"])}
    evaluation = load_json(root / "eval/summary.json")
    assert evaluation["status"] == "succeeded" and evaluation["metric_region"] == "plasma_only"
    meta = load_json(root / "checkpoints/meta.json")
    assert meta["effective_seed"] == 411
    assert meta["output_keys"] == ["ne", "ni", "Te", "phi"]
    if label == "union_sdf_cm":
        feature_meta = bundle.schemas["case_structure_feature_pack_meta"]
        assert feature_meta["case_input_fields"] == {"union_sdf": "cm"}
        assert meta["resolved_train_config"]["input_features"]["features"] == ["x", "y", "union_sdf"]
    mask = np.load(Path(cfg["dataset"]["geometry_root"]) / "mask_plasma.npy") > .5
    independent = {}
    predicted = {}
    with np.load(root / "eval/test_predictions.npz", allow_pickle=False) as archive:
        assert archive["case_ids"].tolist() == membership["test"]
        assert archive["targets"].tolist() == ["ne", "ni", "Te", "phi"]
        for i, target in enumerate(archive["targets"].tolist()):
            predicted[target] = archive[f"pred_{i}"].copy()
            for j, case_id in enumerate(membership["test"]):
                with np.load(source[case_id]["fields_npz"], allow_pickle=False) as raw:
                    np.testing.assert_array_equal(archive[f"true_{i}"][j, 0], raw[target])
            error = (archive[f"pred_{i}"][:, 0].astype(float) - archive[f"true_{i}"][:, 0])[:, mask]
            value = float(np.sqrt(np.mean(error * error)))
            np.testing.assert_allclose(evaluation["rmse_plasma"][target], value, rtol=1e-12)
            independent[target] = value
    cases = load_json(root / "inference/cases_summary.json")["cases"]
    assert [row["case_id"] for row in cases] == membership["test"]
    maximum_relative = 0.
    for j, row in enumerate(cases):
        with np.load(root / "inference" / row["artifacts"]["fields_phys"], allow_pickle=False) as pack:
            for target, expected in predicted.items():
                a, b = pack[target].astype(float), expected[j].astype(float)
                relative = float(np.linalg.norm(a - b) / np.linalg.norm(b))
                assert relative < 1e-5
                maximum_relative = max(maximum_relative, relative)
    return {"status": "passed", "model": cfg["model"]["name"], "epochs": 2,
            "split_sizes": {key: len(value) for key, value in membership.items()},
            "target_order": meta["output_keys"], "condition_order": bundle.cond_schema_obj().order,
            "case_input_fields": {"union_sdf": "cm"} if label == "union_sdf_cm" else {},
            "original_physical_truth_preserved": True, "independent_plasma_rmse": independent,
            "inference_vs_saved_test_max_relative_l2": maximum_relative,
            "performance_acceptance": False}


def main():
    state = {"status": "running", "steps": [], "environment": {key: os.environ.get(key) for key in
             ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    save_json(STATUS, state)
    try:
        state["full_preprocess_verification"] = verify_full_preprocess()
        save_json(STATUS, state)
        for label in ("table", "union_sdf_cm"):
            config = CONFIGS / f"smoke_{label}_12.yaml"
            run_cli(f"train_{label}_12", "train", config, state)
            checkpoint = RUNS / f"smoke_{label}_12/checkpoints"
            before = {p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}
            run_cli(f"infer_{label}_12", "infer", config, state)
            run_cli(f"evaluate_{label}_12", "evaluate", config, state)
            assert before == {p.name: sha(p) for p in checkpoint.iterdir() if p.is_file()}
            state[f"smoke_{label}_verification"] = verify_smoke(label)
            save_json(STATUS, state)
        state["status"] = "passed"
    except Exception as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        save_json(STATUS, state)
    print(json.dumps({"status": state["status"], "record": str(STATUS)}), flush=True)


if __name__ == "__main__":
    main()
