"""Train the declared ICP input lanes, deferring every test until checkpoint lock.

This is a finite experiment recipe, not an alternative training/evaluation API.
Numerical work uses the same preprocessing and train_split as the public CLI.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

_spec = importlib.util.spec_from_file_location(
    "_icp_snapshot_helpers", Path(__file__).with_name("run_conference_reproduction.py")
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / "experiments/foundation/icp_production/plan.yaml"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _verify(request: dict) -> None:
    snapshot = Path(request["snapshot"])
    actual = {p.relative_to(snapshot / "src/plasma_surrogate").as_posix(): digest(p)
              for p in (snapshot / "src/plasma_surrogate").rglob("*.py")}
    if actual != request["source_sha256"]:
        raise RuntimeError("Frozen numerical source changed")
    for item in request["captured_files"].values():
        if digest(Path(item["path"])) != item["sha256"]:
            raise RuntimeError(f"Frozen experiment input changed: {item['path']}")


def run_campaign(plan_path: Path, output: Path, *, cpu: bool = False) -> None:
    """Capture one source body, then execute each lane in an isolated process."""
    plan_path, output = plan_path.resolve(), output.resolve()
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    if plan["kind"] not in {"icp_production", "cpu_smoke"}:
        raise ValueError("plan.kind must be icp_production or cpu_smoke")
    if plan["kind"] == "cpu_smoke" and not cpu:
        raise ValueError("cpu_smoke requires --cpu")
    lanes = plan["lanes"]
    if not lanes or len({row["id"] for row in lanes}) != len(lanes):
        raise ValueError("Plan lanes must have distinct ids")
    _helpers.require_fresh_outputs({}, output_root=output)
    paths = {row["id"]: (plan_path.parent / row["config"]).resolve() for row in lanes}
    paths["plan"] = plan_path
    if sum(int(row["epochs"]) for row in lanes) > int(plan["max_total_epochs"]):
        raise ValueError("Declared lanes exceed the finite epoch budget")
    for cohort, inputs_cfg in plan.get("cohorts", {}).items():
        for name, relative in inputs_cfg.items():
            paths[f"{cohort}_{name}"] = (plan_path.parent / relative).resolve()
    sources, inputs = _helpers.capture_campaign(paths, source_dir=ROOT / "src/plasma_surrogate")
    snapshot = _helpers.write_snapshot(output, sources, inputs["plan"])
    captured = {}
    for name, payload in inputs.items():
        dest = snapshot / f"{name}.original.yaml"
        dest.write_bytes(payload)
        captured[name] = {"path": str(dest), "original_path": str(paths[name]), "sha256": digest(dest)}
    for name in ("run_icp_production.py", "run_conference_reproduction.py", "spatial_evaluation.py"):
        original = Path(__file__).with_name(name)
        payload = original.read_bytes()
        dest = snapshot / name
        dest.write_bytes(payload)
        if original.read_bytes() != payload:
            raise RuntimeError(f"Experiment driver changed during capture: {name}")
        captured[name] = {"path": str(dest), "original_path": str(original), "sha256": digest(dest)}
    request = {"output": str(output), "snapshot": str(snapshot), "cpu": cpu,
               "captured_files": captured,
               "source_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}}
    request_path = snapshot / "execution_request.json"
    _write(request_path, request)
    env = _helpers.snapshot_environment(snapshot)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    record = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "request": str(request_path), "lanes": []}
    _write(output / "execution.json", record)
    started = time.monotonic()
    try:
        for lane in lanes:
            _verify(request)
            command = [sys.executable, str(snapshot / "run_icp_production.py"),
                       "--execute", str(request_path), "--lane", lane["id"]]
            print(f"Starting {lane['id']} ({lane['model']}), test deferred", flush=True)
            with (output / f"{lane['id']}.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT)
            record["lanes"].append({"id": lane["id"], "command": command, "exit_code": result.returncode})
            _write(output / "execution.json", record)
            result.check_returncode()
            _verify(request)
        record["status"] = "training_complete_tests_deferred"
    except Exception as error:
        record.update(status="failed", error=repr(error))
        raise
    finally:
        record.update(completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        _write(output / "execution.json", record)


def execute_lane(request: dict, lane_id: str) -> None:
    import importlib.metadata
    import platform

    import plasma_surrogate
    import numpy as np
    import torch

    from plasma_surrogate.benchmark.tuning_selection import require_validation_objective, validation_selection_from_history
    from plasma_surrogate.core.artifact_store import ArtifactStore
    from plasma_surrogate.core.config import resolve_config_paths
    from plasma_surrogate.pipeline.runtime_context import prepare_data, read_data
    from plasma_surrogate.train.execution import train_split

    snapshot, output = Path(request["snapshot"]), Path(request["output"])
    if not Path(plasma_surrogate.__file__).resolve().is_relative_to(snapshot / "src"):
        raise RuntimeError("Package import escaped the captured source")
    _verify(request)
    files = request["captured_files"]
    plan = yaml.safe_load(Path(files["plan"]["path"]).read_text(encoding="utf-8"))
    lane = next(row for row in plan["lanes"] if row["id"] == lane_id)
    source = files[lane_id]
    cfg = resolve_config_paths(yaml.safe_load(Path(source["path"]).read_text(encoding="utf-8")),
                               Path(source["original_path"]).parent)
    lane_root = output / lane_id
    cfg["run_dir"] = str(lane_root)
    model = cfg["models"][lane["model"]].get("kind", lane["model"])
    if model != lane["model"]:
        raise ValueError("Plan model and recipe model disagree")
    if int(cfg["models"][lane["model"]]["epochs"]) != int(lane["epochs"]):
        raise ValueError("Plan epoch budget and recipe disagree")
    if int(cfg["seed"]) != int(plan["seed"]):
        raise ValueError("Plan and actual initialization seed disagree")
    lane_root.mkdir(parents=True)
    config_path = lane_root / "config.request.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    torch.set_num_threads(int(plan.get("host_threads", 4)))
    _write(lane_root / "training_environment.json", {
        "scope": "observed in the actual preprocessing/training process",
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "package_file": plasma_surrogate.__file__, "torch": torch.__version__,
        "numpy": importlib.metadata.version("numpy"), "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(), "host_threads": torch.get_num_threads(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "devices": [{"name": torch.cuda.get_device_name(i),
                     "total_memory": torch.cuda.get_device_properties(i).total_memory}
                    for i in range(torch.cuda.device_count())],
    })
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    ctx = read_data(cfg)
    prepare_data(ctx)
    membership = ctx.bundle.split(plan["split"])
    actual_counts = {key: len(membership[key]) for key in ("train", "val", "test")}
    if actual_counts != plan["expected_split_counts"]:
        raise ValueError(f"Actual split differs from declared experiment: {actual_counts}")
    _write(lane_root / "split_membership.json", membership)
    geometry = ctx.geom_provider.get()
    # This recipe promises that the floor only defines inactive zero fill.
    # Measure that promise on train/validation, without inspecting test fields.
    indexed = {case["case_id"]: case for case in ctx.dataset.cases}
    transforms = cfg["preprocessing"]["scalers"]["target_transforms"]
    eligibility = {}
    mask = np.asarray(geometry.mask_plasma) > 0.5
    for target, spec in transforms.items():
        if spec["value_transform"] != "log10_floor":
            continue
        by_split = {}
        for part in ("train", "val"):
            below = 0
            minimum = float("inf")
            for case_id in membership[part]:
                values = np.asarray(indexed[case_id]["y"][target]).reshape(ctx.dataset.shape)[mask]
                if not np.all(np.isfinite(values)):
                    raise ValueError(f"Nonfinite active {target} teacher in {case_id}")
                minimum = min(minimum, float(np.min(values)))
                below += int(np.sum(values < float(spec["floor"])))
            by_split[part] = {"cases": len(membership[part]), "minimum": minimum, "below_floor_count": below}
            if below:
                raise ValueError(f"This recipe would replace {below} active {target} values in {part}")
        eligibility[target] = {"floor": float(spec["floor"]), "splits": by_split}
    _write(lane_root / "active_transform_eligibility.json", {
        "scope": "Declared fixed plasma domain; train and validation only; no test lookup",
        "targets": eligibility,
    })
    print(f"Preprocessed {actual_counts}; training {lane['model']} for at most {lane['epochs']} epochs", flush=True)
    dispatch = train_split(bundle=ctx.bundle, dataset=ctx.dataset, run_cfg=cfg,
        model_name=model, model_dir=lane_root, split_name=plan["split"],
        geom_ctx=geometry,
        seed=int(cfg["seed"]), metric_region="plasma_only",
        retain_test_predictions=False, evaluate_test=False, config_base_dir=config_path.parent)
    if dispatch.pred_eval or dispatch.true_eval or dispatch.metrics or dispatch.held_out_path is not None:
        raise RuntimeError("Training evaluated the reserved test cases")
    selected = validation_selection_from_history(dispatch.history)
    require_validation_objective(selected)
    ArtifactStore(lane_root).save_json("history.json", {"rows": dispatch.history})
    checkpoint = lane_root / "checkpoints"
    lock = {"lane": lane_id, "model": lane["model"], "locked_utc": datetime.now(timezone.utc).isoformat(),
            **selected, "checkpoint_dir": "checkpoints",
            "checkpoint_sha256": {p.name: digest(p) for p in checkpoint.iterdir() if p.is_file()},
            "config_sha256": digest(config_path), "source_sha256": request["source_sha256"],
            "effective_seed": dispatch.checkpoint_meta["effective_seed"],
            "training_run_id": dispatch.checkpoint_meta["training_run_id"],
            "test_evaluation": dispatch.checkpoint_meta["test_evaluation"],
            "split_membership": membership, "elapsed_seconds": time.monotonic() - started,
            "trainable_parameters": sum(p.numel() for p in dispatch.model.net.parameters() if p.requires_grad),
            "parameter_device": str(next(dispatch.model.net.parameters()).device),
            "torch_execution_after_training": {
                "host_threads": torch.get_num_threads(),
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
                "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                "cuda_max_memory_allocated": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
                "cuda_max_memory_reserved": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else None,
            },
            "quality_acceptance": "not_yet_evaluated; production experiment does not define an application-specific tolerance"}
    _write(lane_root / "checkpoint_lock.json", lock)
    _verify(request)
    print(f"Locked {lane_id} epoch {selected['validation_selected_epoch']}, tests not requested", flush=True)


def _verify_evaluation(request: dict) -> dict:
    training_path = Path(request["training_request"])
    if digest(training_path) != request["training_request_sha256"]:
        raise RuntimeError("Training execution request changed during evaluation")
    training = json.loads(training_path.read_text(encoding="utf-8"))
    _verify(training)
    for path, checksum in request["evaluation_source_sha256"].items():
        if digest(Path(path)) != checksum:
            raise RuntimeError("Saved evaluation source changed")
    for lane, checksum in request["checkpoint_lock_sha256"].items():
        root = Path(training["output"]) / lane
        if digest(root / "checkpoint_lock.json") != checksum:
            raise RuntimeError(f"Checkpoint lock changed: {lane}")
        lock = json.loads((root / "checkpoint_lock.json").read_text(encoding="utf-8"))
        checkpoint = root / lock["checkpoint_dir"]
        actual = {p.name: digest(p) for p in checkpoint.iterdir() if p.is_file()}
        if actual != lock["checkpoint_sha256"]:
            raise RuntimeError(f"Locked checkpoint changed: {lane}")
    return training


def evaluate_campaign(campaign: Path, *, lanes: list[str] | None = None,
                      output: Path | None = None, cpu: bool = False, make_plots: bool = True) -> None:
    """Run a saved evaluation body against the training snapshot and locked models."""
    campaign = campaign.resolve()
    execution = json.loads((campaign / "execution.json").read_text(encoding="utf-8"))
    if execution["status"] != "training_complete_tests_deferred":
        raise ValueError("Evaluation requires a completed, locked training campaign")
    training_path = campaign / "execution_source/execution_request.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    _verify(training)
    plan = yaml.safe_load(Path(training["captured_files"]["plan"]["path"]).read_text(encoding="utf-8"))
    available = [row["id"] for row in plan["lanes"]]
    lanes = available if lanes is None else lanes
    if not lanes or len(set(lanes)) != len(lanes) or set(lanes) - set(available):
        raise ValueError(f"Choose distinct trained lanes from {available}")
    if set(plan.get("cohorts", {})) != {"old75", "geometry10", "mixed30", "controls50"}:
        raise ValueError("The evaluation plan must declare old75, geometry10, mixed30 and controls50 separately")
    output = (output or campaign / "evaluation").resolve()
    _helpers.require_fresh_outputs({}, output_root=output)
    snapshot = output / "evaluation_source"
    snapshot.mkdir(parents=True)
    source_hashes = {}
    for name in ("run_icp_production.py", "run_conference_reproduction.py", "spatial_evaluation.py"):
        original = Path(__file__).with_name(name)
        payload = original.read_bytes()
        saved = snapshot / name
        saved.write_bytes(payload)
        if original.read_bytes() != payload:
            raise RuntimeError(f"Evaluation source changed during capture: {name}")
        source_hashes[str(saved)] = digest(saved)
    request = {"training_request": str(training_path), "training_request_sha256": digest(training_path),
               "output": str(output), "lanes": lanes, "cpu": cpu, "make_plots": make_plots,
               "evaluation_source_sha256": source_hashes,
               "checkpoint_lock_sha256": {lane: digest(campaign / lane / "checkpoint_lock.json") for lane in lanes}}
    request_path = snapshot / "execution_request.json"
    _write(request_path, request)
    _verify_evaluation(request)
    env = _helpers.snapshot_environment(Path(training["snapshot"]))
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    record = {"status": "running", "request": str(request_path),
              "started_utc": datetime.now(timezone.utc).isoformat(), "lanes": [],
              "scope": "saved-checkpoint external evaluation; no fitting, learning or application-specific tolerance"}
    _write(output / "execution.json", record)
    try:
        for lane in lanes:
            command = [sys.executable, str(snapshot / "run_icp_production.py"),
                       "--execute-evaluation", str(request_path), "--lane", lane]
            with (output / f"{lane}.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT)
            record["lanes"].append({"id": lane, "command": command, "exit_code": result.returncode})
            result.check_returncode()
            _verify_evaluation(request)
        record["status"] = "completed_without_application_tolerance"
    except Exception as error:
        record.update(status="failed", error=repr(error))
        raise
    finally:
        record["completed_utc"] = datetime.now(timezone.utc).isoformat()
        _write(output / "execution.json", record)


def execute_evaluation(request: dict, lane_id: str) -> None:
    import gc
    import plasma_surrogate
    import torch
    from plasma_surrogate.core.config import resolve_config_paths
    from plasma_surrogate.core.dataset_io import load_dataset
    from plasma_surrogate.core.run_bundle import RunBundleLoader
    from plasma_surrogate.data.geometry_provider import build_geometry_provider
    from spatial_evaluation import evaluate_cases

    training = _verify_evaluation(request)
    if not Path(plasma_surrogate.__file__).resolve().is_relative_to(Path(training["snapshot"]) / "src"):
        raise RuntimeError("Evaluation package import escaped the training source snapshot")
    plan = yaml.safe_load(Path(training["captured_files"]["plan"]["path"]).read_text(encoding="utf-8"))
    torch.set_num_threads(int(plan.get("host_threads", 4)))
    root, output = Path(training["output"]) / lane_id, Path(request["output"]) / lane_id
    output.mkdir(parents=True)
    lock = json.loads((root / "checkpoint_lock.json").read_text(encoding="utf-8"))
    bundle = RunBundleLoader.load(root, load_model=False, load_case_features=False)
    _write(output / "environment.json", {"package_file": plasma_surrogate.__file__,
        "evaluation_helper": str(Path(__file__).with_name("spatial_evaluation.py")),
        "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available()})
    summaries = {}
    for cohort in ("old75", "geometry10", "mixed30", "controls50"):
        item = training["captured_files"][f"{cohort}_{lane_id}_config"]
        cfg = resolve_config_paths(yaml.safe_load(Path(item["path"]).read_text(encoding="utf-8")),
                                   Path(item["original_path"]).parent)
        if cfg["dataset"].get("type") != "csv_npz":
            raise ValueError("ICP cohort evaluation requires explicit CSV/NPZ inputs")
        index_path = Path(cfg["dataset"]["root"]) / cfg["dataset"].get("index_csv", "index.csv")
        index_bytes = index_path.read_bytes()
        membership_path = cfg.get("preprocessing", {}).get("split", {}).get("fixed_interp", {}).get("path")
        membership_hash = digest(Path(membership_path)) if membership_path else None
        dataset = load_dataset(cfg, output / "input_read", materialize=False)
        if list(dataset.cond_order) != list(bundle.cond_schema_obj().order):
            raise ValueError(f"{cohort}: condition order differs from the saved model")
        targets = list(bundle.schemas["output_layout"]["vars"])
        metadata = {row["id"]: row for row in dataset.target_metadata}
        if set(metadata) != set(targets) or any(metadata[key].get("units", "") != bundle.task_spec.units[key] for key in targets):
            raise ValueError(f"{cohort}: target variables/units differ from the saved model")
        grid = bundle.task_spec.grid_spec
        declared_units = cfg.get("task_spec", {}).get("grid_spec", {}).get("coord_units")
        if declared_units and declared_units != grid.coord_units:
            raise ValueError(f"{cohort}: declared coordinate units differ from the saved grid")
        declared_source = cfg.get("preprocessing", {}).get("coord_grid_source")
        if declared_source and declared_source != grid.coord_source:
            raise ValueError(f"{cohort}: declared coordinate source differs from the saved grid")
        declared_inputs = cfg.get("preprocessing", {}).get("coord_features", {}).get("case_input_fields")
        expected_inputs = bundle.cfg.get("preprocessing", {}).get("coord_features", {}).get("case_input_fields")
        if declared_inputs and declared_inputs != expected_inputs:
            raise ValueError(f"{cohort}: declared case-input units differ from the fitted representation")
        geometry = build_geometry_provider(dataset.geometry_root, provider_mode="fixed",
            coord_grid_source=grid.coord_source, grid_shape=dataset.shape).get()
        bundle.task_spec.verify_base_geometry(geometry, operation="external ICP evaluation")
        indexed = {case["case_id"]: case for case in dataset.cases}
        if cohort == "controls50":
            ids = list(indexed)
        elif cohort == "old75":
            ids = list(lock["split_membership"]["test"])
        else:
            fixed = cfg["preprocessing"]["split"]["fixed_interp"]
            membership = fixed.get("membership")
            if membership is None:
                membership = json.loads(Path(fixed["path"]).read_text(encoding="utf-8"))
            ids = list(membership["test"])
        if not ids or len(set(ids)) != len(ids) or set(ids) - set(indexed):
            raise ValueError(f"{cohort}: explicit evaluation membership is missing or duplicated")
        cases = [indexed[case_id] for case_id in ids]
        print(f"Evaluating {lane_id}/{cohort}: {len(cases)} explicit cases; checkpoint fixed", flush=True)
        result = evaluate_cases(root, lock["checkpoint_dir"], cases, output / cohort,
            axis_mode=bundle.axis_schema_obj().mode,
            positive_targets=tuple(bundle.schemas["target_role_schema"]["positive_targets"]),
            target_weights=plan.get("target_weights"), make_plots=request["make_plots"])
        if index_path.read_bytes() != index_bytes or (
            membership_path and digest(Path(membership_path)) != membership_hash
        ):
            raise RuntimeError(f"{cohort}: input index or membership changed during evaluation")
        (output / cohort / "input_index.csv").write_bytes(index_bytes)
        _write(output / cohort / "input_cases.json", {
            "original_config": item["original_path"], "captured_config": item["path"],
            "index_path": str(index_path), "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "membership_path": membership_path, "membership_sha256": membership_hash,
            "cases": [{key: value for key, value in case.items() if key != "y"} for case in cases],
        })
        summaries[cohort] = {key: value for key, value in result.items() if key not in {"case_rows", "case_scores"}}
        summaries[cohort]["input_cases"] = str(output / cohort / "input_cases.json")
        _verify_evaluation(request)
        del cases, indexed, dataset, result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _write(output / "summary.json", {"status": "completed_without_application_tolerance",
        "cohorts": summaries, "retrained": False, "refitted": False,
        "interpretation": "Four separate conditions, not a pooled score or an application-specific accuracy acceptance"})
    _verify_evaluation(request)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, help="Training plan; default experiments/foundation/icp_production/plan.yaml")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--evaluate", type=Path, help="Evaluate four captured cohorts using existing locked checkpoints")
    parser.add_argument("--evaluation-output", type=Path, help="New evaluation destination; default <campaign>/evaluation")
    parser.add_argument("--no-plots", action="store_true", help="Save metrics/arrays without the representative spatial figures")
    parser.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--execute-evaluation", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--lane", help="Select one trained lane for evaluation; default all lanes in that campaign")
    args = parser.parse_args()
    if args.evaluate and (args.output_root is not None or args.plan is not None):
        parser.error("--evaluate uses the captured training plan; choose its output with --evaluation-output")
    if not (args.evaluate or args.execute_evaluation or args.execute) and (
        args.lane or args.evaluation_output is not None or args.no_plots
    ):
        parser.error("--lane, --evaluation-output and --no-plots are evaluation options; use --evaluate")
    if args.execute_evaluation:
        execute_evaluation(json.loads(args.execute_evaluation.read_text(encoding="utf-8")), args.lane)
    elif args.evaluate:
        evaluate_campaign(args.evaluate, lanes=[args.lane] if args.lane else None,
            output=args.evaluation_output, cpu=args.cpu, make_plots=not args.no_plots)
    elif args.execute:
        execute_lane(json.loads(args.execute.read_text(encoding="utf-8")), args.lane)
    else:
        if args.output_root is None:
            parser.error("--output-root must name a new or empty directory")
        run_campaign(args.plan or DEFAULT_PLAN, args.output_root, cpu=args.cpu)


if __name__ == "__main__":
    main()
