"""Run the three fixed UNet candidates; lock validation winner before test inference."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

_helper_spec = importlib.util.spec_from_file_location(
    "_unet_comparison_snapshot_helpers", Path(__file__).with_name("run_conference_reproduction.py"),
)
_helpers = importlib.util.module_from_spec(_helper_spec)
_helper_spec.loader.exec_module(_helpers)
capture_campaign = _helpers.capture_campaign
require_fresh_outputs = _helpers.require_fresh_outputs
snapshot_environment = _helpers.snapshot_environment
write_snapshot = _helpers.write_snapshot

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / "experiments/foundation/unet_comparison/plan.yaml"
CANDIDATES = (("A", "unet"), ("B", "unet_operator_v2"), ("C", "unet_operator_v2"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, payload: dict, *, exclusive: bool = False) -> None:
    from plasma_surrogate.core.artifact_store import dumps_json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        stream.write(dumps_json(payload, indent=2) + "\n")


def select_winner(results: list[dict]) -> dict:
    """Select only measured finite validation values, then parameter count and A/B/C."""
    from plasma_surrogate.benchmark.tuning_selection import require_validation_objective

    if [row["candidate"] for row in results] != [name for name, _ in CANDIDATES]:
        raise ValueError("All three predeclared candidates must finish before selection")
    for row in results:
        _, mode = require_validation_objective(row)
        if mode != "min":
            raise ValueError("The fixed UNet comparison requires a minimizing validation objective")
    versions = {row["validation_selection_objective_version"] for row in results}
    metrics = {row["validation_selection_metric"] for row in results}
    if len(versions) != 1 or len(metrics) != 1:
        raise ValueError("Candidates must use the same measured validation objective")
    return min(results, key=lambda row: (
        row["validation_selection_value"], row["trainable_parameters"], row["candidate"],
    ))


def _load_plan(path: Path) -> dict:
    plan = yaml.safe_load(path.read_text(encoding="utf-8"))
    if plan.get("kind") not in {"conference_regression", "cpu_smoke"}:
        raise ValueError("plan.kind must be conference_regression or cpu_smoke")
    rows = plan.get("candidates", [])
    if [(row.get("id"), row.get("model")) for row in rows] != list(CANDIDATES):
        raise ValueError("The plan must declare exactly A:unet, B:unet_operator_v2, C:unet_operator_v2")
    if int(plan["effective_seed"]) != int(plan["seed"]) + 1:
        raise ValueError("The plan must retain the declared seed + 1 effective initialization")
    if plan["kind"] == "conference_regression" and (
        int(plan["seed"]) != 412 or int(plan["max_total_epochs"]) != 660
        or plan["expected_split_counts"] != {"train": 54, "val": 11, "test": 13}
    ):
        raise ValueError("Conference acceptance retains seed412 and the 54/11/13, 660-epoch budget")
    return plan


def run_comparison(plan_path: Path, output: Path, *, cpu: bool = False) -> None:
    """Capture one source/driver/config set, then run that saved driver once."""
    plan_path, output = plan_path.resolve(), output.resolve()
    plan = _load_plan(plan_path)
    if plan["kind"] == "cpu_smoke" and not cpu:
        raise ValueError("cpu_smoke plans require --cpu and do not establish conference acceptance")
    require_fresh_outputs({}, output_root=output)
    paths = {row["id"]: (plan_path.parent / row["config"]).resolve() for row in plan["candidates"]}
    paths["plan"] = plan_path
    for key in ("frozen_reference", "macro_reference"):
        if key in plan:
            paths[key] = (plan_path.parent / plan[key]).resolve()
    driver = Path(__file__).resolve()
    helper = driver.with_name("run_conference_reproduction.py")
    driver_bytes, helper_bytes = driver.read_bytes(), helper.read_bytes()
    sources, inputs = capture_campaign(paths, source_dir=ROOT / "src/plasma_surrogate")
    if driver.read_bytes() != driver_bytes or helper.read_bytes() != helper_bytes:
        raise RuntimeError("Comparison driver changed during capture")
    snapshot = write_snapshot(output, sources, inputs["plan"])
    (snapshot / driver.name).write_bytes(driver_bytes)
    (snapshot / helper.name).write_bytes(helper_bytes)
    captured = {}
    for name, payload in inputs.items():
        destination = snapshot / f"{name}.original{paths[name].suffix}"
        destination.write_bytes(payload)
        captured[name] = {"path": str(destination), "original_path": str(paths[name]),
                          "sha256": hashlib.sha256(payload).hexdigest()}
    source_hashes = {name: hashlib.sha256(payload).hexdigest() for name, payload in sources.items()}
    request = {
        "output": str(output), "snapshot": str(snapshot), "inputs": captured,
        "source_sha256": source_hashes,
        "campaign_source_sha256": hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest(),
        "driver_sha256": hashlib.sha256(driver_bytes).hexdigest(),
        "helper_sha256": hashlib.sha256(helper_bytes).hexdigest(), "cpu": cpu,
    }
    # This preparation is stdlib-only: the parent never imports the live numerical package.
    request_path = snapshot / "execution_request.json"
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    environment = snapshot_environment(snapshot)
    if cpu:
        environment["CUDA_VISIBLE_DEVICES"] = "-1"
    command = [sys.executable, str(snapshot / driver.name), "--execute", str(request_path)]
    record = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "command": command, "cwd": str(snapshot), **request}
    record_path = output / "execution.json"
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    start = time.monotonic()
    try:
        with (output / "execution.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=snapshot, env=environment, stdout=log, stderr=subprocess.STDOUT)
        record["exit_code"] = result.returncode
        result.check_returncode()
        _verify_snapshot(request)
        acceptance = json.loads((output / "acceptance.json").read_text(encoding="utf-8"))
        record["quality_acceptance"] = acceptance["gate"]["status"]
        record["status"] = "acceptance_failed" if acceptance["gate"]["status"] == "failed" else "completed"
    except Exception as error:
        record.update(status="failed", error=repr(error))
        raise
    finally:
        record.update(completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - start)
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def _verify_snapshot(request: dict) -> None:
    snapshot = Path(request["snapshot"])
    actual = {path.relative_to(snapshot / "src/plasma_surrogate").as_posix(): digest(path)
              for path in (snapshot / "src/plasma_surrogate").rglob("*.py")}
    if actual != request["source_sha256"]:
        raise RuntimeError("Frozen package source changed")
    for name, expected in (("run_unet_foundation_comparison.py", request["driver_sha256"]),
                           ("run_conference_reproduction.py", request["helper_sha256"])):
        if digest(snapshot / name) != expected:
            raise RuntimeError(f"Frozen driver changed: {name}")
    for item in request["inputs"].values():
        if digest(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("Frozen plan/config/reference changed")


def _resolved_configs(request: dict, plan: dict) -> dict[str, dict]:
    from plasma_surrogate.core.config import resolve_config_paths

    configs = {}
    for row in plan["candidates"]:
        item = request["inputs"][row["id"]]
        raw = yaml.safe_load(Path(item["path"]).read_text(encoding="utf-8"))
        cfg = resolve_config_paths(raw, Path(item["original_path"]).parent)
        cfg["run_dir"] = request["output"]
        settings = cfg["models"][row["model"]]
        if settings.get("kind", row["model"]) != row["model"] or settings.get("phi_mode", "direct") != "direct":
            raise ValueError("Candidate model and phi mode must match the plan")
        settings["phi_mode"] = "direct"
        configs[row["id"]] = cfg
    base = configs["A"]
    common_keys = ("dataset", "preprocessing", "runtime", "seed", "eval_protocol", "eval")
    training_keys = ("epochs", "lr", "optimizer", "selection", "target_vars", "input_features")
    epochs = 0
    for row in plan["candidates"]:
        cfg, model = configs[row["id"]], row["model"]
        if any(cfg.get(key) != base.get(key) for key in common_keys):
            raise ValueError("Candidate data, fitting, split, region and evaluation settings must be identical")
        if any(cfg["train"].get(key) != base["train"].get(key) for key in ("loss", "physics", "unet_like")):
            raise ValueError("Candidate loss, physics and batching must be identical")
        settings, baseline = cfg["models"][model], base["models"]["unet"]
        if any(settings.get(key) != baseline.get(key) for key in training_keys):
            raise ValueError("Candidate optimization, selection, features and targets must be identical")
        if int(cfg["seed"]) != int(plan["seed"]) or settings["selection"]["mode"] != "best_val_spatial_objective":
            raise ValueError("All candidates require the fixed seed and spatial validation selection")
        epochs += int(settings["epochs"])
    if epochs > int(plan["max_total_epochs"]):
        raise ValueError("Candidate epoch budget exceeds the predeclared total")
    left = configs["B"]["models"]["unet_operator_v2"]["model_cfg"]["unet_operator_v2_cfg"]
    right = configs["C"]["models"]["unet_operator_v2"]["model_cfg"]["unet_operator_v2_cfg"]
    if left.get("use_film") is not False or right.get("use_film") is not True or (
        {key: value for key, value in left.items() if key != "use_film"}
        != {key: value for key, value in right.items() if key != "use_film"}
    ):
        raise ValueError("B and C must differ only by use_film=false/true")
    if plan["kind"] == "conference_regression":
        expected_operator = {"width": 48, "depth": 3, "blocks_per_level": 2, "max_width": 192,
                             "kernel_size": 3, "dropout": 0.0, "downsample": "blur", "upsample": "bilinear",
                             "activation": "silu", "head_mode": "shared", "final_normalization": "none", "use_film": False}
        plain = base["models"]["unet"]["model_cfg"]["conv_cfg"]
        if left != expected_operator or plain != {"base_channels": 48, "depth": 2, "upsample_mode": "resize_conv"}:
            raise ValueError("Conference candidate architectures are predeclared and fixed")
        if epochs != 660 or any(cfg["models"][row["model"]]["epochs"] != 220 for row, cfg in
                                ((row, configs[row["id"]]) for row in plan["candidates"])):
            raise ValueError("The conference plan requires three 220-epoch limits")
    return configs


def regression_gate(macro: dict[str, float], reference_csv: Path | None) -> dict:
    if not macro or any(not math.isfinite(value) or value < 0 for value in macro.values()):
        raise ValueError("Regression acceptance requires finite nonnegative metrics for every target")
    gate = {"status": "not_applicable_cpu_smoke", "case_macro_relative_rmse_percent": macro,
            "metric": "100 * mean_case(physical relative L2 over the declared plasma region)"}
    if reference_csv is not None:
        if set(macro) != {"ne", "ni", "Te", "phi"}:
            raise ValueError("Conference regression acceptance requires all four targets")
        with reference_csv.open(encoding="utf-8-sig", newline="") as stream:
            adopted = next(row for row in csv.DictReader(stream) if row["model_id"] == "unet")
        limits = {key: float(adopted[f"case_macro_relative_rmse_{key}_pct"]) * 1.05 for key in macro}
        passed = {key: macro[key] <= limits[key] for key in macro}
        gate.update(status="passed" if all(passed.values()) else "failed", limit_percent=limits,
                    passed_by_target=passed, reference_model="unet", limit_factor=1.05)
    return gate


def _evaluate_locked_winner(request: dict, plan: dict, context, lock: dict) -> dict:
    import numpy as np
    from plasma_surrogate.eval.held_out import evaluate_test_predictions, save_test_predictions
    from plasma_surrogate.eval.spatial_metrics import build_spatial_distribution_by_case_rows
    from plasma_surrogate.infer import Predictor
    from plasma_surrogate.models.checkpoint import read_checkpoint_metadata

    output = Path(request["output"])
    if digest(output / lock["config"]) != lock["config_sha256"] or (
        digest(output / "resolved_config.yaml") != lock["shared_config_sha256"]
    ):
        raise RuntimeError("Locked inference configuration changed before test inference")
    for name, expected in lock["checkpoint_sha256"].items():
        if digest(output / lock["checkpoint"] / name) != expected:
            raise RuntimeError("Locked winner checkpoint changed before test inference")
    engine = Predictor.load(output, checkpoint_dir=lock["checkpoint"],
        output_dir=output / "winner_test/inference", inference={"qoi": {"enabled": False}, "derived_fields": []})
    targets = list(context.bundle.schemas["output_layout"]["vars"])
    indexed = {case["case_id"]: case for case in context.dataset.cases}
    ids = list(context.bundle.split(plan["split"])["test"])
    predictions, truths, masks = {key: [] for key in targets}, {key: [] for key in targets}, []
    for case_id in ids:
        case = indexed[case_id]
        geom = {"structure_npz": case["structure_npz"]} if engine.requires_case_structure else {"geom_id": case.get("geom_id", "default")}
        result = engine.predict(cond=dict(case["cond"]), geom=geom,
            axis={"mode": context.axis_mode, "value": float(case["axis"])}, save_outputs=False)
        for key in targets:
            predictions[key].append(np.asarray(result.fields_phys[key]).reshape(1, *context.dataset.shape))
            truths[key].append(np.asarray(case["y"][key]).reshape(1, *context.dataset.shape))
        masks.append(np.asarray(result.geometry["mask_plasma"]).reshape(context.dataset.shape))
    pred = {key: np.stack(values) for key, values in predictions.items()}
    truth = {key: np.stack(values) for key, values in truths.items()}
    mask = np.stack(masks)
    metadata = read_checkpoint_metadata(output / lock["checkpoint"])
    potential = context.bundle.schemas.get("target_role_schema", {}).get("role_to_targets", {}).get("potential", [])
    archive = save_test_predictions(output / "winner_test", checkpoint_meta=metadata, case_ids=ids,
        targets=targets, true_eval=truth, pred_eval=pred, mask_plasma=mask,
        potential_key=potential[0] if len(potential) == 1 else None, metric_region="plasma_only")
    metrics = evaluate_test_predictions(archive, checkpoint_meta=metadata, case_ids=ids,
        targets=targets, spatial_shape=context.dataset.shape)
    save_json(output / "winner_test/metrics.json", metrics)
    if not metrics["validity_flags"]["target_metrics_valid"]:
        raise ValueError("Locked winner has invalid test fields; no fallback candidate will be evaluated")
    rows = build_spatial_distribution_by_case_rows(pred_eval=pred, true_eval=truth, mask_plasma=mask,
        vars_for_summary=targets, case_ids=ids, region_by_var={key: "plasma_only" for key in targets})
    save_json(output / "winner_test/case_metrics.json", {"rows": rows})
    macro = {}
    for key in targets:
        values = [float(row["physical_rel_l2"]) * 100 for row in rows if row["var"] == key]
        if len(values) != len(ids) or not np.all(np.isfinite(values)):
            raise ValueError(f"Undefined case-relative RMSE for {key}; no fallback candidate will be evaluated")
        macro[key] = float(np.mean(values))
    gate = regression_gate(macro, Path(request["inputs"]["macro_reference"]["path"])
                           if plan["kind"] == "conference_regression" else None)
    result = {"winner": lock["candidate"], "test_usage": "known regression acceptance, not an untouched test",
              "evaluated_case_ids": ids, "checkpoint": lock["checkpoint"], "prediction_archive_sha256": digest(archive),
              "retrained_for_test": False, "fallback_candidates_evaluated": [], "gate": gate}
    save_json(output / "acceptance.json", result)
    for name, expected in lock["checkpoint_sha256"].items():
        if digest(output / lock["checkpoint"] / name) != expected:
            raise RuntimeError("Locked winner checkpoint changed during test inference")
    return result


def execute_saved(request: dict) -> None:
    import importlib.metadata
    import platform
    import plasma_surrogate
    import torch
    from plasma_surrogate.pipeline.runtime_context import prepare_data, read_data
    from plasma_surrogate.benchmark.tuning_selection import validation_selection_from_history
    from plasma_surrogate.train.execution import train_split

    output, snapshot = Path(request["output"]), Path(request["snapshot"])
    if not Path(plasma_surrogate.__file__).resolve().is_relative_to(snapshot / "src"):
        raise RuntimeError("Numerical package import escaped the saved source")
    _verify_snapshot(request)
    plan = _load_plan(Path(request["inputs"]["plan"]["path"]))
    configs = _resolved_configs(request, plan)
    torch.set_num_threads(int(plan.get("host_threads", 4)))
    save_json(output / "training_process_environment.json", {
        "scope": "observed inside the process that trains all three candidates",
        "python": sys.version, "executable": sys.executable, "package_file": plasma_surrogate.__file__,
        "platform": platform.platform(),
        "dependencies": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions() if dist.metadata["Name"]},
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() and torch.cuda.device_count() else None,
        "cuda_available": torch.cuda.is_available(), "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "devices": [{"name": torch.cuda.get_device_name(index),
                     "capability": list(torch.cuda.get_device_capability(index)),
                     "total_memory": torch.cuda.get_device_properties(index).total_memory}
                    for index in range(torch.cuda.device_count())],
    })
    base = configs["A"]
    context = read_data(base)
    prepare_data(context)
    membership = context.bundle.split(plan["split"])
    if {key: len(membership[key]) for key in ("train", "val", "test")} != plan["expected_split_counts"]:
        raise ValueError("Actual split counts differ from the predeclared plan")
    if plan["kind"] == "conference_regression":
        reference = json.loads(Path(request["inputs"]["frozen_reference"]["path"]).read_text(encoding="utf-8"))
        if membership != reference["membership"]:
            raise ValueError("Conference train/validation/test case membership changed")
        expected = reference["reference_sha256"][reference["macro_reference"]]
        if digest(Path(request["inputs"]["macro_reference"]["path"])) != expected:
            raise ValueError("Adopted acceptance reference changed")
    save_json(output / "split_membership.json", membership)
    results = []
    for row in plan["candidates"]:
        name, model_name, cfg = row["id"], row["model"], configs[row["id"]]
        candidate = output / "candidates" / name
        candidate.mkdir(parents=True)
        config_path = candidate / "config.resolved.yaml"
        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"Training candidate {name}: {model_name}; test evaluation deferred", flush=True)
        dispatch = train_split(bundle=context.bundle, dataset=context.dataset, run_cfg=cfg,
            model_name=model_name, model_dir=candidate, split_name=plan["split"],
            geom_ctx=context.geom_provider.get(), seed=int(plan["effective_seed"]),
            evaluate_test=False, retain_test_predictions=False, metric_region="plasma_only")
        if (dispatch.pred_eval or dispatch.true_eval or dispatch.metrics or dispatch.r2_scores
            or dispatch.held_out_path is not None or dispatch.evaluation_geometry is not None):
            raise RuntimeError("Candidate training performed test work before the winner lock")
        selected = next(item for item in dispatch.history if float(item.get("selected_epoch_flag", 0)) > 0.5)
        result = {"candidate": name, "model": model_name, **validation_selection_from_history(dispatch.history),
                  "trainable_parameters": sum(value.numel() for value in dispatch.model.net.parameters() if value.requires_grad),
                  "checkpoint": (candidate / "checkpoints").relative_to(output).as_posix(),
                  "checkpoint_sha256": {filename: digest(candidate / "checkpoints" / filename) for filename in ("meta.json", "weights.npz")},
                  "config": config_path.relative_to(output).as_posix(), "config_sha256": digest(config_path),
                  "training_run_id": dispatch.checkpoint_meta["training_run_id"],
                  "effective_seed": dispatch.checkpoint_meta["effective_seed"],
                  "preprocessing_hash": dispatch.checkpoint_meta["preprocessing_hash"],
                  "parameter_device": str(next(dispatch.model.net.parameters()).device),
                  "selection_effective_weights": {key.removeprefix("selection_effective_weight_"): value
                      for key, value in selected.items() if key.startswith("selection_effective_weight_")},
                  "test_evaluation": dispatch.checkpoint_meta["test_evaluation"]}
        results.append(result)
        save_json(output / "validation_results.json", {"selection_uses": "validation only", "candidates": results})
        del dispatch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    winner = select_winner(results)
    if winner["validation_selection_objective_version"] != "case_macro_spatial_rmse_v3":
        raise ValueError("The new plan requires measured spatial-selection v3 weights")
    lock = {**winner, "locked_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": request["campaign_source_sha256"], "driver_sha256": request["driver_sha256"],
            "plan_sha256": request["inputs"]["plan"]["sha256"], "split_membership": membership,
            "shared_config_sha256": digest(output / "resolved_config.yaml"),
            "tie_rule": "validation value, then trainable parameter count, then A/B/C",
            "test_usage": "known regression acceptance, not an untouched test"}
    save_json(output / "winner_lock.json", lock, exclusive=True)
    lock_hash = digest(output / "winner_lock.json")
    _verify_snapshot(request)
    result = _evaluate_locked_winner(request, plan, context, lock)
    if digest(output / "winner_lock.json") != lock_hash:
        raise RuntimeError("Winner lock changed during test evaluation")
    _verify_snapshot(request)
    print(f"Locked candidate {winner['candidate']}; regression gate={result['gate']['status']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--cpu", action="store_true", help="Disable CUDA; required for a separately declared cpu_smoke plan")
    parser.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute is not None:
        execute_saved(json.loads(args.execute.read_text(encoding="utf-8")))
    else:
        if args.output_root is None:
            parser.error("--output-root must name a fresh campaign directory")
        run_comparison(args.plan, args.output_root, cpu=args.cpu)


if __name__ == "__main__":
    main()
