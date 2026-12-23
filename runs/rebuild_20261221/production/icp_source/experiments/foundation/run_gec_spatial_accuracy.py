"""Train a finite GEC spatial plan and test one physical-validation winner."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

import run_unet_foundation_comparison as previous

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "experiments/foundation/gec_spatial_accuracy/plan.yaml"
SCRIPTS = (
    "run_gec_spatial_accuracy.py", "run_unet_foundation_comparison.py",
    "run_conference_reproduction.py", "spatial_evaluation.py",
)


def _verify(request: dict) -> None:
    snapshot = Path(request["snapshot"])
    actual = {p.relative_to(snapshot / "src/plasma_surrogate").as_posix(): previous.digest(p)
              for p in (snapshot / "src/plasma_surrogate").rglob("*.py")}
    if actual != request["source_sha256"]:
        raise RuntimeError("Saved package source changed")
    for name, expected in request["script_sha256"].items():
        if previous.digest(snapshot / name) != expected:
            raise RuntimeError(f"Saved experiment script changed: {name}")
    for item in request["inputs"].values():
        if previous.digest(Path(item["path"])) != item["sha256"]:
            raise RuntimeError("Saved plan, recipe or reference changed")


def run(plan_path: Path, output: Path, *, cpu: bool = False) -> None:
    plan_path, output = plan_path.resolve(), output.resolve()
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    previous.require_fresh_outputs({}, output_root=output)
    paths = {r["id"]: (plan_path.parent / r["config"]).resolve() for r in plan["candidates"]}
    paths.update(plan=plan_path, frozen_reference=(plan_path.parent / plan["frozen_reference"]).resolve(),
                 macro_reference=(plan_path.parent / plan["macro_reference"]).resolve())
    sources, inputs = previous.capture_campaign(paths, source_dir=ROOT / "src/plasma_surrogate")
    scripts = {name: Path(__file__).with_name(name).read_bytes() for name in SCRIPTS}
    snapshot = previous.write_snapshot(output, sources, inputs["plan"])
    for name, payload in scripts.items():
        (snapshot / name).write_bytes(payload)
    captured = {}
    for name, payload in inputs.items():
        p = snapshot / f"{name}.original{paths[name].suffix}"
        p.write_bytes(payload)
        captured[name] = {"path": str(p), "original_path": str(paths[name]),
                          "sha256": hashlib.sha256(payload).hexdigest()}
    request = {"snapshot": str(snapshot), "output": str(output), "inputs": captured,
               "source_sha256": {name: hashlib.sha256(value).hexdigest() for name, value in sources.items()},
               "script_sha256": {name: hashlib.sha256(value).hexdigest() for name, value in scripts.items()},
               "baseline_run": str((plan_path.parent / plan["baseline"]["run_dir"]).resolve())}
    request_path = snapshot / "execution_request.json"
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    env = previous.snapshot_environment(snapshot)
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    command = [sys.executable, str(snapshot / Path(__file__).name), "--execute", str(request_path)]
    record = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
              "command": command, "cwd": str(snapshot), **request}
    p = output / "execution.json"
    p.write_text(json.dumps(record, indent=2), encoding="utf-8")
    started = time.monotonic()
    try:
        with (output / "execution.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=snapshot, env=env, stdout=log, stderr=subprocess.STDOUT)
        record["exit_code"] = result.returncode
        result.check_returncode()
        _verify(request)
        result = json.loads((output / "result.json").read_text(encoding="utf-8"))
        record["status"] = result["status"]
    except Exception as error:
        record.update(status="failed", error=repr(error))
        raise
    finally:
        record.update(completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started)
        p.write_text(json.dumps(record, indent=2), encoding="utf-8")


def validation_eligibility(candidate: dict, baseline: dict, *, reference_scope: str = "validation") -> list[str]:
    """A new model must improve the observed spatial defect without hiding regression."""
    reasons = []
    if not candidate["score"] < baseline["score"]:
        reasons.append("physical_spatial_score_not_improved")
    for target, ref in baseline["per_target"].items():
        actual = candidate["per_target"][target]
        if actual["relative_rmse_mean"] > 1.05 * ref["relative_rmse_mean"]:
            reasons.append(f"{target}:{reference_scope}_relative_rmse_exceeds_baseline_times1.05")
        if target in {"ne", "ni"}:
            if not actual["gradient_relative_l2_mean"] < ref["gradient_relative_l2_mean"]:
                reasons.append(f"{target}:physical_gradient_not_improved")
            if actual["negative_fraction_mean"] != 0 or actual["floor_hit_count"] != 0:
                reasons.append(f"{target}:negative_or_floor_action")
    return reasons


def spatial_acceptance(candidate: dict, baseline: dict, regression_gate: dict) -> dict:
    """Accept a locked model's spatial improvement separately from completed work."""
    reasons = validation_eligibility(candidate, baseline, reference_scope="known_regression")
    if regression_gate["status"] != "passed":
        reasons.append("original_four_rmse_gate_not_passed")
    if candidate["per_target"]["Te"]["negative_fraction_mean"] != 0:
        reasons.append("Te:negative_temperature")
    for target in ("ne", "ni"):
        if candidate["per_target"][target]["true_floor_hit_count"] != 0:
            reasons.append(f"{target}:active_truth_floor_action")
    return {
        "status": "passed" if not reasons else "failed", "reasons": reasons,
        "reference": "saved C checkpoint on the same 13 known regression cases, evaluated after winner lock",
        "requirements": "original four RMSE gates; common spatial score and both density gradient means improve; "
                        "each target relative RMSE <= baseline times1.05; density negative/prediction/truth floor actions zero; Te nonnegative",
        "selection_uses_test": False,
    }


def execute(request: dict) -> None:
    import importlib.metadata
    import numpy as np
    import plasma_surrogate
    import torch
    from plasma_surrogate.pipeline.runtime_context import prepare_data, read_data
    from plasma_surrogate.benchmark.tuning_selection import validation_selection_from_history
    from plasma_surrogate.core.config import resolve_config_paths
    from plasma_surrogate.train.execution import train_split
    from spatial_evaluation import evaluate_cases

    output, snapshot = Path(request["output"]), Path(request["snapshot"])
    if not Path(plasma_surrogate.__file__).resolve().is_relative_to(snapshot / "src"):
        raise RuntimeError("Package import escaped saved source")
    _verify(request)
    plan = yaml.safe_load(Path(request["inputs"]["plan"]["path"]).read_text(encoding="utf-8"))
    names = [row["id"] for row in plan.get("candidates", [])]
    if (plan["kind"] != "gec_spatial_accuracy" or not names or len(names) != len(set(names))
        or any(not isinstance(name, str) or not name.isalnum() for name in names)):
        raise ValueError("This finite experiment requires distinct alphanumeric declared candidate IDs")
    torch.set_num_threads(int(plan["host_threads"]))
    previous.save_json(output / "training_process_environment.json", {
        "scope": "observed in the actual process performing the declared candidate trainings",
        "package_file": plasma_surrogate.__file__, "python": sys.version, "executable": sys.executable,
        "dependencies": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata["Name"]},
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() and torch.cuda.device_count() else None,
        "cuda_available": torch.cuda.is_available(), "threads": torch.get_num_threads(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "NVIDIA_TF32_OVERRIDE": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    })
    reference = json.loads(Path(request["inputs"]["frozen_reference"]["path"]).read_text(encoding="utf-8"))
    adopted_hash = reference["reference_sha256"][reference["macro_reference"]]
    if previous.digest(Path(request["inputs"]["macro_reference"]["path"])) != adopted_hash:
        raise ValueError("Original adopted regression reference changed")
    baseline = None
    results = []
    total_epochs = 0
    contexts = {}
    for row in plan["candidates"]:
        name = row["id"]
        item = request["inputs"][name]
        cfg = resolve_config_paths(yaml.safe_load(Path(item["path"]).read_text(encoding="utf-8")),
                                   Path(item["original_path"]).parent)
        candidate = output / "candidates" / name
        candidate.mkdir(parents=True)
        cfg["run_dir"] = str(candidate)
        settings = cfg["models"][row["model"]]
        if settings.get("kind", row["model"]) != row["model"] or settings.get("phi_mode", "direct") != "direct":
            raise ValueError("Candidate model and phi mode must match the plan")
        settings["phi_mode"] = "direct"
        total_epochs += int(settings["epochs"])
        if total_epochs > int(plan["max_total_epochs"]) or int(settings["epochs"]) > 220:
            raise ValueError("Predeclared finite epoch budget exceeded")
        config_path = candidate / "resolved_config.yaml"
        context = read_data(cfg)
        prepare_data(context)
        contexts[name] = context
        membership = context.bundle.split(plan["split"])
        if membership != reference["membership"]:
            raise ValueError("Declared GEC train/validation/test membership changed")
        if {k: len(membership[k]) for k in ("train", "val", "test")} != plan["expected_split_counts"]:
            raise ValueError("Actual split counts changed")
        indexed = {c["case_id"]: c for c in context.dataset.cases}
        for target in ("ne", "ni"):
            count = sum(int(np.count_nonzero(np.asarray(indexed[c]["y"][target])[
                np.asarray(context.geom_provider.get().mask_plasma)>0.5] <= 1e-30)) for c in membership["train"]+membership["val"])
            if count:
                raise ValueError(f"{target}: explicit floor would alter {count} active training/validation values")
        validation_cases = [indexed[c] for c in membership["val"]]
        if baseline is None:
            baseline = evaluate_cases(Path(request["baseline_run"]), plan["baseline"]["checkpoint_dir"],
                validation_cases, output / "baseline_validation", positive_targets=("ne", "ni", "Te"),
                target_weights=plan["target_weights"], make_plots=False)
        print(f"Training {name}: {settings['epochs']} epochs maximum; test deferred", flush=True)
        dispatch = train_split(bundle=context.bundle, dataset=context.dataset, run_cfg=cfg,
            model_name=row["model"], model_dir=candidate, split_name=plan["split"],
            geom_ctx=context.geom_provider.get(), seed=int(plan["effective_seed"]),
            evaluate_test=False, retain_test_predictions=False, metric_region="plasma_only")
        if dispatch.pred_eval or dispatch.true_eval or dispatch.metrics or dispatch.held_out_path is not None:
            raise RuntimeError("Candidate training evaluated test data")
        inner = validation_selection_from_history(dispatch.history)
        checkpoint_hashes = {f: previous.digest(candidate / "checkpoints" / f) for f in ("meta.json", "weights.npz")}
        del dispatch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        validation = evaluate_cases(candidate, "checkpoints", validation_cases, candidate / "validation_physical",
            positive_targets=("ne", "ni", "Te"), target_weights=plan["target_weights"], make_plots=False)
        reasons = validation_eligibility(validation, baseline)
        result = {"candidate": name, "score": validation["score"], "validation": validation,
                  "eligibility_failures": reasons, "inner_checkpoint_selection": inner,
                  "checkpoint_sha256": checkpoint_hashes, "config_sha256": previous.digest(config_path),
                  "active_training_validation_density_floor_count": 0}
        results.append(result)
        previous.save_json(output / "validation_results.json", {"baseline": baseline, "candidates": results})
    eligible = [r for r in results if not r["eligibility_failures"]]
    if not eligible:
        previous.save_json(output / "result.json", {"status": "validation_failed", "test_evaluated": False,
            "reason": "No candidate met the predeclared physical validation improvement/regression guards"})
        _verify(request)
        return
    winner = min(eligible, key=lambda r: (r["score"], r["candidate"]))
    name = winner["candidate"]
    lock = {**winner, "locked_utc": datetime.now(timezone.utc).isoformat(),
            "test_usage": "known regression cases; no test selection or fallback",
            "source_sha256": request["source_sha256"], "plan_sha256": request["inputs"]["plan"]["sha256"]}
    lock_path = output / "winner_lock.json"
    previous.save_json(lock_path, lock, exclusive=True)
    lock_hash = previous.digest(lock_path)
    context = contexts[name]
    indexed = {c["case_id"]: c for c in context.dataset.cases}
    test_cases = [indexed[c] for c in context.bundle.split(plan["split"])["test"]]
    baseline_test = evaluate_cases(Path(request["baseline_run"]), plan["baseline"]["checkpoint_dir"],
        test_cases, output / "baseline_test", positive_targets=("ne", "ni", "Te"),
        target_weights=plan["target_weights"], make_plots=False)
    test = evaluate_cases(output / "candidates" / name, "checkpoints", test_cases, output / "winner_test",
        positive_targets=("ne", "ni", "Te"), target_weights=plan["target_weights"], make_plots=True)
    macro = {target: 100*item["relative_rmse_mean"] for target, item in test["per_target"].items()}
    gate = previous.regression_gate(macro, Path(request["inputs"]["macro_reference"]["path"]))
    spatial_gate = spatial_acceptance(test, baseline_test, gate)
    previous.save_json(output / "result.json", {"status": "completed" if spatial_gate["status"] == "passed" else "acceptance_failed",
        "computation_status": "completed", "winner": name, "test_evaluated": True,
        "test": test, "baseline_test": baseline_test, "regression_gate": gate, "spatial_gate": spatial_gate,
        "retrained_for_test": False, "fallback_candidates_evaluated": []})
    if previous.digest(lock_path) != lock_hash:
        raise RuntimeError("Winner lock changed during final evaluation")
    for filename, expected in winner["checkpoint_sha256"].items():
        if previous.digest(output / "candidates" / name / "checkpoints" / filename) != expected:
            raise RuntimeError("Winner checkpoint changed during final evaluation")
    _verify(request)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute:
        execute(json.loads(args.execute.read_text(encoding="utf-8")))
    elif args.output_root:
        run(args.plan, args.output_root, cpu=args.cpu)
    else:
        parser.error("--output-root must name a fresh experiment directory")


if __name__ == "__main__":
    main()
