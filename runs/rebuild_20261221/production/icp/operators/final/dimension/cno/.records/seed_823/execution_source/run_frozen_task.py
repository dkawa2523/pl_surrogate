"""Explicitly run a producer CLI task from saved package, driver and YAML bytes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("run", "fit", "prepare")
ENVIRONMENT_KEYS = ("PYTHONPATH", "PYTHONHASHSEED", "CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE",
                    "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_spec = importlib.util.spec_from_file_location(
    "_frozen_task_helpers", Path(__file__).with_name("run_conference_reproduction.py"),
)
_helpers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_helpers)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_record(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_snapshot(request: dict) -> None:
    snapshot = Path(request["snapshot"])
    actual = {path.relative_to(snapshot / "src/plasma_surrogate").as_posix(): digest(path)
              for path in (snapshot / "src/plasma_surrogate").rglob("*.py")}
    if actual != request["source_sha256"]:
        raise RuntimeError("Saved package source changed")
    for name, expected in request["saved_files_sha256"].items():
        if digest(snapshot / name) != expected:
            raise RuntimeError(f"Saved driver, helper or YAML changed: {name}")


def observe_runtime() -> dict:
    """Observe this CLI process; do not import an unused optional backend."""
    result = {"scope": "same CLI execution process at the stated boundary",
              "environment": {key: os.environ[key] for key in ENVIRONMENT_KEYS if key in os.environ}}
    torch = sys.modules.get("torch")
    if torch is None:
        result["torch"] = {"imported": False, "unavailable_reason": "not imported by this process at this boundary"}
        return result
    result["torch"] = {
        "imported": True, "version": str(torch.__version__), "threads": torch.get_num_threads(),
        "cuda_runtime": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() and torch.cuda.device_count() else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_available": torch.cuda.is_available(),
        "devices": [{"name": torch.cuda.get_device_name(i),
                     "capability": list(torch.cuda.get_device_capability(i)),
                     "total_memory": torch.cuda.get_device_properties(i).total_memory}
                    for i in range(torch.cuda.device_count())],
    }
    return result


def execute_saved(request: dict) -> int:
    import importlib.metadata
    import yaml
    import plasma_surrogate
    from plasma_surrogate.cli.main import main as cli_main
    from plasma_surrogate.core.config import resolve_config_paths

    snapshot = Path(request["snapshot"])
    if not Path(plasma_surrogate.__file__).resolve().is_relative_to(snapshot / "src"):
        raise RuntimeError("Package import escaped the saved source")
    verify_snapshot(request)
    output = Path(request["run_dir"])
    _helpers.require_fresh_outputs({"task": output})
    cfg = yaml.safe_load((snapshot / "config.original.yaml").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("configuration must be a YAML mapping")
    cfg = resolve_config_paths(cfg, Path(request["original_config"]).parent)
    cfg["run_dir"] = str(output)
    effective = snapshot / "config.effective.yaml"
    effective.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    argv = request["task"].split("-") + ["--config", str(effective)]
    record_path = Path(request["record_path"])
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record.update(status="running", cli_argv=argv, effective_config_sha256=digest(effective),
                  source_import=str(Path(plasma_surrogate.__file__).resolve()),
                  runtime_before=observe_runtime(),
                  process={"pid": os.getpid(), "python": sys.version, "executable": sys.executable,
                           "platform": {key: getattr(platform, key)() for key in ("system", "release", "machine", "processor")},
                           "dependencies": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
                                            if dist.metadata["Name"]}})
    save_record(record_path, record)
    try:
        code = int(cli_main(argv))
        record.update(cli_exit_code=code, status="succeeded" if code == 0 else "failed")
        return code
    except Exception as error:
        record.update(status="failed", error=repr(error))
        raise
    finally:
        record["runtime_after"] = observe_runtime()
        try:
            verify_snapshot(request)
            if digest(effective) != record["effective_config_sha256"]:
                raise RuntimeError("Effective CLI configuration changed during execution")
        except Exception as error:
            record.update(status="failed", source_verification_error=repr(error))
            raise
        finally:
            save_record(record_path, record)


def run_frozen_task(task: str, config: Path, output_root: Path, *, run_dir: Path | None = None) -> dict:
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}")
    config, output_root = config.resolve(), output_root.resolve()
    _helpers.require_fresh_outputs({}, output_root=output_root)
    if run_dir is not None:
        _helpers.require_fresh_outputs({}, output_root=run_dir)
    driver = Path(__file__).resolve()
    helper = driver.with_name("run_conference_reproduction.py")
    driver_bytes, helper_bytes = driver.read_bytes(), helper.read_bytes()
    sources, configs = _helpers.capture_campaign({"task": config}, source_dir=ROOT / "src/plasma_surrogate")
    if driver.read_bytes() != driver_bytes or helper.read_bytes() != helper_bytes:
        raise RuntimeError("Execution driver changed during capture")
    snapshot = _helpers.write_snapshot(output_root, sources, configs["task"])
    (snapshot / driver.name).write_bytes(driver_bytes)
    (snapshot / helper.name).write_bytes(helper_bytes)
    request = {
        "task": task, "snapshot": str(snapshot), "original_config": str(config),
        "run_dir": str(run_dir or output_root / "run"), "record_path": str(output_root / "execution.json"),
        "source_sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in sources.items()},
        "saved_files_sha256": {driver.name: hashlib.sha256(driver_bytes).hexdigest(),
                               helper.name: hashlib.sha256(helper_bytes).hexdigest(),
                               "config.original.yaml": hashlib.sha256(configs["task"]).hexdigest()},
    }
    request_path = snapshot / "request.json"
    save_record(request_path, request)
    environment = _helpers.snapshot_environment(snapshot)
    # The conference helper pins TF32; this generic entry preserves caller precision.
    if "NVIDIA_TF32_OVERRIDE" in os.environ:
        environment["NVIDIA_TF32_OVERRIDE"] = os.environ["NVIDIA_TF32_OVERRIDE"]
    else:
        environment.pop("NVIDIA_TF32_OVERRIDE", None)
    command = [sys.executable, str(snapshot / driver.name), "--execute", str(request_path)]
    record_path = Path(request["record_path"])
    record = {**request, "status": "preparing", "command": command, "cwd": str(snapshot),
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "external_dependencies": "Dataset bytes and dependency distributions are referenced, not bundled; runtime flags are boundary observations, not per-step instrumentation."}
    save_record(record_path, record)
    start = time.monotonic()
    try:
        with (output_root / "execution.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=snapshot, env=environment, stdout=log, stderr=subprocess.STDOUT)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["subprocess_exit_code"] = result.returncode
        result.check_returncode()
        verify_snapshot(request)
        if run_dir is not None:
            record["comparison_sha256"] = comparison_hashes(run_dir)
    except Exception as error:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record.update(status="failed", error=repr(error))
        if isinstance(error, subprocess.CalledProcessError):
            record["subprocess_exit_code"] = error.returncode
        raise
    finally:
        record.update(completed_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - start)
        save_record(record_path, record)
    return record


def comparison_hashes(run: Path) -> dict[str, str]:
    return {name: digest(run / name) for name in ("leaderboard.csv", "summary.json")}


def comparison_succeeded(run: Path) -> bool:
    summary = run / "summary.json"
    return (summary.is_file() and (run / "leaderboard.csv").is_file()
            and json.loads(summary.read_text(encoding="utf-8"))["status"] == "succeeded")


def execution_seconds(run: Path, *, config: Path | None = None) -> float:
    """Count only a completed fit whose frozen record belongs to this result."""
    record = run.parent / ".records" / run.name / "execution.json"
    saved = json.loads(record.read_text(encoding="utf-8"))
    if (saved["status"] != "succeeded" or saved["subprocess_exit_code"] != 0
            or Path(saved["run_dir"]).resolve() != run.resolve()):
        raise ValueError(f"Different or failed run in {run}, use a fresh output")
    if saved.get("comparison_sha256") != comparison_hashes(run):
        raise ValueError(f"Unverified or changed comparison results in {run}")
    if config is not None:
        verify_snapshot(saved)
        if digest(Path(saved["snapshot"]) / "config.effective.yaml") != saved["effective_config_sha256"]:
            raise ValueError(f"Effective configuration changed in {run}")
        if (saved["saved_files_sha256"]["config.original.yaml"] != digest(config)
                or Path(saved["original_config"]) != config.resolve()):
            raise ValueError(f"Different configuration in {run}, use a fresh output")
    seconds = float(saved["elapsed_seconds"])
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid elapsed_seconds in {record}")
    if not comparison_succeeded(run):
        raise ValueError(f"Incomplete evaluation in {run}")
    return seconds


def fit_comparison(config: Path, run: Path) -> float:
    """Re-use an identical, verified comparison or capture one fresh fit."""
    capture = run.parent / ".records" / run.name
    if not (capture / "execution.json").is_file():
        run_frozen_task("fit", config, capture, run_dir=run)
    return execution_seconds(run, config=config)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output-root", type=Path, help="Fresh record directory; task outputs go in its run/ child")
    parser.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.execute:
        return execute_saved(json.loads(args.execute.read_text(encoding="utf-8")))
    if args.task is None or args.config is None or args.output_root is None:
        parser.error("--task, --config and --output-root are required")
    record = run_frozen_task(args.task, args.config, args.output_root)
    print(json.dumps({"status": record["status"], "run_dir": record["run_dir"],
                      "execution_record": record["record_path"]}, indent=2))
    return int(record["subprocess_exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
