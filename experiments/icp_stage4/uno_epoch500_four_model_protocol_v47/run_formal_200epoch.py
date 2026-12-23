#!/usr/bin/env python
"""Train Formal SDF then Formal Dimension for 200 epochs in isolated run roots."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ENTRY = HERE / "performance_probe_entry.py"
CONFIG_ROOT = HERE / "configs/generated/formal_200epoch"
RUN_ROOT = ROOT / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/icp_uno_epoch500_four_model_v47/formal_200epoch"
STATUS_PATH = REPORT_ROOT / "training_status.json"
EPOCHS = 200
SEED = 1237
POLL_SECONDS = 10.0

FORMAL_ROOT = ROOT / "configs/experimental/icp_stage4/conference_continuity_v45/final"
MODELS: tuple[tuple[str, Path, Path], ...] = (
    (
        "formal_sdf",
        FORMAL_ROOT / "conference_sdf/seed_1237.yaml",
        ROOT / "runs/icp_conference_continuity_v45/final/conference_sdf/seed_1237/preprocessing",
    ),
    (
        "formal_dimension",
        FORMAL_ROOT / "conference_dimension/seed_1237.yaml",
        ROOT / "runs/icp_conference_continuity_v45/final/conference_dimension/seed_1237/preprocessing",
    ),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid YAML mapping: {path}")
    return payload


def _prepare_config(name: str, source_config: Path, preprocessing: Path) -> Path:
    if not source_config.is_file():
        raise FileNotFoundError(source_config)
    if not (preprocessing / "validation/report.json").is_file():
        raise FileNotFoundError(f"incomplete preprocessing bundle: {preprocessing}")

    payload = deepcopy(_load_yaml(source_config))
    benchmark = payload.get("benchmark", payload)
    run_dir = RUN_ROOT / name / f"seed_{SEED}"
    benchmark["output_dir"] = _relative(run_dir)
    benchmark["seed"] = SEED
    train = benchmark["train"]["u_no"]
    train["epochs"] = EPOCHS
    train["batch_size_cases"] = 16
    metadata = benchmark.setdefault("metadata", {})
    metadata.update(
        {
            "study": "icp_formal_sdf_dimension_200epoch_v47",
            "training_epochs": EPOCHS,
            "epochs": EPOCHS,
            "formal_axis_seed": SEED,
            "formal_200epoch_model": name,
            "formal_200epoch_sequence": ["formal_sdf", "formal_dimension"],
            "performance_probe_kind": "formal",
            "performance_probe_runtime_only": False,
            "performance_probe_runtime_proxy": False,
            "performance_probe_source_preprocessing": _relative(preprocessing),
        }
    )
    if "benchmark" in payload:
        payload["benchmark"] = benchmark
        payload["runtime"] = deepcopy(benchmark.get("runtime", payload.get("runtime", {})))
    else:
        payload = {"benchmark": benchmark}

    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    destination = CONFIG_ROOT / f"{name}.yaml"
    destination.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return destination


def _progress_path(run_dir: Path) -> Path:
    return run_dir / "models/u_no/eval_protocol/interp/train/scalars/progress_latest.json"


def _read_progress(run_dir: Path) -> dict[str, Any]:
    path = _progress_path(run_dir)
    if not path.is_file():
        return {"epochs_completed": 0, "training_elapsed_seconds": None}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {
            "epochs_completed": int(payload.get("epochs_completed", 0)),
            "training_elapsed_seconds": payload.get("elapsed_seconds"),
        }
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {"epochs_completed": None, "training_elapsed_seconds": None}


def _base_status(configs: dict[str, Path]) -> dict[str, Any]:
    return {
        "study": "icp_formal_sdf_dimension_200epoch_v47",
        "state": "prepared",
        "sequence": [name for name, _, _ in MODELS],
        "epochs_per_model": EPOCHS,
        "seed": SEED,
        "started_at_utc": None,
        "updated_at_utc": _utc_now(),
        "finished_at_utc": None,
        "active_model": None,
        "models": {
            name: {
                "state": "pending",
                "config": _relative(configs[name]),
                "run_dir": _relative(RUN_ROOT / name / f"seed_{SEED}"),
                "epochs_completed": 0,
                "training_elapsed_seconds": None,
                "wall_elapsed_seconds": None,
                "returncode": None,
            }
            for name, _, _ in MODELS
        },
    }


def prepare() -> tuple[dict[str, Path], dict[str, Any]]:
    configs: dict[str, Path] = {}
    for name, source_config, preprocessing in MODELS:
        run_dir = RUN_ROOT / name / f"seed_{SEED}"
        if run_dir.exists():
            raise FileExistsError(
                f"isolated run directory already exists; inspect it before retrying: {run_dir}"
            )
        configs[name] = _prepare_config(name, source_config, preprocessing)
    status = _base_status(configs)
    _write_json(STATUS_PATH, status)
    return configs, status


def _run_one(name: str, config: Path, status: dict[str, Any]) -> None:
    run_dir = RUN_ROOT / name / f"seed_{SEED}"
    report_dir = REPORT_ROOT / name
    report_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = report_dir / "stdout.log"
    stderr_path = report_dir / "stderr.log"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    command = [sys.executable, str(ENTRY), "benchmark", "run", "--config", str(config)]

    started = time.perf_counter()
    model_status = status["models"][name]
    model_status.update({"state": "training", "started_at_utc": _utc_now()})
    status.update({"state": "training", "active_model": name, "updated_at_utc": _utc_now()})
    _write_json(STATUS_PATH, status)
    print(f"START {name}: {EPOCHS} epochs", flush=True)

    last_epoch: int | None = None
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
        model_status["process_id"] = process.pid
        _write_json(STATUS_PATH, status)
        while process.poll() is None:
            progress = _read_progress(run_dir)
            model_status.update(progress)
            model_status["wall_elapsed_seconds"] = time.perf_counter() - started
            status["updated_at_utc"] = _utc_now()
            _write_json(STATUS_PATH, status)
            epoch = progress["epochs_completed"]
            if epoch is not None and epoch != last_epoch:
                print(f"PROGRESS {name}: epoch {epoch}/{EPOCHS}", flush=True)
                last_epoch = epoch
            time.sleep(POLL_SECONDS)
        returncode = int(process.wait())

    progress = _read_progress(run_dir)
    model_status.update(progress)
    model_status.update(
        {
            "wall_elapsed_seconds": time.perf_counter() - started,
            "returncode": returncode,
            "finished_at_utc": _utc_now(),
        }
    )
    passed = returncode == 0 and progress["epochs_completed"] == EPOCHS
    model_status["state"] = "completed" if passed else "failed"
    status["updated_at_utc"] = _utc_now()
    _write_json(STATUS_PATH, status)
    if not passed:
        raise RuntimeError(
            f"{name} failed or stopped before {EPOCHS} epochs; inspect {stderr_path}"
        )
    print(f"DONE {name}: epoch {EPOCHS}/{EPOCHS}", flush=True)


def main() -> int:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    configs, status = prepare()
    status.update({"state": "training", "started_at_utc": _utc_now()})
    _write_json(STATUS_PATH, status)
    try:
        for name, _, _ in MODELS:
            _run_one(name, configs[name], status)
    except Exception as exc:
        status.update(
            {
                "state": "failed",
                "updated_at_utc": _utc_now(),
                "finished_at_utc": _utc_now(),
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        _write_json(STATUS_PATH, status)
        raise

    status.update(
        {
            "state": "completed",
            "active_model": None,
            "updated_at_utc": _utc_now(),
            "finished_at_utc": _utc_now(),
        }
    )
    _write_json(STATUS_PATH, status)
    print("ALL DONE: formal_sdf -> formal_dimension", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
