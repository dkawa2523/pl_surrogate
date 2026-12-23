#!/usr/bin/env python
"""Prepare and run monitored 10-epoch performance probes for the v47 study."""

from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.wintypes
import json
import math
import os
import statistics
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
RUN_ROOT = ROOT / "runs/icp_uno_epoch500_four_model_v47/performance_probe10"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/icp_uno_epoch500_four_model_v47/performance_probe10"
CONFIG_ROOT = HERE / "configs/generated/performance_probe10"
ENTRY = HERE / "performance_probe_entry.py"
EPOCHS = 10
SAMPLE_SECONDS = 2.0

FORMAL_CONFIG_ROOT = ROOT / "configs/experimental/icp_stage4/conference_continuity_v45/final"
ABC_CONFIG = ROOT / "experiments/icp_stage4/uno_structure_em_v46/configs/final/ABC_adaptive_mix/seed_1237.yaml"

MODELS: dict[str, dict[str, Any]] = {
    "formal_sdf": {
        "config": FORMAL_CONFIG_ROOT / "conference_sdf/seed_1237.yaml",
        "preprocessing": ROOT / "runs/icp_conference_continuity_v45/final/conference_sdf/seed_1237/preprocessing",
        "kind": "formal",
        "runtime_proxy": False,
    },
    "formal_dimension": {
        "config": FORMAL_CONFIG_ROOT / "conference_dimension/seed_1237.yaml",
        "preprocessing": ROOT / "runs/icp_conference_continuity_v45/final/conference_dimension/seed_1237/preprocessing",
        "kind": "formal",
        "runtime_proxy": False,
    },
    "abc_sdf": {
        "config": ABC_CONFIG,
        "preprocessing": ROOT / "runs/icp_uno_structure_em_v46/final/ABC_adaptive_mix/seed_1237/preprocessing",
        "kind": "abc",
        "runtime_proxy": False,
    },
    "abc_dimension_p_runtime_proxy": {
        "config": ABC_CONFIG,
        "preprocessing": ROOT / "runs/icp_uno_structure_em_v46/final/ABC_adaptive_mix/seed_1237/preprocessing",
        "kind": "abc",
        "runtime_proxy": True,
    },
}

SAMPLE_FIELDS = (
    "timestamp_utc",
    "wall_seconds",
    "gpu_util_pct",
    "gpu_memory_util_pct",
    "vram_used_mib",
    "vram_total_mib",
    "power_w",
    "pstate",
    "cpu_busy_pct",
    "cpu_idle_wait_proxy_pct",
    "process_cpu_total_capacity_pct",
    "epoch_completed",
    "training_elapsed_seconds",
)


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid YAML mapping: {path}")
    return payload


def _prepare_one(name: str, spec: dict[str, Any]) -> Path:
    payload = deepcopy(_load_yaml(Path(spec["config"])))
    benchmark = payload.get("benchmark", payload)
    run_dir = RUN_ROOT / name / "seed_1237"
    benchmark["output_dir"] = _relative(run_dir)
    benchmark["seed"] = 1237
    train = benchmark["train"]["u_no"]
    train["epochs"] = EPOCHS
    train["batch_size_cases"] = 16
    metadata = benchmark.setdefault("metadata", {})
    metadata.update(
        {
            "study": "icp_uno_epoch500_four_model_v47_performance_probe10",
            "performance_probe_model": name,
            "performance_probe_epochs": EPOCHS,
            "performance_probe_kind": spec["kind"],
            "performance_probe_runtime_only": True,
            "performance_probe_runtime_proxy": bool(spec["runtime_proxy"]),
            "performance_probe_source_preprocessing": _relative(Path(spec["preprocessing"])),
        }
    )
    if bool(spec["runtime_proxy"]):
        metadata.update(
            {
                "scientific_accuracy_valid": False,
                "runtime_proxy_for": "abc_dimension_p_500",
                "runtime_proxy_basis": "same ABC backbone, 14 spatial channels, heads, optimizer, batch and grid",
            }
        )
    if "benchmark" in payload:
        payload["benchmark"] = benchmark
        payload["runtime"] = deepcopy(benchmark.get("runtime", payload.get("runtime", {})))
    else:
        payload = {"benchmark": benchmark}
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    path = CONFIG_ROOT / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def prepare(selected: list[str]) -> dict[str, Path]:
    generated: dict[str, Path] = {}
    for name in selected:
        spec = MODELS[name]
        for key in ("config", "preprocessing"):
            path = Path(spec[key])
            if not path.exists():
                raise FileNotFoundError(path)
        generated[name] = _prepare_one(name, spec)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "epochs": EPOCHS,
        "sample_seconds": SAMPLE_SECONDS,
        "models": {
            name: {
                "config": _relative(path),
                "run": _relative(RUN_ROOT / name / "seed_1237"),
                "runtime_proxy": bool(MODELS[name]["runtime_proxy"]),
            }
            for name, path in generated.items()
        },
    }
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    (CONFIG_ROOT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return generated


class CpuSampler:
    """Windows CPU load and child-process CPU share without extra packages."""

    def __init__(self) -> None:
        self.cores = int(os.cpu_count() or 1)
        self._last_system: tuple[int, int] | None = None
        self._last_process: tuple[float, float] | None = None

    @staticmethod
    def _filetime_value(value: Any) -> int:
        return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)

    def _system_times(self) -> tuple[int, int]:
        if os.name != "nt":
            return (0, 0)
        filetime = ctypes.wintypes.FILETIME
        idle, kernel, user = filetime(), filetime(), filetime()
        if not ctypes.windll.kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        ):
            raise ctypes.WinError()
        idle_value = self._filetime_value(idle)
        total_value = self._filetime_value(kernel) + self._filetime_value(user)
        return idle_value, total_value

    def sample(self, process: subprocess.Popen[Any], now: float) -> tuple[float | None, float | None, float | None]:
        busy: float | None = None
        idle_pct: float | None = None
        current_system = self._system_times()
        if self._last_system is not None and current_system[1] > self._last_system[1]:
            idle_delta = current_system[0] - self._last_system[0]
            total_delta = current_system[1] - self._last_system[1]
            idle_pct = max(0.0, min(100.0, 100.0 * idle_delta / total_delta))
            busy = 100.0 - idle_pct
        self._last_system = current_system

        process_pct: float | None = None
        if os.name == "nt" and getattr(process, "_handle", None) is not None:
            filetime = ctypes.wintypes.FILETIME
            creation, exit_time, kernel, user = filetime(), filetime(), filetime(), filetime()
            ok = ctypes.windll.kernel32.GetProcessTimes(
                int(process._handle),
                ctypes.byref(creation),
                ctypes.byref(exit_time),
                ctypes.byref(kernel),
                ctypes.byref(user),
            )
            if ok:
                cpu_seconds = (self._filetime_value(kernel) + self._filetime_value(user)) / 10_000_000.0
                if self._last_process is not None and now > self._last_process[0]:
                    process_pct = 100.0 * (cpu_seconds - self._last_process[1]) / (
                        (now - self._last_process[0]) * self.cores
                    )
                self._last_process = (now, cpu_seconds)
        return busy, idle_pct, process_pct


def _gpu_sample() -> dict[str, Any]:
    command = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,pstate",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    values = [value.strip() for value in result.stdout.strip().splitlines()[0].split(",")]
    return {
        "gpu_util_pct": float(values[0]),
        "gpu_memory_util_pct": float(values[1]),
        "vram_used_mib": float(values[2]),
        "vram_total_mib": float(values[3]),
        "power_w": float(values[4]),
        "pstate": values[5],
    }


def _read_progress(path: Path) -> tuple[int | None, float | None]:
    if not path.is_file():
        return None, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return int(payload.get("epochs_completed")), float(payload.get("elapsed_seconds"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None, None


def _numeric(values: list[dict[str, Any]], key: str) -> list[float]:
    return [float(row[key]) for row in values if row.get(key) not in (None, "") and math.isfinite(float(row[key]))]


def _quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * probability
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return float(ordered[lower])
    return float(ordered[lower] * (upper - index) + ordered[upper] * (index - lower))


def _aggregate(name: str, samples: list[dict[str, Any]], boundaries: list[dict[str, Any]], total_wall: float, returncode: int, run_dir: Path) -> dict[str, Any]:
    progress_path = run_dir / "models/u_no/eval_protocol/interp/train/scalars/progress_latest.json"
    epochs_completed, training_elapsed = _read_progress(progress_path)
    epoch_deltas = [
        float(boundaries[index]["wall_seconds"] - boundaries[index - 1]["wall_seconds"])
        for index in range(1, len(boundaries))
        if boundaries[index]["epoch_completed"] == boundaries[index - 1]["epoch_completed"] + 1
    ]
    steady = epoch_deltas[1:] if len(epoch_deltas) > 2 else epoch_deltas
    seconds_per_epoch = (
        float(training_elapsed) / int(epochs_completed)
        if training_elapsed is not None and epochs_completed
        else (statistics.mean(steady) if steady else None)
    )
    gpu = _numeric(samples, "gpu_util_pct")
    vram = _numeric(samples, "vram_used_mib")
    power = _numeric(samples, "power_w")
    cpu_busy = _numeric(samples, "cpu_busy_pct")
    cpu_idle = _numeric(samples, "cpu_idle_wait_proxy_pct")
    process_cpu = _numeric(samples, "process_cpu_total_capacity_pct")
    return {
        "model": name,
        "status": "pass" if returncode == 0 and epochs_completed == EPOCHS else "fail",
        "returncode": returncode,
        "runtime_proxy": bool(MODELS[name]["runtime_proxy"]),
        "scientific_accuracy_valid": not bool(MODELS[name]["runtime_proxy"]),
        "epochs_requested": EPOCHS,
        "epochs_completed": epochs_completed,
        "total_wall_seconds": total_wall,
        "training_elapsed_seconds": training_elapsed,
        "seconds_per_epoch_training": seconds_per_epoch,
        "median_epoch_boundary_seconds_excluding_first_delta": statistics.median(steady) if steady else None,
        "estimated_500_training_hours": seconds_per_epoch * 500.0 / 3600.0 if seconds_per_epoch else None,
        "estimated_500_wall_hours_linear": total_wall * 50.0 / 3600.0,
        "gpu_util_mean_pct": statistics.mean(gpu) if gpu else None,
        "gpu_util_p50_pct": _quantile(gpu, 0.50),
        "gpu_util_p90_pct": _quantile(gpu, 0.90),
        "gpu_util_max_pct": max(gpu) if gpu else None,
        "gpu_active_ge50_fraction": sum(value >= 50.0 for value in gpu) / len(gpu) if gpu else None,
        "vram_used_mean_mib": statistics.mean(vram) if vram else None,
        "vram_used_max_mib": max(vram) if vram else None,
        "power_mean_w": statistics.mean(power) if power else None,
        "power_p90_w": _quantile(power, 0.90),
        "cpu_busy_mean_pct": statistics.mean(cpu_busy) if cpu_busy else None,
        "cpu_idle_wait_proxy_mean_pct": statistics.mean(cpu_idle) if cpu_idle else None,
        "process_cpu_total_capacity_mean_pct": statistics.mean(process_cpu) if process_cpu else None,
        "sample_count": len(samples),
        "epoch_boundaries": boundaries,
    }


def run_one(name: str, config: Path) -> dict[str, Any]:
    run_dir = RUN_ROOT / name / "seed_1237"
    report_dir = REPORT_ROOT / name
    report_dir.mkdir(parents=True, exist_ok=True)
    if (report_dir / "summary.json").is_file():
        previous = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
        if previous.get("status") == "pass":
            print(f"SKIP {name}: existing passing probe", flush=True)
            return previous
    if (run_dir / "leaderboard.csv").is_file():
        raise FileExistsError(f"run exists without accepted probe summary: {run_dir}")

    stdout_path = report_dir / "stdout.log"
    stderr_path = report_dir / "stderr.log"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    command = [sys.executable, str(ENTRY), "benchmark", "run", "--config", str(config)]
    print(f"START {name} epochs={EPOCHS}", flush=True)
    start = time.perf_counter()
    samples: list[dict[str, Any]] = []
    boundaries: list[dict[str, Any]] = []
    last_epoch: int | None = None
    progress_path = run_dir / "models/u_no/eval_protocol/interp/train/scalars/progress_latest.json"
    cpu_sampler = CpuSampler()
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
        while process.poll() is None:
            now = time.perf_counter()
            wall = now - start
            try:
                gpu = _gpu_sample()
            except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                gpu = {
                    "gpu_util_pct": None,
                    "gpu_memory_util_pct": None,
                    "vram_used_mib": None,
                    "vram_total_mib": None,
                    "power_w": None,
                    "pstate": None,
                }
            cpu_busy, cpu_idle, process_cpu = cpu_sampler.sample(process, now)
            epoch, training_elapsed = _read_progress(progress_path)
            row = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "wall_seconds": wall,
                **gpu,
                "cpu_busy_pct": cpu_busy,
                "cpu_idle_wait_proxy_pct": cpu_idle,
                "process_cpu_total_capacity_pct": process_cpu,
                "epoch_completed": epoch,
                "training_elapsed_seconds": training_elapsed,
            }
            samples.append(row)
            if epoch is not None and epoch != last_epoch:
                boundary = {
                    "epoch_completed": epoch,
                    "wall_seconds": wall,
                    "training_elapsed_seconds": training_elapsed,
                }
                boundaries.append(boundary)
                last_epoch = epoch
                print(
                    f"PROGRESS {name} epoch={epoch}/{EPOCHS} wall_min={wall / 60.0:.2f} "
                    f"gpu={gpu.get('gpu_util_pct')}% vram={gpu.get('vram_used_mib')}MiB",
                    flush=True,
                )
            time.sleep(SAMPLE_SECONDS)
        returncode = int(process.wait())
    total_wall = time.perf_counter() - start

    with (report_dir / "resource_samples.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SAMPLE_FIELDS)
        writer.writeheader()
        writer.writerows(samples)
    summary = _aggregate(name, samples, boundaries, total_wall, returncode, run_dir)
    (report_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"DONE {name} status={summary['status']} wall_min={total_wall / 60.0:.2f} "
        f"gpu_mean={summary['gpu_util_mean_pct']}",
        flush=True,
    )
    if summary["status"] != "pass":
        raise RuntimeError(f"performance probe failed for {name}; inspect {stderr_path}")
    return summary


def _write_combined(summaries: list[dict[str, Any]]) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    estimated = [float(item["estimated_500_training_hours"]) for item in summaries]
    combined = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if all(item["status"] == "pass" for item in summaries) else "fail",
        "probe_epochs": EPOCHS,
        "models": summaries,
        "estimated_500_epoch_sequential_training_hours": sum(estimated),
        "estimated_500_epoch_sequential_training_days": sum(estimated) / 24.0,
        "limitations": [
            "ABC-Dimension-P is not implemented; its timing is an architecture-matched ABC-SDF runtime proxy and carries no accuracy evidence.",
            "Windows exposes CPU idle here as a wait proxy; it is not a kernel I/O-wait counter.",
            "The 10-epoch estimate excludes the future 25-epoch resume-checkpoint overhead and post-training evaluation/optimization.",
        ],
    }
    (REPORT_ROOT / "combined_summary.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    columns = [
        "model",
        "runtime_proxy",
        "epochs_completed",
        "seconds_per_epoch_training",
        "estimated_500_training_hours",
        "gpu_util_mean_pct",
        "gpu_util_p90_pct",
        "vram_used_max_mib",
        "power_mean_w",
        "cpu_busy_mean_pct",
        "cpu_idle_wait_proxy_mean_pct",
        "process_cpu_total_capacity_mean_pct",
    ]
    with (REPORT_ROOT / "model_performance_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "run", "all"), default="all")
    parser.add_argument("--models", nargs="*", choices=tuple(MODELS), default=list(MODELS))
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.models))
    generated = prepare(selected)
    print(json.dumps({name: _relative(path) for name, path in generated.items()}, indent=2), flush=True)
    if args.stage == "prepare":
        return 0
    summaries = [run_one(name, generated[name]) for name in selected]
    _write_combined(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
