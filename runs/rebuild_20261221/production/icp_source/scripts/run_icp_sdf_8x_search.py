"""Run the 8x-budget SDF-UNO Bohm optimization for three optimizer seeds."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import subprocess
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-torch" / "Scripts" / "python.exe"
OPTIMIZER = (
    ROOT
    / "experiments"
    / "icp_stage4"
    / "scripts"
    / "optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py"
)
RUNS_ROOT = ROOT / "runs" / "icp_axisymmetric_operator_case_v1"
DIMENSION_RUN = RUNS_ROOT / "final" / "dimension" / "u_no" / "seed_1237"
SDF_RUN = RUNS_ROOT / "final" / "union_sdf" / "u_no" / "seed_1237"
SEEDS = (2027, 4099, 8191)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-gpu-gate", action="store_true")
    parser.add_argument("--gate-interval", type=int, default=60)
    parser.add_argument("--gate-consecutive", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    return parser.parse_args()


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat()


def _gpu_state() -> tuple[float, float]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    first = result.stdout.strip().splitlines()[0]
    utilization, memory = (float(value.strip()) for value in first.split(",")[:2])
    return utilization, memory


def _known_gpu_job_running() -> bool:
    command = (
        "Get-CimInstance Win32_Process | "
        "Where-Object { $_.Name -match 'python|cuda' -and "
        "$_.CommandLine -match 'train|optimize_bohm|benchmark' } | "
        "Select-Object -ExpandProperty ProcessId"
    )
    result = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command],
        check=False,
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip())


def _wait_for_gpu(interval: int, consecutive: int) -> None:
    passed = 0
    while passed < consecutive:
        utilization, memory = _gpu_state()
        known_job = _known_gpu_job_running()
        idle = utilization <= 10.0 and memory <= 2200.0 and not known_job
        passed = passed + 1 if idle else 0
        print(
            f"[{_timestamp()}] GPU gate: util={utilization:.0f}% "
            f"memory={memory:.0f} MiB known_job={known_job} "
            f"idle_streak={passed}/{consecutive}",
            flush=True,
        )
        if passed < consecutive:
            time.sleep(max(1, int(interval)))


def _out(seed: int) -> Path:
    return RUNS_ROOT / f"optimization_sdf8x_uno_train1237_optseed{seed}_halfsize_gap"


def _command(seed: int, out_dir: Path) -> list[str]:
    return [
        str(PYTHON),
        str(OPTIMIZER),
        "--dimension-run",
        str(DIMENSION_RUN),
        "--sdf-run",
        str(SDF_RUN),
        "--out-dir",
        str(out_dir),
        "--representations",
        "union_sdf",
        "--coil-counts",
        "2",
        "3",
        "4",
        "5",
        "6",
        "--wafer-layers",
        "10",
        "--radial-min",
        "0",
        "--radial-max",
        "20",
        "--radial-bins",
        "200",
        "--radial-binning",
        "uniform_radius",
        "--density-threshold",
        "1e17",
        "--search-strategy",
        "sobol_bipop",
        "--sobol-candidates",
        "1024",
        "--population-size",
        "16",
        "--cma-generations",
        "160",
        "--cma-restarts",
        "4",
        "--lbfgs-candidates",
        "24",
        "--lbfgs-steps-per-stage",
        "20",
        "--trust-fraction",
        "0.25",
        "--min-edge-gap-size-fraction",
        "0.5",
        "--enable-size-slope",
        "--seed",
        str(seed),
    ]


def main() -> int:
    args = _args()
    status_path = RUNS_ROOT / "optimization_sdf8x_status.json"
    status: dict[str, object] = {
        "started": _timestamp(),
        "state": "running",
        "budget": {
            "global_multiplier": 8,
            "sobol_candidates_per_coil_count": 1024,
            "population_size": 16,
            "cma_generations": 160,
            "cma_restarts": 4,
            "cma_evaluations_per_coil_count": 10240,
            "lbfgs_candidates_per_coil_count": 24,
        },
        "seeds": {},
    }
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    for seed in args.seeds:
        out_dir = _out(int(seed))
        summary = out_dir / "union_sdf" / "summary.json"
        if summary.exists():
            status["seeds"][str(seed)] = {
                "state": "reused",
                "completed": _timestamp(),
                "out_dir": str(out_dir),
            }
            status_path.write_text(
                json.dumps(status, indent=2) + "\n", encoding="utf-8"
            )
            continue
        if not args.skip_gpu_gate:
            _wait_for_gpu(args.gate_interval, args.gate_consecutive)
        out_dir.mkdir(parents=True, exist_ok=True)
        stdout_path = out_dir.with_suffix(".stdout.log")
        stderr_path = out_dir.with_suffix(".stderr.log")
        command = _command(int(seed), out_dir)
        status["seeds"][str(seed)] = {
            "state": "running",
            "started": _timestamp(),
            "out_dir": str(out_dir),
            "command": command,
        }
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
            "w", encoding="utf-8"
        ) as stderr:
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        status["seeds"][str(seed)].update(
            {
                "state": "complete" if result.returncode == 0 else "failed",
                "completed": _timestamp(),
                "returncode": int(result.returncode),
                "stdout": str(stdout_path),
                "stderr": str(stderr_path),
            }
        )
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        if result.returncode != 0:
            status["state"] = "failed"
            status["completed"] = _timestamp()
            status_path.write_text(
                json.dumps(status, indent=2) + "\n", encoding="utf-8"
            )
            return int(result.returncode)
    status["state"] = "complete"
    status["completed"] = _timestamp()
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
