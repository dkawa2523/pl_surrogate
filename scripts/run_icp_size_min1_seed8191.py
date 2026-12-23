"""Run seed-8191 Dimension 1x and SDF 8x searches with coil sides >= 1.0."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from run_icp_sdf_8x_search import _wait_for_gpu


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-torch" / "Scripts" / "python.exe"
OPTIMIZER = (
    ROOT
    / "experiments"
    / "icp_stage4"
    / "scripts"
    / "optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py"
)
RUNS = ROOT / "runs" / "icp_axisymmetric_operator_case_v1"
OUT = RUNS / "optimization_size_min1_uno_train1237_optseed8191"
STATUS = OUT / "runner_status.json"


def _now() -> str:
    return datetime.now().astimezone().isoformat()


def _base(representation: str) -> list[str]:
    return [
        str(PYTHON),
        str(OPTIMIZER),
        "--dimension-run",
        str(RUNS / "final" / "dimension" / "u_no" / "seed_1237"),
        "--sdf-run",
        str(RUNS / "final" / "union_sdf" / "u_no" / "seed_1237"),
        "--out-dir",
        str(OUT),
        "--representations",
        representation,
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
        "--population-size",
        "16",
        "--cma-restarts",
        "4",
        "--lbfgs-steps-per-stage",
        "20",
        "--min-edge-gap-size-fraction",
        "0.5",
        "--coil-size-min",
        "1.0",
        "--seed",
        "8191",
    ]


def _command(representation: str) -> list[str]:
    command = _base(representation)
    if representation == "dimension":
        command.extend(
            [
                "--sobol-candidates",
                "128",
                "--cma-generations",
                "20",
                "--lbfgs-candidates",
                "6",
                "--trust-fraction",
                "0",
            ]
        )
    else:
        command.extend(
            [
                "--sobol-candidates",
                "1024",
                "--cma-generations",
                "160",
                "--lbfgs-candidates",
                "24",
                "--trust-fraction",
                "0.25",
                "--enable-size-slope",
            ]
        )
    return command


def _write(status: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    status: dict = {
        "state": "waiting_gpu",
        "started": _now(),
        "seed": 8191,
        "coil_size_bounds": [1.0, 1.44492],
        "representations": {},
    }
    _write(status)
    _wait_for_gpu(60, 3)
    for representation in ("dimension", "union_sdf"):
        command = _command(representation)
        status["state"] = "running"
        status["representations"][representation] = {
            "state": "running",
            "started": _now(),
            "command": command,
        }
        _write(status)
        stdout_path = OUT / f"{representation}.stdout.log"
        stderr_path = OUT / f"{representation}.stderr.log"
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
        status["representations"][representation].update(
            {
                "state": "complete" if result.returncode == 0 else "failed",
                "completed": _now(),
                "returncode": result.returncode,
            }
        )
        _write(status)
        if result.returncode:
            status["state"] = "failed"
            status["completed"] = _now()
            _write(status)
            return int(result.returncode)
    status["state"] = "complete"
    status["completed"] = _now()
    _write(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
