"""Run the 3--6 coil SDF optimizer budget/seed audit for UNO and CNO.

The audit preserves the adopted search parameterization.  A budget multiplier
scales CMA generations (and their per-coil growth) and the number of L-BFGS
starting candidates, giving exactly 2x/4x CMA evaluations at every coil count.
Completed ``union_sdf/summary.json`` artifacts are reused on restart.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OPTIMIZER = ROOT / "experiments/icp_stage4/scripts/optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py"
PYTHON = ROOT / ".venv-torch/Scripts/python.exe"
RUN_ROOT = ROOT / "runs/icp_axisymmetric_operator_case_v1"
SELECTED = {
    "u_no": {"dimension": 823, "union_sdf": 411},
    "cno": {"dimension": 411, "union_sdf": 411},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=sorted(SELECTED), default=["u_no", "cno"])
    parser.add_argument("--multipliers", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[411, 823, 1237])
    parser.add_argument(
        "--out-root",
        type=Path,
        default=RUN_ROOT / "optimization_budget_audit",
    )
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--idle-checks", type=int, default=3)
    parser.add_argument("--max-gpu-util", type=float, default=10.0)
    parser.add_argument("--max-gpu-mem-mib", type=float, default=2200.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def gpu_state() -> tuple[float, float]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    memory, utilization = output.strip().splitlines()[0].split(",", 1)
    return float(memory), float(utilization)


def wait_idle(args: argparse.Namespace) -> None:
    consecutive = 0
    while consecutive < int(args.idle_checks):
        memory, utilization = gpu_state()
        idle = memory <= float(args.max_gpu_mem_mib) and utilization <= float(args.max_gpu_util)
        consecutive = consecutive + 1 if idle else 0
        print(
            f"[GPU GATE] idle={idle} consecutive={consecutive}/{args.idle_checks} "
            f"memory={memory:.0f}MiB utilization={utilization:.0f}%",
            flush=True,
        )
        if consecutive < int(args.idle_checks):
            time.sleep(max(5, int(args.poll_seconds)))


def command_for(model: str, multiplier: int, seed: int, out_dir: Path) -> list[str]:
    dimension = RUN_ROOT / "final/dimension" / model / f"seed_{SELECTED[model]['dimension']}"
    sdf = RUN_ROOT / "final/union_sdf" / model / f"seed_{SELECTED[model]['union_sdf']}"
    return [
        str(PYTHON),
        str(OPTIMIZER),
        "--dimension-run",
        str(dimension),
        "--sdf-run",
        str(sdf),
        "--out-dir",
        str(out_dir),
        "--representations",
        "union_sdf",
        "--coil-counts",
        "3",
        "4",
        "5",
        "6",
        "--seed",
        str(seed),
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
        "--population-size",
        "48",
        "--cma-generations",
        str(35 * multiplier),
        "--cma-restarts",
        "4",
        "--lbfgs-candidates",
        str(6 * multiplier),
        "--budget-reference-coils",
        "2",
        "--population-growth-per-coil",
        "8",
        "--generation-growth-per-coil",
        str(10 * multiplier),
        "--restart-growth-per-coil",
        "1",
        "--lbfgs-growth-per-coil",
        str(multiplier),
    ]


def write_status(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "multiplier", "seed", "status", "out_dir", "started_at", "finished_at"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    if any(value not in {2, 4} for value in args.multipliers):
        raise ValueError("--multipliers must contain only 2 and/or 4")
    out_root = args.out_root.resolve()
    jobs: list[dict[str, object]] = []
    for model in args.models:
        for multiplier in args.multipliers:
            for seed in args.seeds:
                out_dir = out_root / model / f"budget_{multiplier}x" / f"seed_{seed}"
                complete = (out_dir / "union_sdf/summary.json").exists()
                jobs.append(
                    {
                        "model": model,
                        "multiplier": multiplier,
                        "seed": seed,
                        "status": "completed" if complete else "pending",
                        "out_dir": str(out_dir),
                        "started_at": "",
                        "finished_at": "",
                    }
                )
    status_path = out_root / "status.csv"
    write_status(status_path, jobs)
    manifest = {
        "models": list(args.models),
        "multipliers": list(args.multipliers),
        "seeds": list(args.seeds),
        "coil_counts": [3, 4, 5, 6],
        "budget_definition": {
            "cma_generations": "35 * multiplier",
            "generation_growth_per_coil": "10 * multiplier",
            "population_size": 48,
            "population_growth_per_coil": 8,
            "cma_restarts": 4,
            "restart_growth_per_coil": 1,
            "lbfgs_candidates": "6 * multiplier",
            "lbfgs_growth_per_coil": "1 * multiplier",
            "lbfgs_steps_per_stage": 20,
        },
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    for row in jobs:
        if row["status"] == "completed":
            continue
        model = str(row["model"])
        multiplier = int(row["multiplier"])
        seed = int(row["seed"])
        out_dir = Path(str(row["out_dir"]))
        cmd = command_for(model, multiplier, seed, out_dir)
        if args.dry_run:
            print(subprocess.list2cmdline(cmd))
            continue
        wait_idle(args)
        row["status"] = "running"
        row["started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_status(status_path, jobs)
        env = dict(os.environ)
        try:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        except Exception:
            row["status"] = "failed"
            row["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            write_status(status_path, jobs)
            raise
        row["status"] = "completed"
        row["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_status(status_path, jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
