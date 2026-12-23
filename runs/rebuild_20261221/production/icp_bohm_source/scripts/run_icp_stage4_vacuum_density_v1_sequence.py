#!/usr/bin/env python3
"""Run the three full ICP vacuum-density benchmarks sequentially."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


CONDITIONS = ("occupancy_control", "vacuum_point", "vacuum_spatial")


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_sequence(
    *, root: Path, conditions: tuple[str, ...] = CONDITIONS, force: bool = False
) -> int:
    root = root.resolve()
    config_root = root / "configs/experimental/icp_stage4/generated_vacuum_density_v1"
    control_root = root / "runs/icp_stage4_vacuum_density_v1/sequence"
    log_root = control_root / "logs"
    status_path = control_root / "status.json"
    log_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    records: list[dict[str, Any]] = []
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(root / "src")

    unknown = sorted(set(conditions) - set(CONDITIONS))
    if unknown or not conditions:
        raise ValueError(f"conditions must be a non-empty subset of {CONDITIONS}; got={conditions}")
    for position, condition in enumerate(conditions, start=1):
        config = config_root / f"benchmark_icp_stage4_vacuum_density_v1_{condition}_unet.yaml"
        result_root = root / f"runs/icp_stage4_vacuum_density_v1/{condition}/unet"
        leaderboard = result_root / "leaderboard.csv"
        if not config.exists():
            raise FileNotFoundError(config)
        if leaderboard.exists() and not force:
            record = {
                "condition": condition,
                "position": position,
                "state": "skipped_complete",
                "leaderboard": str(leaderboard),
            }
            records.append(record)
            _write_status(
                status_path,
                {
                    "state": "running",
                    "selected_conditions": list(conditions),
                    "current_condition": condition,
                    "completed": records,
                    "started_unix": started,
                    "updated_unix": time.time(),
                },
            )
            continue
        if result_root.exists() and any(result_root.iterdir()) and not force:
            raise FileExistsError(
                f"partial result exists for {condition}; remove it or rerun with --force: {result_root}"
            )

        log_path = log_root / f"{position:02d}_{condition}.log"
        record = {
            "condition": condition,
            "position": position,
            "state": "running",
            "config": str(config),
            "log": str(log_path),
            "started_unix": time.time(),
        }
        records.append(record)
        _write_status(
            status_path,
            {
                "state": "running",
                "selected_conditions": list(conditions),
                "current_condition": condition,
                "completed": records[:-1],
                "active": record,
                "started_unix": started,
                "updated_unix": time.time(),
            },
        )
        command = [
            sys.executable,
            "-m",
            "plasma_surrogate",
            "fit",
            "--config",
            str(config),
        ]
        with log_path.open("w", encoding="utf-8") as log_handle:
            completed = subprocess.run(
                command,
                cwd=root,
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        record["finished_unix"] = time.time()
        record["elapsed_seconds"] = float(record["finished_unix"] - record["started_unix"])
        record["returncode"] = int(completed.returncode)
        record["state"] = "complete" if completed.returncode == 0 else "failed"
        if completed.returncode != 0:
            _write_status(
                status_path,
                {
                    "state": "failed",
                    "selected_conditions": list(conditions),
                    "failed_condition": condition,
                    "completed": records,
                    "started_unix": started,
                    "updated_unix": time.time(),
                },
            )
            return int(completed.returncode)

    _write_status(
        status_path,
        {
            "state": "complete",
            "selected_conditions": list(conditions),
            "current_condition": None,
            "completed": records,
            "started_unix": started,
            "finished_unix": time.time(),
            "elapsed_seconds": float(time.time() - started),
        },
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    return run_sequence(
        root=args.root,
        conditions=tuple(str(value) for value in args.conditions),
        force=bool(args.force),
    )


if __name__ == "__main__":
    raise SystemExit(main())
