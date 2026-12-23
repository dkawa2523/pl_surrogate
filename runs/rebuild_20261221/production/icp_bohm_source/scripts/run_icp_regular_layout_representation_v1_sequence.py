#!/usr/bin/env python3
"""Run dimension and union-SDF ICP U-Nets sequentially on the current data."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPRESENTATIONS = ("dimension", "union_sdf")


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def run(root: Path) -> int:
    root = root.resolve()
    config_root = root / "configs/experimental/icp_stage4/generated_regular_layout_representation_v1"
    control_root = root / "runs/icp_stage4_regular_layout_representation_v1_sequence"
    log_root = control_root / "logs"
    status_path = control_root / "status.json"
    log_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = f"{root / 'src'}{os.pathsep}{root}"
    started = time.time()
    records: list[dict[str, Any]] = []

    for position, representation in enumerate(REPRESENTATIONS, start=1):
        config = config_root / f"benchmark_icp_stage4_regular_layout_representation_v1_{representation}.yaml"
        result_root = root / f"runs/icp_stage4_regular_layout_representation_v1_{representation}"
        leaderboard = result_root / "leaderboard.csv"
        if leaderboard.exists():
            records.append(
                {
                    "representation": representation,
                    "position": position,
                    "state": "skipped_complete",
                    "leaderboard": str(leaderboard),
                }
            )
            continue
        if result_root.exists() and any(result_root.iterdir()):
            raise FileExistsError(f"partial result already exists: {result_root}")
        record: dict[str, Any] = {
            "representation": representation,
            "position": position,
            "state": "running",
            "config": str(config),
            "started_unix": time.time(),
        }
        records.append(record)
        _write_status(
            status_path,
            {
                "state": "running",
                "active": record,
                "completed": records[:-1],
                "started_unix": started,
                "updated_unix": time.time(),
            },
        )
        log_path = log_root / f"{position:02d}_{representation}.log"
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
        record.update(
            {
                "state": "complete" if completed.returncode == 0 else "failed",
                "returncode": int(completed.returncode),
                "finished_unix": time.time(),
                "elapsed_seconds": float(time.time() - float(record["started_unix"])),
                "log": str(log_path),
            }
        )
        if completed.returncode != 0:
            _write_status(
                status_path,
                {"state": "failed", "completed": records, "updated_unix": time.time()},
            )
            return int(completed.returncode)

    _write_status(
        status_path,
        {
            "state": "complete",
            "completed": records,
            "started_unix": started,
            "finished_unix": time.time(),
            "elapsed_seconds": float(time.time() - started),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(run(Path(__file__).resolve().parents[1]))
