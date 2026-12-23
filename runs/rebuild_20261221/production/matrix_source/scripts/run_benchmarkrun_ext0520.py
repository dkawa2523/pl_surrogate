from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))


sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.generate_benchmarkrun_ext0520_configs import MODEL_ORDER
from experiments.foundation.run_frozen_task import digest, run_frozen_task, verify_snapshot
from plasma_surrogate.core.config import read_config


def _limit_host_threads() -> None:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "1")
    try:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _set_below_normal_priority() -> None:
    if os.name != "nt":
        return
    try:
        import ctypes

        below_normal = 0x00004000
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, below_normal)
    except Exception:
        pass


def execution_seconds(run: Path, *, config: Path | None = None) -> float:
    """Count only a completed fit whose frozen record belongs to this result."""
    record = run.parent / ".records" / run.name / "execution.json"
    saved = json.loads(record.read_text(encoding="utf-8"))
    if (saved["status"] != "succeeded" or saved["subprocess_exit_code"] != 0
            or Path(saved["run_dir"]).resolve() != run.resolve()):
        raise ValueError(f"Different or failed run in {run}, use a fresh output")
    if config is not None:
        verify_snapshot(saved)
        if (saved["saved_files_sha256"]["config.original.yaml"] != digest(config)
                or Path(saved["original_config"]) != config.resolve()):
            raise ValueError(f"Different configuration in {run}, use a fresh output")
    seconds = float(saved["elapsed_seconds"])
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid elapsed_seconds in {record}")
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "succeeded" or not (run / "leaderboard.csv").is_file():
        raise ValueError(f"Incomplete evaluation in {run}")
    return seconds


def run_config(path: Path, model: str, seed: int) -> float:
    cfg = read_config(path)
    if cfg.get("seed") != seed or list(cfg["models"]) != [model]:
        raise ValueError(f"Wrong model or seed in {path}")
    run = Path(cfg["run_dir"])
    capture = run.parent / ".records" / run.name
    if not (capture / "execution.json").is_file():
        run_frozen_task("fit", path, capture, run_dir=run)
    return execution_seconds(run, config=path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one frozen GEC fit at a time")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--config-root", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[27, 54, 78])
    parser.add_argument("--seeds", nargs="+", type=int, default=[411, 412, 413])
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=MODEL_ORDER)
    parser.add_argument("--load-profile", choices=("low", "normal"), default="low")
    parser.add_argument("--stop-on-failure", action="store_true")
    args = parser.parse_args()
    if args.load_profile == "low":
        _limit_host_threads()
        _set_below_normal_priority()
    config_root = args.config_root or args.run_root / "configs"
    failed = False
    for size in args.sizes:
        for model in args.models:
            for seed in args.seeds:
                path = config_root / f"seed_{seed}" / f"n{size}" / f"{model}.yaml"
                start = time.monotonic()
                print(f"Running {path}", flush=True)
                try:
                    run_config(path, model, seed)
                except Exception:
                    traceback.print_exc()
                    failed = True
                    if args.stop_on_failure:
                        return 1
                else:
                    print(f"Verified {path} in {time.monotonic() - start:.1f}s", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
