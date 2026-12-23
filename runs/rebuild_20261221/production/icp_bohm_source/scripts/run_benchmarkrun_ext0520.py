from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT))

from scripts.generate_benchmarkrun_ext0520_configs import MODEL_ORDER
from experiments.foundation.run_frozen_task import fit_comparison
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


def run_config(path: Path, model: str, seed: int) -> float:
    cfg = read_config(path)
    if cfg.get("seed") != seed or list(cfg["models"]) != [model]:
        raise ValueError(f"Wrong model or seed in {path}")
    return fit_comparison(path, Path(cfg["run_dir"]))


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
