"""Fit or resume one verified ICP Stage4 Core4 comparison per size and model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.foundation.run_frozen_task import fit_comparison
from experiments.icp_stage4.scripts.generate_icp_stage4_core4_benchmark_configs import (
    CORE_MODELS, DEFAULT_MODELS, DEFAULT_OUT_ROOT, DEFAULT_RUN_ROOT, INDEX, config_path,
)
from plasma_surrogate.core.config import read_config


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sizes", nargs="+", choices=tuple(INDEX), default=["smoke"])
    parser.add_argument("--models", nargs="+", choices=CORE_MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--config-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--load-profile", choices=("low", "normal"), default="low")
    parser.add_argument("--stop-on-failure", action="store_true")


def run(args: argparse.Namespace) -> int:
    if args.load_profile == "low":
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        if os.name == "nt":
            import ctypes
            kernel = ctypes.windll.kernel32
            process = ctypes.c_void_p(kernel.GetCurrentProcess())
            if not kernel.SetPriorityClass(process, 0x00004000):  # BELOW_NORMAL_PRIORITY_CLASS
                raise ctypes.WinError()

    failed = False
    for size in args.sizes:
        for model in args.models:
            config = config_path(args.config_root, size, model)
            output = args.run_root.resolve() / size / model
            try:
                cfg = read_config(config)
                if list(cfg["models"]) != [model] or cfg["dataset"]["index_csv"] != INDEX[size]:
                    raise ValueError(f"Expected {size} and {model} in {config}")
                if Path(cfg["run_dir"]) != output:
                    raise ValueError(f"run_dir does not match {output}")
                seconds = fit_comparison(config, output)
            except Exception as error:
                print(f"Failed {config}: {error}", file=sys.stderr, flush=True)
                if args.stop_on_failure:
                    return 1
                failed = True
            else:
                print(f"{size}/{model}: {seconds:.1f}s  {output / 'leaderboard.csv'}", flush=True)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    raise SystemExit(run(parser.parse_args()))
