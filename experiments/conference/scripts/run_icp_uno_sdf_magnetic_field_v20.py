#!/usr/bin/env python3
"""Train magnetic SDF-UNO on the full electromagnetic support.

V18/v19 diagnostics established that ``plasma_only`` resolves to the physical
wafer/plasma region (128,000 cells) even when an experiment-local file alias is
present.  V20 therefore makes the electromagnetic contract explicit: scaler
fit uses all grid cells and supervised loss uses ``mask=none``.  The v19 target
is zero outside the 248,000-cell valid EM support, so the remaining 16,000 solid
cells are a well-defined zero-field boundary/background target.

No COMSOL cases or product source files are changed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.conference.scripts import run_icp_uno_sdf_magnetic_field_v19 as v19  # noqa: E402


DATASET_ROOT = ROOT / "data/derived_icp_sdf_magnetic_field_v19"
CONFIG_ROOT = ROOT / "configs/experimental/icp_stage4/generated_sdf_magnetic_field_v20"
RUN_ROOT = ROOT / "runs/icp_sdf_magnetic_field_v20"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("generate", "full"), default="generate")
    parser.add_argument("--epochs", type=int, default=4)
    return parser.parse_args()


def make_config(*, epochs: int) -> dict[str, Any]:
    cfg = v19.make_config(epochs=int(epochs))
    bench = cfg["benchmark"]
    bench["output_dir"] = (RUN_ROOT / "full").resolve().as_posix()
    bench["dataset"]["root"] = DATASET_ROOT.resolve().as_posix()
    bench["eval"]["protocol_variant"] = "icp_sdf_magnetic_field_v20_full_em_support"

    scalers = bench["preprocessing"]["scalers"]
    scalers["y_fit_policy"] = "all"
    scalers["target_transforms"][v19.TARGET]["fit_scope"] = "all"

    supervised = bench["train"]["loss"]["supervised"]
    supervised["mask"] = "none"
    bench["train"]["u_no"].pop("initial_weights_path", None)
    bench["metadata"].update(
        {
            "study": "icp_sdf_magnetic_field_v20",
            "supervision_domain": "full_grid_with_zero_target_outside_valid_em_support",
            "valid_electromagnetic_cells": 248000,
            "zero_solid_cells": 16000,
            "scaler_fit_scope": "all_train_cases_all_grid_cells",
            "loss_mask": "none",
            "diagnostic_response_to": "v18_v19_plasma_only_resolved_to_128000_cell_physical_wafer_mask",
            "warm_start": "none_clean_full_em_support_contract",
            "training_epochs_this_stage": int(epochs),
            "effective_cumulative_epochs": int(epochs),
        }
    )
    return cfg


def write_config(*, epochs: int) -> Path:
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    path = CONFIG_ROOT / "magnetic_full_em_support.yaml"
    path.write_text(
        yaml.safe_dump(make_config(epochs=max(1, int(epochs))), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (CONFIG_ROOT / "manifest.json").write_text(
        json.dumps({"full": path.as_posix()}, indent=2) + "\n", encoding="utf-8"
    )
    return path


def run_config(path: Path) -> None:
    output = RUN_ROOT / "full"
    if (output / "leaderboard.csv").is_file():
        print(f"[skip] completed run: {output}", flush=True)
        return
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite incomplete run: {output}")
    env = dict(os.environ)
    command = [
        str(ROOT / ".venv-torch/Scripts/plasma-surrogate.exe"),
        "benchmark",
        "run",
        "--config",
        str(path),
    ]
    started = time.perf_counter()
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    print(f"[complete] {output} seconds={time.perf_counter() - started:.1f}", flush=True)


def main() -> None:
    args = _args()
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"validated v19 magnetic dataset is required: {DATASET_ROOT}")
    config = write_config(epochs=max(1, int(args.epochs)))
    if args.stage == "generate":
        print(config)
        return
    run_config(config)


if __name__ == "__main__":
    main()
