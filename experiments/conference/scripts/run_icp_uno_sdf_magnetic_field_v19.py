#!/usr/bin/env python3
"""Train the physical-amplitude magnetic SDF-UNO refinement experiment.

V18 showed that a uniformly weighted log-field objective can obtain a high
log-space holdout R2 while under-predicting the strong, geometry-sensitive
field around the coils.  V19 keeps the same 359 cases, split, SDF inputs, UNO
capacity, and electromagnetic support, but changes the supervised contract:

* target: physical |B| in mT, winsorized only above 5 mT in training;
* scaler: train-split z-score;
* point loss: MSE, so strong-field amplitude errors remain quadratic;
* shape loss: gradient and multiscale terms in standardized physical field.

The 5 mT ceiling suppresses rare training singularities (global maximum about
29 mT) while remaining above the maximum of all three saved evaluation cases
(3.61 mT).  No COMSOL case is added and product source code is unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.conference.scripts import run_icp_uno_sdf_magnetic_field_v18 as v18  # noqa: E402


BASE_DATASET = ROOT / "data/derived_icp_sdf_magnetic_field_v18"
DERIVED_DATASET = ROOT / "data/derived_icp_sdf_magnetic_field_v19"
CONFIG_ROOT = ROOT / "configs/experimental/icp_stage4/generated_sdf_magnetic_field_v19"
RUN_ROOT = ROOT / "runs/icp_sdf_magnetic_field_v19"
TARGET = "B_mT_clip5"
TARGET_UNITS = "mT"
CLIP_MT = 5.0


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dataset", "generate", "full", "all"), default="generate")
    parser.add_argument("--epochs", type=int, default=4)
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_dataset() -> Path:
    if not BASE_DATASET.is_dir():
        raise FileNotFoundError(f"v18 magnetic dataset is required: {BASE_DATASET}")
    if not DERIVED_DATASET.exists():
        shutil.copytree(BASE_DATASET, DERIVED_DATASET)
    rows = _read_csv(DERIVED_DATASET / "index_ignited.csv")
    stats_count = 0
    stats_sum = 0.0
    stats_sum2 = 0.0
    clipped_count = 0
    previous_manifest = json.loads(
        (DERIVED_DATASET / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    maximum_unclipped = float(previous_manifest.get("unclipped_global_max_mT", 0.0))
    for row in rows:
        path = DERIVED_DATASET / row["fields_npz"]
        with np.load(path, allow_pickle=False) as pack:
            if TARGET in pack.files and f"valid_{TARGET}" in pack.files:
                field = np.asarray(pack[TARGET], dtype=np.float32)
                valid = np.asarray(pack[f"valid_{TARGET}"], dtype=np.uint8)
                raw_max = float(np.max(field))
                clipped = int(np.count_nonzero(field >= CLIP_MT))
            else:
                log_field = np.asarray(pack[v18.TARGET], dtype=np.float32)
                valid = np.asarray(pack[f"valid_{v18.TARGET}"], dtype=np.uint8)
                raw = np.maximum(np.power(10.0, log_field) - v18.FIELD_FLOOR_MT, 0.0)
                raw_max = float(np.max(raw))
                clipped = int(np.count_nonzero(raw > CLIP_MT))
                field = np.minimum(raw, CLIP_MT).astype(np.float32)
        field = np.asarray(field, dtype=np.float32)
        field[~valid.astype(bool)] = 0.0
        np.savez_compressed(path, **{TARGET: field, f"valid_{TARGET}": valid})
        selected = field[valid.astype(bool)].astype(np.float64)
        stats_count += int(selected.size)
        stats_sum += float(selected.sum())
        stats_sum2 += float(np.square(selected).sum())
        clipped_count += clipped
        maximum_unclipped = max(maximum_unclipped, raw_max)

    mean = stats_sum / max(stats_count, 1)
    std = max(stats_sum2 / max(stats_count, 1) - mean * mean, 0.0) ** 0.5
    spec = {
        "problem": "process scalars + current SDF structure features -> physical magnetic-field amplitude",
        "outputs": [TARGET],
        "targets": {
            TARGET: {
                "source_expr": "min(sqrt(abs(Br)^2 + abs(Bz)^2) [mT], 5 mT)",
                "units": TARGET_UNITS,
                "scope": "valid_electromagnetic_field",
                "value_transform": "identity_with_upper_training_winsorization",
            }
        },
        "notes": [
            "No new COMSOL training cases were added.",
            "The evaluation fields have maxima below the 5 mT training ceiling.",
            "The trainer's legacy mask_plasma key is locally aliased to the EM support mask.",
        ],
    }
    (DERIVED_DATASET / "dataset_spec.json").write_text(
        json.dumps(spec, indent=2) + "\n", encoding="utf-8"
    )
    manifest = json.loads((DERIVED_DATASET / "dataset_manifest.json").read_text(encoding="utf-8"))
    manifest.update(
        {
            "schema": "icp_sdf_magnetic_field_v19",
            "parent_dataset": BASE_DATASET.resolve().as_posix(),
            "target": TARGET,
            "target_definition": "min(|B| [mT], 5 mT)",
            "training_clip_mT": CLIP_MT,
            "unclipped_global_max_mT": maximum_unclipped,
            "clipped_valid_cell_fraction": clipped_count / max(stats_count, 1),
            "target_statistics": {"count": stats_count, "mean": mean, "std": std},
            "new_comsol_training_cases": 0,
        }
    )
    (DERIVED_DATASET / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return DERIVED_DATASET


def make_config(*, epochs: int) -> dict[str, Any]:
    # Reuse the audited v18 control construction, but redirect every isolated
    # artifact and replace the target/loss contract below.
    original = (v18.DERIVED_DATASET, v18.CONFIG_ROOT, v18.RUN_ROOT, v18.TARGET, v18.TARGET_UNITS)
    try:
        v18.DERIVED_DATASET = DERIVED_DATASET
        v18.CONFIG_ROOT = CONFIG_ROOT
        v18.RUN_ROOT = RUN_ROOT
        v18.TARGET = TARGET
        v18.TARGET_UNITS = TARGET_UNITS
        cfg = v18.make_config(epochs=int(epochs), output_dir=RUN_ROOT / "full", stage="full")
    finally:
        v18.DERIVED_DATASET, v18.CONFIG_ROOT, v18.RUN_ROOT, v18.TARGET, v18.TARGET_UNITS = original

    bench = cfg["benchmark"]
    supervised = bench["train"]["loss"]["supervised"]
    supervised["type"] = "mse"
    supervised.pop("huber_delta", None)
    supervised["spatial"].update(
        {
            "targets": [TARGET],
            "gradient_weight": 0.10,
            "multiscale_weight": 0.10,
            "multiscale_scales": [2, 4],
            "boundary_weight": 0.0,
        }
    )
    bench["eval"]["quality_score"].update(
        {"delta": 1.0, "avgpool_lambda": 0.10, "gradient_lambda": 0.10}
    )
    bench["metadata"].update(
        {
            "study": "icp_sdf_magnetic_field_v19",
            "target": TARGET,
            "target_space": "physical_millitesla_winsorized_above_5mT_then_train_zscore",
            "training_clip_mT": CLIP_MT,
            "loss": "masked_standardized_physical_field_mse_plus_gradient_plus_multiscale",
            "diagnostic_response_to": "v18_log_objective_underfit_strong_field_and_local_structure_response",
            "warm_start": "none_incompatible_target_semantics",
        }
    )
    bench["train"]["u_no"].pop("initial_weights_path", None)
    return cfg


def write_config(*, epochs: int) -> Path:
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    path = CONFIG_ROOT / "magnetic_physical_full.yaml"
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
    if args.stage in {"dataset", "full", "all"}:
        build_dataset()
    config = write_config(epochs=max(1, int(args.epochs)))
    if args.stage in {"dataset", "generate"}:
        print(config)
        return
    run_config(config)


if __name__ == "__main__":
    main()
