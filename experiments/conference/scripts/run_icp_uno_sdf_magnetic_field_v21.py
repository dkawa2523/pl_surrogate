#!/usr/bin/env python3
"""Fine-tune SDF-UNO with a magnetic-energy target on the full EM domain.

The preceding direct-|B| experiments were dominated by the many weak-field
pixels.  This isolated experiment changes the supervised quantity to |B|^2,
which is proportional to magnetic energy density.  Squared-amplitude MSE
therefore assigns the scarce coil-near field enough influence without adding
new COMSOL cases or changing product loss code.  Predictions are converted
back to |B| by ``sqrt(max(prediction, 0))`` for physical evaluation.

The output group is explicitly a magnetic-energy spatial-refinement head and
the loss remains on the full electromagnetic support, not the ni/plasma mask.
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

from experiments.conference.scripts import run_icp_uno_sdf_magnetic_field_v20 as v20  # noqa: E402
from experiments.conference.scripts import run_icp_uno_sdf_magnetic_field_v19 as v19  # noqa: E402


BASE_DATASET = ROOT / "data/derived_icp_sdf_magnetic_field_v19"
DERIVED_DATASET = ROOT / "data/derived_icp_sdf_magnetic_field_v21"
CONFIG_ROOT = ROOT / "configs/experimental/icp_stage4/generated_sdf_magnetic_field_v21"
RUN_ROOT = ROOT / "runs/icp_sdf_magnetic_field_v21"
INITIAL_WEIGHTS = (
    ROOT
    / "runs/icp_sdf_magnetic_field_v20/full/models/u_no/eval_protocol/structure_holdout/checkpoints/weights.npz"
)
TARGET = "B2_mT2_clip25"
TARGET_UNITS = "mT^2"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dataset", "generate", "full", "all"), default="generate")
    parser.add_argument("--epochs", type=int, default=8)
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_dataset() -> Path:
    complete = DERIVED_DATASET / "dataset_manifest.json"
    if complete.is_file():
        print(f"[skip] magnetic-energy dataset already complete: {DERIVED_DATASET}", flush=True)
        return DERIVED_DATASET
    if DERIVED_DATASET.exists() and any(DERIVED_DATASET.iterdir()):
        raise FileExistsError(f"refusing to overwrite incomplete dataset: {DERIVED_DATASET}")
    if not BASE_DATASET.is_dir():
        raise FileNotFoundError(f"validated physical-field dataset is required: {BASE_DATASET}")

    shutil.copytree(BASE_DATASET, DERIVED_DATASET)
    rows = _read_csv(DERIVED_DATASET / "index_ignited.csv")
    count = 0
    value_sum = 0.0
    value_sum2 = 0.0
    maximum = 0.0
    for index, row in enumerate(rows, start=1):
        path = DERIVED_DATASET / row["fields_npz"]
        with np.load(path, allow_pickle=False) as pack:
            field = np.asarray(pack[v19.TARGET], dtype=np.float32)
            valid = np.asarray(pack[f"valid_{v19.TARGET}"], dtype=np.uint8)
        energy_proxy = np.square(field, dtype=np.float32)
        energy_proxy[~valid.astype(bool)] = 0.0
        np.savez_compressed(path, **{TARGET: energy_proxy, f"valid_{TARGET}": valid})
        selected = energy_proxy[valid.astype(bool)].astype(np.float64)
        count += int(selected.size)
        value_sum += float(selected.sum())
        value_sum2 += float(np.square(selected).sum())
        maximum = max(maximum, float(selected.max()))
        if index % 48 == 0 or index == len(rows):
            print(f"[dataset] prepared {index}/{len(rows)} cases", flush=True)

    mean = value_sum / max(count, 1)
    variance = max(value_sum2 / max(count, 1) - mean * mean, 0.0)
    manifest = json.loads(complete.read_text(encoding="utf-8"))
    manifest.update(
        {
            "schema": "icp_sdf_magnetic_field_v21",
            "parent_dataset": BASE_DATASET.resolve().as_posix(),
            "target": TARGET,
            "target_definition": "min(|B| [mT], 5 mT)^2; proportional to magnetic energy density",
            "prediction_inverse": "sqrt(max(predicted B2_mT2_clip25, 0))",
            "target_statistics": {
                "count": count,
                "min": 0.0,
                "max": maximum,
                "mean": mean,
                "std": float(np.sqrt(variance)),
            },
            "supervision_domain": "full_grid_with_zero_target_outside_valid_em_support",
            "new_comsol_training_cases": 0,
        }
    )
    complete.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (DERIVED_DATASET / "dataset_spec.json").write_text(
        json.dumps(
            {
                "problem": "process scalars + current SDF structure features -> magnetic energy proxy",
                "outputs": [TARGET],
                "targets": {
                    TARGET: {
                        "source_expr": "min(sqrt(abs(Br)^2 + abs(Bz)^2) [mT], 5 mT)^2",
                        "units": TARGET_UNITS,
                        "scope": "valid_electromagnetic_field",
                        "value_transform": "physical magnetic-energy proxy",
                    }
                },
                "notes": [
                    "No new COMSOL training cases were added.",
                    "Squared amplitude is proportional to magnetic energy density and prevents weak-field pixel count from hiding coil-near errors.",
                    "Evaluation returns to |B| in mT with sqrt(max(prediction, 0)).",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return DERIVED_DATASET


def make_config(*, epochs: int) -> dict[str, Any]:
    cfg = v20.make_config(epochs=int(epochs))
    bench = cfg["benchmark"]
    bench["output_dir"] = (RUN_ROOT / "full").resolve().as_posix()
    bench["dataset"]["root"] = DERIVED_DATASET.resolve().as_posix()
    bench["dataset"]["targets"] = [
        {
            "id": TARGET,
            "source_key": TARGET,
            "value_transform": "identity",
            "units": TARGET_UNITS,
            "dtype": "float32",
        }
    ]
    bench["eval"].update(
        {
            "target_vars_for_score": [TARGET],
            "protocol_variant": "icp_sdf_magnetic_field_v21_energy_weighted_full_em",
        }
    )
    bench["preprocessing"]["scalers"]["target_transforms"] = {
        TARGET: {
            "value_transform": "identity",
            "scaler": "zscore",
            "fit_scope": "all",
            "clip": {"mode": "none"},
        }
    }

    family = bench["train"]["u_no"]
    family["epochs"] = int(epochs)
    family["lr"] = 1.0e-4
    family["optimizer"].update({"lr": 1.0e-4, "warmup_epochs": 1})
    family["target_vars"] = [TARGET]
    family["initial_weights_path"] = INITIAL_WEIGHTS.resolve().as_posix()
    family["selection"]["warmup_epochs"] = 1
    family["selection"]["spatial"].update(
        {"gradient_weight": 0.20, "gradient_normalization": "target_rms"}
    )
    family["model_cfg"]["output_heads"] = {
        "mode": "custom_groups",
        "groups": {"magnetic_energy": {"targets": [TARGET]}},
        "group_options": {"magnetic_energy": {"head": "spatial_refine"}},
        "strict": True,
    }

    supervised = bench["train"]["loss"]["supervised"]
    supervised.update(
        {
            "type": "mse",
            "mask": "none",
            "normalization": "sample_mean",
            "target_weights": {TARGET: 1.0},
            "spatial": {
                "targets": [TARGET],
                "gradient_weight": 0.20,
                "gradient_normalization": "target_rms",
                "gradient_epsilon": 0.05,
                "multiscale_weight": 0.10,
                "multiscale_scales": [2, 4],
                "boundary_weight": 0.0,
            },
        }
    )
    multitask = {"weighting": "fixed", "fixed_weights_by_var": {TARGET: 1.0}}
    bench["train"]["loss"]["multitask"] = dict(multitask)
    bench["train"]["multitask"] = dict(multitask)
    bench["metadata"].update(
        {
            "study": "icp_sdf_magnetic_field_v21",
            "target": TARGET,
            "target_space": "squared physical magnetic amplitude in mT^2",
            "physics_interpretation": "target is proportional to magnetic energy density B^2/(2 mu0)",
            "prediction_inverse": "sqrt(max(prediction, 0))",
            "supervision_domain": "full_grid_with_zero_target_outside_valid_em_support",
            "loss": "standardized magnetic-energy MSE plus gradient and multiscale",
            "output_head": "dedicated magnetic_energy spatial_refine head",
            "warm_start": INITIAL_WEIGHTS.resolve().as_posix(),
            "training_epochs_this_stage": int(epochs),
            "diagnostic_response_to": "direct-B MSE was dominated by weak-field pixels and suppressed coil-near amplitude",
        }
    )
    return cfg


def write_config(*, epochs: int) -> Path:
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    path = CONFIG_ROOT / "magnetic_energy_full_em.yaml"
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
    if not INITIAL_WEIGHTS.is_file():
        raise FileNotFoundError(f"validated v20 initial weights are required: {INITIAL_WEIGHTS}")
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
