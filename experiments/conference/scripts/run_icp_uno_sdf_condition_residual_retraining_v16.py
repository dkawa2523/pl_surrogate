"""Retrain SDF-UNO on geometry-dominant residual fields using existing data only.

The condition baseline is a low-capacity cubic ridge model of ``log(pp)`` and
``log(pp0)`` fitted on the frozen structure-holdout training cases.  SDF-UNO
then learns ``field - condition_baseline``.  External left/equal/right COMSOL
cases are not read by this script and cannot influence recipe selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.icp_stage4.scripts.run_icp_axisymmetric_operator_case_v1 import (  # noqa: E402
    SOURCES,
    _family_cfg,
)


SOURCE_DATASET = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1"
SOURCE_INDEX = SOURCE_DATASET / "index_ignited.csv"
SOURCE_SPLIT = (
    ROOT
    / "runs/icp_axisymmetric_operator_case_v1/final/union_sdf/u_no/seed_1237"
    / "preprocessing/split/split_structure_holdout_v1.json"
)
BASE_WEIGHTS = (
    ROOT
    / "runs/icp_axisymmetric_operator_case_v1/final/union_sdf/u_no/seed_1237"
    / "models/u_no/eval_protocol/structure_holdout/checkpoints/weights.npz"
)
DERIVED_DATASET = ROOT / "data/derived_icp_sdf_condition_residual_v16"
CONFIG_ROOT = ROOT / "configs/experimental/icp_stage4/generated_sdf_condition_residual_v16"
RUN_ROOT = ROOT / "runs/icp_sdf_condition_residual_v16"
TARGETS = ("ne", "ni", "Te", "phi")
SEED = 1237
RIDGE_ALPHA = 1.0e-2
BACKBONE_WEIGHTS = RUN_ROOT / "initial_weights/operator_backbone_weights.npz"

RECIPES: dict[str, dict[str, Any]] = {
    "scratch_point": {"warm_start": False, "gradient": 0.0, "multiscale": 0.0},
    "warm_point": {"warm_start": True, "gradient": 0.0, "multiscale": 0.0},
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("dataset", "generate", "screen", "select", "full", "continue", "all"),
        default="generate",
    )
    parser.add_argument("--screen-epochs", type=int, default=12)
    parser.add_argument("--full-epochs", type=int, default=80)
    parser.add_argument("--force-dataset", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _read_rows() -> list[dict[str, str]]:
    with SOURCE_INDEX.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _log_inputs(rows: list[dict[str, str]]) -> np.ndarray:
    values = np.asarray(
        [[np.log(float(row["pp"])), np.log(float(row["pp0"]))] for row in rows],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("pp and pp0 must be positive and finite")
    return values


def _poly_features(standardized: np.ndarray) -> np.ndarray:
    x = np.asarray(standardized[:, 0], dtype=np.float64)
    y = np.asarray(standardized[:, 1], dtype=np.float64)
    return np.stack(
        [
            np.ones_like(x),
            x,
            y,
            x * x,
            x * y,
            y * y,
            x * x * x,
            x * x * y,
            x * y * y,
            y * y * y,
        ],
        axis=1,
    )


def build_dataset(*, force: bool) -> Path:
    complete = DERIVED_DATASET / "dataset_manifest.json"
    if complete.is_file() and not force:
        print(f"[skip] derived dataset already complete: {DERIVED_DATASET}", flush=True)
        return DERIVED_DATASET

    rows = _read_rows()
    split = json.loads(SOURCE_SPLIT.read_text(encoding="utf-8"))
    train_ids = {str(value) for value in split["train"]}
    train_indexes = [i for i, row in enumerate(rows) if row["case_id"] in train_ids]
    if len(train_indexes) != len(train_ids):
        raise ValueError("frozen split and source index do not contain the same training IDs")

    raw_input = _log_inputs(rows)
    mean = np.mean(raw_input[train_indexes], axis=0)
    std = np.std(raw_input[train_indexes], axis=0)
    if np.any(std <= 0.0):
        raise ValueError(f"degenerate condition scale: {std.tolist()}")
    design = _poly_features((raw_input - mean[None]) / std[None])
    train_design = design[train_indexes]
    penalty = np.eye(train_design.shape[1], dtype=np.float64) * RIDGE_ALPHA
    penalty[0, 0] = 0.0
    projection = np.linalg.solve(
        train_design.T @ train_design + penalty,
        train_design.T,
    )

    with np.load(SOURCE_DATASET / rows[0]["fields_npz"], allow_pickle=False) as first:
        shape = tuple(int(v) for v in first[TARGETS[0]].shape)
    coeff = {
        name: np.zeros((train_design.shape[1], *shape), dtype=np.float64)
        for name in TARGETS
    }
    for local_index, row_index in enumerate(train_indexes):
        row = rows[row_index]
        weights = projection[:, local_index]
        with np.load(SOURCE_DATASET / row["fields_npz"], allow_pickle=False) as pack:
            for name in TARGETS:
                coeff[name] += weights[:, None, None] * np.asarray(pack[name], dtype=np.float64)[None]
        if (local_index + 1) % 48 == 0 or local_index + 1 == len(train_indexes):
            print(f"[baseline] fitted {local_index + 1}/{len(train_indexes)} training cases", flush=True)

    fields_dir = DERIVED_DATASET / "fields"
    fields_dir.mkdir(parents=True, exist_ok=True)
    energy: dict[str, dict[str, dict[str, float]]] = {
        split_name: {name: {"residual_sq": 0.0, "field_sq": 0.0} for name in TARGETS}
        for split_name in split
    }
    id_to_split = {
        str(case_id): split_name
        for split_name, ids in split.items()
        for case_id in ids
    }
    output_rows: list[dict[str, str]] = []
    for index, row in enumerate(rows):
        prediction = {
            name: np.tensordot(design[index], coeff[name], axes=(0, 0)).astype(np.float32)
            for name in TARGETS
        }
        output: dict[str, np.ndarray] = {}
        with np.load(SOURCE_DATASET / row["fields_npz"], allow_pickle=False) as pack:
            for name in TARGETS:
                truth = np.asarray(pack[name], dtype=np.float32)
                residual = (truth - prediction[name]).astype(np.float32)
                output[name] = residual
                split_name = id_to_split[row["case_id"]]
                energy[split_name][name]["residual_sq"] += float(np.sum(residual.astype(np.float64) ** 2))
                energy[split_name][name]["field_sq"] += float(np.sum(truth.astype(np.float64) ** 2))
        destination = fields_dir / f"{row['case_id']}.npz"
        np.savez_compressed(destination, **output)
        updated = dict(row)
        updated["fields_npz"] = f"fields/{row['case_id']}.npz"
        updated["structure_npz"] = (SOURCE_DATASET / row["structure_npz"]).resolve().as_posix()
        output_rows.append(updated)
        if (index + 1) % 48 == 0 or index + 1 == len(rows):
            print(f"[dataset] wrote {index + 1}/{len(rows)} cases", flush=True)

    with (DERIVED_DATASET / "index_ignited.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    baseline_payload: dict[str, np.ndarray] = {
        "log_input_mean": mean.astype(np.float64),
        "log_input_std": std.astype(np.float64),
        "ridge_alpha": np.asarray([RIDGE_ALPHA], dtype=np.float64),
        "grid_shape": np.asarray(shape, dtype=np.int64),
    }
    for name in TARGETS:
        baseline_payload[f"coeff_{name}"] = coeff[name].astype(np.float32)
    np.savez_compressed(DERIVED_DATASET / "condition_baseline.npz", **baseline_payload)

    diagnostics = {
        split_name: {
            name: {
                **parts,
                "residual_to_field_l2_ratio": float(
                    np.sqrt(parts["residual_sq"] / max(parts["field_sq"], 1.0e-300))
                ),
            }
            for name, parts in target_parts.items()
        }
        for split_name, target_parts in energy.items()
    }
    manifest = {
        "schema": "icp_sdf_condition_residual_dataset_v16",
        "source_dataset": SOURCE_DATASET.resolve().as_posix(),
        "source_split": SOURCE_SPLIT.resolve().as_posix(),
        "case_count": len(rows),
        "train_case_count": len(train_indexes),
        "targets": list(TARGETS),
        "condition_inputs": ["log(pp)", "log(pp0)"],
        "polynomial_degree": 3,
        "feature_order": ["1", "x", "y", "x2", "xy", "y2", "x3", "x2y", "xy2", "y3"],
        "ridge_alpha": RIDGE_ALPHA,
        "fit_data": "frozen structure_holdout training cases only",
        "external_comsol_used": False,
        "diagnostics": diagnostics,
    }
    complete.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[complete] derived dataset: {DERIVED_DATASET}", flush=True)
    return DERIVED_DATASET


def _make_config(*, recipe_name: str, stage: str, epochs: int, output_dir: Path) -> dict[str, Any]:
    recipe = RECIPES[recipe_name]
    base = yaml.safe_load(SOURCES["union_sdf"].read_text(encoding="utf-8"))
    cfg = _family_cfg(
        base,
        model="u_no",
        candidate=2,
        epochs=int(epochs),
        seed=SEED,
        output_dir=output_dir,
    )
    bench = cfg["benchmark"]
    dataset = bench["dataset"]
    dataset["root"] = DERIVED_DATASET.resolve().as_posix()
    dataset["index_csv"] = "index_ignited.csv"
    dataset["geometry_root"] = (SOURCE_DATASET / "geometry").resolve().as_posix()
    family = bench["train"]["u_no"]
    family["epochs"] = int(epochs)
    family["lr"] = 3.0e-4 if not recipe["warm_start"] else 1.0e-4
    family["optimizer"].update(
        {
            "lr": family["lr"],
            "schedule": "cosine",
            "warmup_epochs": min(3, max(0, int(epochs) // 8)),
        }
    )
    family["selection"] = {"mode": "best_val_loss", "eval_every_n_epochs": 1, "warmup_epochs": 0}
    family["model_cfg"]["operator_response_cfg"] = {
        "enabled": False,
        "density_imbalance_fraction": 0.05,
        "radial_padding_mode": "axisymmetric_neumann",
        "native_scale": 4,
        "padding_cells": 2,
    }
    if recipe["warm_start"]:
        family["initial_weights_path"] = _backbone_weights().resolve().as_posix()
    else:
        family.pop("initial_weights_path", None)

    supervised = bench["train"]["loss"]["supervised"]
    supervised["density_decomposition"] = {
        "enabled": False,
        "targets": ["ne", "ni"],
        "shape_weight": 1.0,
        "inventory_weight": 1.0,
        "epsilon_fraction": 1.0e-6,
    }
    supervised["spatial"] = {
        "targets": list(TARGETS),
        "gradient_weight": float(recipe["gradient"]),
        "gradient_normalization": "target_rms",
        "gradient_epsilon": 0.05,
        "multiscale_weight": float(recipe["multiscale"]),
        "multiscale_scales": [2, 4],
    }
    supervised.pop("derived_qoi", None)
    bench["eval"]["protocol_variant"] = f"sdf_condition_residual_v16_{stage}_{recipe_name}"
    bench["metadata"].update(
        {
            "study": "icp_sdf_condition_residual_retraining_v16",
            "stage": stage,
            "recipe": recipe_name,
            "target_contract": "physical_field_minus_condition_baseline",
            "condition_baseline": (DERIVED_DATASET / "condition_baseline.npz").resolve().as_posix(),
            "condition_baseline_fit": "frozen_structure_holdout_train_only",
            "selection_data": "structure_holdout_validation_only",
            "external_comsol_used_for_selection": False,
            "new_comsol_training_cases": 0,
        }
    )
    return cfg


def _backbone_weights() -> Path:
    """Extract the parameter-compatible backbone from the old response wrapper."""

    if BACKBONE_WEIGHTS.is_file():
        return BACKBONE_WEIGHTS
    BACKBONE_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with np.load(BASE_WEIGHTS, allow_pickle=False) as pack:
        prefix = "torch::backbone."
        state = {
            "torch::" + name.removeprefix(prefix): np.asarray(pack[name], dtype=np.float32)
            for name in pack.files
            if name.startswith(prefix)
        }
    if not state:
        raise RuntimeError(f"no backbone parameters found in {BASE_WEIGHTS}")
    np.savez_compressed(BACKBONE_WEIGHTS, **state)
    return BACKBONE_WEIGHTS


def _write_config(path: Path, config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")


def generate(*, screen_epochs: int, full_epochs: int, selected: str | None = None) -> None:
    manifest: dict[str, str] = {}
    for recipe_name in RECIPES:
        path = CONFIG_ROOT / "screen" / f"{recipe_name}.yaml"
        _write_config(
            path,
            _make_config(
                recipe_name=recipe_name,
                stage="screen",
                epochs=screen_epochs,
                output_dir=RUN_ROOT / "screen" / recipe_name,
            ),
        )
        manifest[f"screen:{recipe_name}"] = path.resolve().as_posix()
    if selected is not None:
        path = CONFIG_ROOT / "full" / f"{selected}.yaml"
        _write_config(
            path,
            _make_config(
                recipe_name=selected,
                stage="full",
                epochs=full_epochs,
                output_dir=RUN_ROOT / "full" / selected,
            ),
        )
        manifest[f"full:{selected}"] = path.resolve().as_posix()
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    (CONFIG_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _run(config: Path, *, force: bool) -> None:
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    output = Path(str(cfg["benchmark"]["output_dir"]))
    if not output.is_absolute():
        output = ROOT / output
    if (output / "leaderboard.csv").is_file() and not force:
        print(f"[skip] {output}", flush=True)
        return
    env = dict(os.environ)
    started = time.time()
    subprocess.run(
        [
            str(ROOT / ".venv-torch/Scripts/plasma-surrogate.exe"),
            "benchmark",
            "run",
            "--config",
            str(config),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    print(f"[complete] {output} seconds={time.time() - started:.1f}", flush=True)


def _score(recipe_name: str) -> tuple[float, int]:
    path = (
        RUN_ROOT
        / "screen"
        / recipe_name
        / "models/u_no/eval_protocol/structure_holdout/train/scalars/metrics.csv"
    )
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    values: list[tuple[float, int]] = []
    for row in rows:
        try:
            values.append((float(row["val_data_loss"]), int(float(row["epoch"]))))
        except (KeyError, TypeError, ValueError):
            continue
    if not values:
        raise RuntimeError(f"no validation score in {path}")
    return min(values)


def select() -> str:
    rows: list[dict[str, Any]] = []
    for recipe_name in RECIPES:
        score, epoch = _score(recipe_name)
        rows.append({"recipe": recipe_name, "min_val_residual_loss": score, "epoch": epoch})
    rows.sort(key=lambda row: (row["min_val_residual_loss"], row["recipe"]))
    for index, row in enumerate(rows):
        row["selected"] = index == 0
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    (RUN_ROOT / "selection.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (RUN_ROOT / "selection.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2), flush=True)
    return str(rows[0]["recipe"])


def _selected_from_disk() -> str:
    rows = json.loads((RUN_ROOT / "selection.json").read_text(encoding="utf-8"))
    return str(next(row["recipe"] for row in rows if bool(row["selected"])))


def run_continuation(*, epochs: int, force: bool) -> None:
    source = (
        RUN_ROOT
        / "screen/warm_point/models/u_no/eval_protocol/structure_holdout/checkpoints/weights.npz"
    )
    if not source.is_file():
        raise FileNotFoundError(f"completed residual checkpoint not found: {source}")
    output = RUN_ROOT / "continued/warm_point_2epochs"
    cfg = _make_config(
        recipe_name="warm_point",
        stage="continued",
        epochs=int(epochs),
        output_dir=output,
    )
    family = cfg["benchmark"]["train"]["u_no"]
    family["initial_weights_path"] = source.resolve().as_posix()
    family["lr"] = 3.0e-4
    family["optimizer"].update({"lr": 3.0e-4, "warmup_epochs": 0})
    cfg["benchmark"]["metadata"].update(
        {
            "continuation_parent": source.resolve().as_posix(),
            "cumulative_training_epochs": 1 + int(epochs),
            "continuation_reason": "validation residual loss remained close to the zero-residual reference",
        }
    )
    path = CONFIG_ROOT / "continued/warm_point_2epochs.yaml"
    _write_config(path, cfg)
    _run(path, force=force)


def main() -> None:
    args = _args()
    screen_epochs = 1 if args.smoke else max(1, int(args.screen_epochs))
    full_epochs = 2 if args.smoke else max(1, int(args.full_epochs))
    build_dataset(force=bool(args.force_dataset))
    if args.stage == "dataset":
        return
    if args.stage == "continue":
        run_continuation(epochs=full_epochs, force=bool(args.force))
        return
    generate(screen_epochs=screen_epochs, full_epochs=full_epochs)
    if args.stage == "generate":
        print(CONFIG_ROOT / "manifest.json")
        return
    if args.stage in {"screen", "all"}:
        for recipe_name in RECIPES:
            _run(CONFIG_ROOT / "screen" / f"{recipe_name}.yaml", force=bool(args.force))
        if args.stage == "screen":
            return
    if args.stage in {"select", "all"}:
        selected = select()
    else:
        selected = _selected_from_disk()
    generate(screen_epochs=screen_epochs, full_epochs=full_epochs, selected=selected)
    if args.stage in {"full", "all"}:
        _run(CONFIG_ROOT / "full" / f"{selected}.yaml", force=bool(args.force))


if __name__ == "__main__":
    main()
