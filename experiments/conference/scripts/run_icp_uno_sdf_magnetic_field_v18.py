#!/usr/bin/env python3
"""Train a magnetic-field-specific SDF-UNO without changing product code.

This experiment keeps the current v14 structure representation and UNO
capacity, but changes the target contract to suit electromagnetic fields:

* target: log10(|B| [mT] + floor), derived from the existing COMSOL Br/Bz;
* support: the 248,000-cell valid electromagnetic domain, not plasma-only;
* output: a dedicated spatial-refinement head;
* loss: robust point loss plus gradient and multiscale field-shape terms.

No new COMSOL training cases are generated.  The source Br/Bz arrays and the
frozen 359-case ignited index already exist in the workspace.  All generated
data, configs, and runs are isolated in v18 directories.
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

from experiments.icp_stage4.scripts.run_icp_axisymmetric_operator_case_v1 import (  # noqa: E402
    SOURCES,
    _family_cfg,
)


SOURCE_FIELD_DATASET = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_multifield_structure_v1"
SOURCE_IGNITED_DATASET = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_vacuum_field_v1"
DERIVED_DATASET = ROOT / "data/derived_icp_sdf_magnetic_field_v18"
CONFIG_ROOT = ROOT / "configs/experimental/icp_stage4/generated_sdf_magnetic_field_v18"
RUN_ROOT = ROOT / "runs/icp_sdf_magnetic_field_v18"
TARGET = "B_log10_mT"
TARGET_UNITS = "log10(mT)"
FIELD_FLOOR_MT = 1.0e-6
SEED = 1237


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("dataset", "generate", "smoke", "full", "all"),
        default="generate",
    )
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument("--full-epochs", type=int, default=40)
    parser.add_argument("--force-run", action="store_true")
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV contains no rows: {path}")
    return rows


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError(f"cannot write an empty index: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_dataset() -> Path:
    complete = DERIVED_DATASET / "dataset_manifest.json"
    if complete.is_file():
        print(f"[skip] magnetic dataset already complete: {DERIVED_DATASET}", flush=True)
        return DERIVED_DATASET
    if DERIVED_DATASET.exists() and any(DERIVED_DATASET.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite an incomplete derived dataset: {DERIVED_DATASET}"
        )

    source_rows = _read_csv(SOURCE_FIELD_DATASET / "index.csv")
    source_by_id = {str(row["case_id"]): row for row in source_rows}
    ignited_rows = _read_csv(SOURCE_IGNITED_DATASET / "index_ignited.csv")
    missing = [row["case_id"] for row in ignited_rows if row["case_id"] not in source_by_id]
    if missing:
        raise ValueError(f"ignited cases missing from magnetic source dataset: {missing[:5]}")

    DERIVED_DATASET.mkdir(parents=True, exist_ok=True)
    fields_dir = DERIVED_DATASET / "fields"
    geometry_dir = DERIVED_DATASET / "geometry"
    fields_dir.mkdir(parents=True, exist_ok=True)
    geometry_dir.mkdir(parents=True, exist_ok=True)

    # Preserve the physical plasma mask for provenance.  The legacy internal
    # name mask_plasma is intentionally mapped to the EM support mask only in
    # this isolated dataset, so the unchanged trainer applies its one spatial
    # supervision mask to the correct 248k-cell domain.
    for source in (SOURCE_FIELD_DATASET / "geometry").iterdir():
        if source.is_file():
            shutil.copy2(source, geometry_dir / source.name)
    physical_plasma = np.load(geometry_dir / "mask_plasma.npy").astype(np.float32)
    valid_field = np.load(geometry_dir / "valid_field_mask.npy").astype(np.float32)
    if physical_plasma.shape != valid_field.shape:
        raise ValueError("physical plasma and valid-field masks have different shapes")
    np.save(geometry_dir / "mask_physical_plasma.npy", physical_plasma)
    np.save(geometry_dir / "mask_plasma.npy", valid_field)

    stats_min = float("inf")
    stats_max = float("-inf")
    stats_sum = 0.0
    stats_sum_sq = 0.0
    stats_count = 0
    output_rows: list[dict[str, str]] = []
    structure_paths: set[str] = set()
    for index, ignited in enumerate(ignited_rows, start=1):
        case_id = str(ignited["case_id"])
        source_row = source_by_id[case_id]
        with np.load(SOURCE_FIELD_DATASET / source_row["fields_npz"], allow_pickle=False) as pack:
            br = np.asarray(pack["Br"], dtype=np.float64)
            bz = np.asarray(pack["Bz"], dtype=np.float64)
            valid = (
                (np.asarray(pack["valid_Br"]) > 0)
                & (np.asarray(pack["valid_Bz"]) > 0)
                & (valid_field > 0.5)
            )
        if br.shape != valid_field.shape or bz.shape != valid_field.shape:
            raise ValueError(f"magnetic grid mismatch for {case_id}")
        if int(np.count_nonzero(valid)) != int(np.count_nonzero(valid_field > 0.5)):
            raise ValueError(f"magnetic valid mask does not cover the EM domain for {case_id}")

        b_millitesla = 1.0e3 * np.sqrt(np.square(br) + np.square(bz))
        transformed = np.zeros_like(b_millitesla, dtype=np.float32)
        transformed[valid] = np.log10(b_millitesla[valid] + FIELD_FLOOR_MT).astype(np.float32)
        target_path = fields_dir / f"{case_id}.npz"
        np.savez_compressed(
            target_path,
            **{
                TARGET: transformed,
                f"valid_{TARGET}": valid.astype(np.uint8),
            },
        )

        values = transformed[valid].astype(np.float64)
        stats_min = min(stats_min, float(np.min(values)))
        stats_max = max(stats_max, float(np.max(values)))
        stats_sum += float(np.sum(values))
        stats_sum_sq += float(np.sum(np.square(values)))
        stats_count += int(values.size)

        updated = dict(ignited)
        updated["fields_npz"] = target_path.relative_to(DERIVED_DATASET).as_posix()
        structure_path = (SOURCE_FIELD_DATASET / source_row["structure_npz"]).resolve()
        updated["structure_npz"] = structure_path.as_posix()
        structure_paths.add(structure_path.as_posix())
        output_rows.append(updated)
        if index % 48 == 0 or index == len(ignited_rows):
            print(f"[dataset] prepared {index}/{len(ignited_rows)} cases", flush=True)

    _write_csv(DERIVED_DATASET / "index_ignited.csv", output_rows)
    mean = stats_sum / max(stats_count, 1)
    variance = max(stats_sum_sq / max(stats_count, 1) - mean * mean, 0.0)
    manifest = {
        "schema": "icp_sdf_magnetic_field_v18",
        "source_field_dataset": SOURCE_FIELD_DATASET.resolve().as_posix(),
        "source_ignited_index": (SOURCE_IGNITED_DATASET / "index_ignited.csv").resolve().as_posix(),
        "case_count": len(output_rows),
        "structure_group_count": len({row["base_case_id"] for row in output_rows}),
        "structure_pack_count": len(structure_paths),
        "target": TARGET,
        "target_definition": "log10(sqrt(abs(Br)^2 + abs(Bz)^2) [mT] + floor)",
        "field_floor_mT": FIELD_FLOOR_MT,
        "source_complex_mode": "component_magnitude",
        "supervision_domain": "valid_electromagnetic_field",
        "valid_cells_per_case": int(np.count_nonzero(valid_field > 0.5)),
        "physical_plasma_cells_per_case": int(np.count_nonzero(physical_plasma > 0.5)),
        "grid_cells_per_case": int(valid_field.size),
        "internal_mask_alias": {
            "mask_plasma.npy": "valid_field_mask.npy for this isolated magnetic experiment",
            "mask_physical_plasma.npy": "original plasma mask",
        },
        "target_statistics": {
            "count": stats_count,
            "min": stats_min,
            "max": stats_max,
            "mean": mean,
            "std": float(np.sqrt(variance)),
        },
        "new_comsol_training_cases": 0,
    }
    complete.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (DERIVED_DATASET / "dataset_spec.json").write_text(
        json.dumps(
            {
                "problem": "process scalars + current SDF structure features -> magnetic-field amplitude",
                "outputs": [TARGET],
                "targets": {
                    TARGET: {
                        "source_expr": manifest["target_definition"],
                        "units": TARGET_UNITS,
                        "scope": "valid_electromagnetic_field",
                        "value_transform": "precomputed_log10_floor",
                    }
                },
                "notes": [
                    "No new COMSOL training cases were added.",
                    "The trainer's legacy mask_plasma key is locally aliased to the EM support mask.",
                    "The original physical plasma mask is retained as geometry/mask_physical_plasma.npy.",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[complete] magnetic dataset: {DERIVED_DATASET}", flush=True)
    return DERIVED_DATASET


def make_config(*, epochs: int, output_dir: Path, stage: str) -> dict[str, Any]:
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
    bench["dataset"].update(
        {
            "root": DERIVED_DATASET.resolve().as_posix(),
            "index_csv": "index_ignited.csv",
            "geometry_root": "geometry",
            "targets": [
                {
                    "id": TARGET,
                    "source_key": TARGET,
                    "value_transform": "identity",
                    "units": TARGET_UNITS,
                    "dtype": "float32",
                }
            ],
        }
    )
    bench["eval"].update(
        {
            "target_family_for_score": "allvars",
            "target_vars_for_score": [TARGET],
            "mask_metrics": "plasma_only",
            "protocol_variant": f"icp_sdf_magnetic_field_v18_{stage}",
        }
    )
    bench["eval"]["quality_score"].update(
        {
            "mode": "spatial_huber",
            "target_aggregation": "uniform_by_target",
            "delta": 0.5,
            "boundary_alpha": 0.0,
            "avgpool_lambda": 0.10,
            "gradient_lambda": 0.10,
            "multiscale_scales": [2, 4],
        }
    )
    scalers = bench["preprocessing"]["scalers"]
    scalers["y_fit_policy"] = "plasma_only"
    scalers["target_transforms"] = {
        TARGET: {
            "value_transform": "identity",
            "scaler": "zscore",
            "fit_scope": "plasma_only",
            "clip": {"mode": "none"},
        }
    }

    family = bench["train"]["u_no"]
    family["epochs"] = int(epochs)
    family["target_family"] = "allvars"
    family["target_vars"] = [TARGET]
    family["selection"] = {
        "mode": "best_val_spatial_objective",
        "eval_every_n_epochs": 1,
        "warmup_epochs": min(3, max(0, int(epochs) // 6)),
        "spatial": {
            "point_weight": 1.0,
            "gradient_weight": 0.10,
            "gradient_normalization": "target_rms",
            "gradient_epsilon": 0.05,
            "boundary_weight": 0.0,
        },
        "case_aggregation": {
            "median_weight": 1.0,
            "p90_weight": 0.25,
            "worst_weight": 0.05,
        },
    }
    model_cfg = family["model_cfg"]
    model_cfg["operator_response_cfg"] = {"enabled": False}
    model_cfg["output_heads"] = {
        "mode": "custom_groups",
        "groups": {"em_field": {"targets": [TARGET]}},
        "group_options": {"em_field": {"head": "spatial_refine"}},
        "strict": True,
    }
    smoke_weights = (
        RUN_ROOT
        / "smoke/models/u_no/eval_protocol/structure_holdout/checkpoints/weights.npz"
    )
    if stage == "full" and smoke_weights.is_file():
        family["initial_weights_path"] = smoke_weights.resolve().as_posix()

    supervised = bench["train"]["loss"]["supervised"]
    supervised.update(
        {
            "type": "huber",
            "mask": "plasma_only",
            "huber_delta": 0.5,
            "normalization": "sample_mean",
            "target_weights": {TARGET: 1.0},
            "spatial": {
                "targets": [TARGET],
                "gradient_weight": 0.05,
                "gradient_normalization": "target_rms",
                "gradient_epsilon": 0.05,
                "multiscale_weight": 0.05,
                "multiscale_scales": [2, 4],
                "boundary_weight": 0.0,
            },
        }
    )
    supervised.pop("density_decomposition", None)
    supervised.pop("derived_qoi", None)
    magnetic_multitask = {
        "weighting": "fixed",
        "fixed_weights_by_var": {TARGET: 1.0},
    }
    bench["train"]["loss"]["multitask"] = dict(magnetic_multitask)
    bench["train"]["multitask"] = dict(magnetic_multitask)
    bench["inference"] = {
        "axis": {"mode": "steady", "value": 0.0},
        "postprocess": {"positive_vars": [], "positive_floor": 0.0},
        "optimize": {"enabled": False},
    }
    bench.setdefault("train", {})["physics"] = {"enabled": False}
    stale_density_metadata = {
        "density_head",
        "density_imbalance_fraction",
        "density_objective",
        "density_shape_normalization",
        "density_inventory_error",
        "formal_model_name",
        "formal_status",
        "formal_specification",
        "case_name",
        "comparison_baseline",
        "comparison_change",
        "comparison_control",
        "off_state_policy",
        "training_epochs",
    }
    for key in stale_density_metadata:
        bench["metadata"].pop(key, None)
    bench["metadata"].update(
        {
            "study": "icp_sdf_magnetic_field_v18",
            "stage": stage,
            "seed": SEED,
            "control": "current_v14_union_sdf_input_split_and_uno_capacity",
            "target": TARGET,
            "target_space": "precomputed_log10_millitesla_floor_then_train_zscore",
            "target_floor_mT": FIELD_FLOOR_MT,
            "supervision_domain": "valid_electromagnetic_field_248000_cells",
            "physical_plasma_domain_cells": 128000,
            "output_head": "dedicated_em_field_spatial_refine",
            "loss": "masked_log_field_huber_plus_gradient_plus_multiscale",
            "new_comsol_training_cases": 0,
            "past_magnetic_training_recipe_reused": False,
            "warm_start": (
                "same_v18_one_epoch_smoke_checkpoint"
                if stage == "full" and smoke_weights.is_file()
                else "none"
            ),
            "architecture": "current_uno_backbone_with_dedicated_em_spatial_refine_head",
            "spatial_loss": True,
            "supervised_spatial_loss_requested": True,
            "supervised_spatial_loss_effective": True,
            "training_epochs_this_stage": int(epochs),
            "effective_cumulative_epochs": int(epochs) + (1 if stage == "full" and smoke_weights.is_file() else 0),
        }
    )
    return cfg


def write_configs(*, smoke_epochs: int, full_epochs: int) -> dict[str, str]:
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for stage, epochs in (("smoke", smoke_epochs), ("full", full_epochs)):
        path = CONFIG_ROOT / f"magnetic_{stage}.yaml"
        config = make_config(
            epochs=max(1, int(epochs)),
            output_dir=RUN_ROOT / stage,
            stage=stage,
        )
        path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        paths[stage] = path.as_posix()
    (CONFIG_ROOT / "manifest.json").write_text(
        json.dumps(paths, indent=2) + "\n", encoding="utf-8"
    )
    return paths


def run_config(path: Path, *, force: bool) -> None:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    output = Path(str(config["benchmark"]["output_dir"]))
    if not output.is_absolute():
        output = ROOT / output
    if (output / "leaderboard.csv").is_file() and not force:
        print(f"[skip] completed run: {output}", flush=True)
        return
    if output.exists() and any(output.iterdir()) and force:
        raise FileExistsError(
            f"refusing destructive overwrite of an existing run; choose a new output: {output}"
        )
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
    if args.stage in {"dataset", "all", "smoke", "full"}:
        build_dataset()
    paths = write_configs(
        smoke_epochs=max(1, int(args.smoke_epochs)),
        full_epochs=max(1, int(args.full_epochs)),
    )
    if args.stage == "dataset":
        return
    if args.stage == "generate":
        print(CONFIG_ROOT / "manifest.json")
        return
    if args.stage in {"smoke", "all"}:
        run_config(Path(paths["smoke"]), force=bool(args.force_run))
        if args.stage == "smoke":
            return
    if args.stage in {"full", "all"}:
        run_config(Path(paths["full"]), force=bool(args.force_run))


if __name__ == "__main__":
    main()
