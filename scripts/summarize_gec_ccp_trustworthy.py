#!/usr/bin/env python3
"""Summarize GEC-CCP trustworthy benchmark leaderboards."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean, pstdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate_benchmarkrun_ext0520_configs import MODEL_ORDER
from scripts.compare_selected_models import score_target_transforms
from experiments.foundation.run_frozen_task import execution_seconds
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata

SEEDS = (411, 412, 413)
AXES = {"interp": 1, "extrap": 2}
CORE_MODELS = (
    "global_mlp",
    "global_resmlp",
    "global_densemlp",
    "deeponet_pod",
    "geom_deeponet_pod",
    "coord_mlp_pod_residual",
    "fno",
    "ffno",
    "unet_operator_v2",
    "cno_operator_unet",
)

MODEL_ROLE = {
    "global_mlp": "table-only baseline",
    "global_resmlp": "table-only residual DNN baseline",
    "global_densemlp": "table-only dense-connectivity DNN baseline",
    "deeponet_pod": "POD operator baseline",
    "geom_deeponet_pod": "geometry descriptor POD operator",
    "coord_mlp_pod_residual": "POD plus coordinate residual",
    "fno": "spectral operator",
    "ffno": "factorized spectral operator",
    "unet_operator_v2": "CNN/operator hybrid",
    "cno_operator_unet": "CNO/operator hybrid",
}

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[27, 54, 78])
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=MODEL_ORDER)
    parser.add_argument("--selection-manifest", type=Path)
    return parser.parse_args()


def _read_single_result(path: Path, model: str) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or rows[0]["model_id"] != model:
        raise ValueError(f"Expected one result for {model} in {path}")
    return rows[0]


def _read_lane(root: Path, model: str, seed: int, size: int, axis: str,
               leaderboard: dict[str, str], diagnostics: dict[str, str]) -> tuple[dict, dict]:
    """Never use the unsuffixed or dual objective for an individual test axis."""
    suffix = "_" + axis
    lane = {key.removesuffix(suffix): value for key, value in leaderboard.items() if key.endswith(suffix)}
    if lane.get("selection_split") != axis or lane.get("scaler_fit_split") != axis:
        raise ValueError(f"Missing or mismatched selection/scaler provenance in {root} for {axis}")
    if lane.get("model_id") != model or lane.get("scaler_train_only") != "True":
        raise ValueError(f"Wrong model or scaler training scope in {root} for {axis}")
    if (lane.get("validation_selection_reliable") != "True" or lane.get("validation_selection_mode") != "min"
            or not lane.get("protocol_variant") or not lane.get("validation_selection_metric")):
        raise ValueError(f"Missing or unreliable validation selection in {root} for {axis}")
    score = float(lane["validation_selection_value"])
    if not math.isfinite(score):
        raise ValueError(f"Nonfinite validation selection in {root} for {axis}")
    path = root / "models" / model / "eval_protocol" / axis / "checkpoints" / "meta.json"
    meta = read_checkpoint_metadata(path.parent, verify_weights=True)
    if lane.get("evaluation_geometry_case_aligned") != "True" or "case_structure_feature_pack" not in lane.get("evaluation_geometry_source", ""):
        raise ValueError(f"Missing case-aligned evaluation geometry in {root} for {axis}")
    required = {"mask_plasma", "distance_any", "part_sdf_nearest"}
    if (not meta["scaler_train_only"] or not meta["case_supervision_pack_used"]
            or not required.issubset(meta["case_supervision_channels"])):
        raise ValueError(f"Missing raw case supervision or training-only scaler in {path}")
    if meta["loss_protocol_effective"] != "plasma_surrogate_v3":
        raise ValueError(f"Unexpected supervised loss in {path}")
    if (meta["model_id"], meta["scaler_fit_split"], meta["effective_seed"]) != (model, axis, seed + AXES[axis]):
        raise ValueError(f"Checkpoint model, scaler or effective seed mismatch in {path}")
    split = json.loads((root / "preprocessing/split" / f"split_{axis}_v1.json").read_text(encoding="utf-8"))
    ids = [case for part in ("train", "val", "test") for case in split[part]]
    if len(ids) != size or len(set(ids)) != size or any(not split[key] for key in ("train", "val", "test")):
        raise ValueError(f"Invalid split membership for {root} / {axis}")
    valid = (lane["primary_metric_reliable"] == "True" and lane["target_metrics_valid"] == "True"
             and lane.get("probe_failed") != "True" and math.isfinite(float(lane["primary_metric_value"])))
    row = {
        "loss_hash": meta["loss_protocol_definition_hash"], "target_hash": meta["target_schema_hash"],
        "feature_hash": meta["feature_schema_hash"],
        "dataset_size": size, "model_id": model, "seed": seed, "selection_split": axis,
        "effective_seed": meta["effective_seed"], "weights_sha256": meta["weights_sha256"],
        "family": MODEL_ROLE.get(model, model), "status": "succeeded" if valid else "invalid",
        "run_root": str(root), "leaderboard": str(root / "leaderboard.csv"),
        "validation_selection_value": score, "test_metrics_used_for_selection": False,
        "test_r2_plasma_mean_reliable": leaderboard[f"test_r2_plasma_mean_{axis}_reliable"],
    }
    for key in (
        "input_mode_effective", "scaler_fit_split", "protocol_variant", "validation_selection_metric",
        "validation_selection_mode", "validation_selection_reliable", "validation_selection_objective_version",
        "validation_selected_epoch", "quality_score_definition_hash", "quality_score_protocol_version",
        "evaluation_region", "primary_metric", "primary_metric_value", "surrogate_quality_score",
        "test_r2_plasma_mean", "target_metrics_invalid_vars",
    ):
        row[key] = lane[key]
    for key in ("score_spatial_huber_component", "score_avgpool_huber_component",
                "sdf_boundary_to_deep_rmse_ratio_mean", "positive_target_negative_ratio_penalty"):
        row[key] = diagnostics.get(key + suffix, "")
    scales = score_target_transforms(root, axis, meta["output_keys"])
    return row, {"cases": split, "target_scales": scales}


def collect(run_root: Path, sizes: list[int], models: list[str]) -> tuple[list[dict], list[dict]]:
    if len(sizes) != len(set(sizes)) or len(models) != len(set(models)):
        raise ValueError("Sizes and model names must be unique")
    rows, selected = [], []
    conditions, definitions = {}, set()
    for size in sizes:
        for model in models:
            by_axis = {axis: [] for axis in AXES}
            for seed in SEEDS:
                root = run_root / f"seed_{seed}" / f"n{size}" / model
                seconds = execution_seconds(root)
                manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
                source = manifest["artifacts"]["source_provenance"]["package_sha256"]
                leaderboard = _read_single_result(root / "leaderboard.csv", model)
                path = root / "diagnostics/diagnostics.csv"
                diagnostics = _read_single_result(path, model) if path.exists() else {}
                for axis in AXES:
                    row, comparison = _read_lane(root, model, seed, size, axis, leaderboard, diagnostics)
                    if conditions.setdefault((size, axis), comparison) != comparison:
                        raise ValueError(f"Different case IDs, order or target scales in {root} for {axis}")
                    row.update(package_sha256=source, run_seconds=seconds)
                    definitions.add((source, row["target_hash"], row["loss_hash"], row["validation_selection_objective_version"],
                                     row["quality_score_definition_hash"], row["quality_score_protocol_version"],
                                     row["evaluation_region"], row["primary_metric"]))
                    by_axis[axis].append(row)
                    rows.append(row)
            for axis, candidates in by_axis.items():
                objectives = {(row["validation_selection_metric"], row["validation_selection_objective_version"],
                               row["protocol_variant"], row["feature_hash"]) for row in candidates}
                if len(objectives) != 1:
                    raise ValueError(f"Mixed validation definitions for {model}/{size}/{axis}")
                winner = min(candidates, key=lambda row: (row["validation_selection_value"], row["seed"]))
                scores = [row["validation_selection_value"] for row in candidates]
                summary = {**winner, "validation_mean": fmean(scores), "validation_sd": pstdev(scores)}
                if all(row["status"] == "succeeded" for row in candidates):
                    quality = [float(row["surrogate_quality_score"]) for row in candidates]
                    if not all(map(math.isfinite, quality)):
                        raise ValueError(f"Nonfinite test quality for {model}/{size}/{axis}")
                    summary.update(quality_mean=fmean(quality), quality_sd=pstdev(quality))
                selected.append(summary)
    if len(definitions) != 1 or not all(next(iter(definitions))):
        raise ValueError("Missing or mixed quality definitions across runs")
    return rows, selected


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, selected: list[dict]) -> None:
    lines = [
        "# GEC-CCP validation winners", "",
        "Each size, model and axis uses its own lowest validation objective across seeds 411, 412 and 413.",
        "Equal objectives prefer the smaller seed. Quality and R2 are held-out reporting metrics.",
        "SD is the population standard deviation over the three validation values.",
    ]
    for axis in AXES:
        lines.extend(["", f"## {axis}", "",
                      "| Cases | Model | Seed | Effective seed | Validation | Validation mean | SD | Test quality | Test R2 |",
                      "|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
        for row in selected:
            if row["selection_split"] != axis:
                continue
            r2 = row["test_r2_plasma_mean"] if row["test_r2_plasma_mean_reliable"] == "True" else "unavailable"
            lines.append(
                f"| {row['dataset_size']} | {row['model_id']} | {row['seed']} | {row['effective_seed']} | "
                f"{row['validation_selection_value']:.6g} | {row['validation_mean']:.6g} | {row['validation_sd']:.6g} | "
                f"{row['surrogate_quality_score']} | {r2} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = _parse_args()
    out = args.out_dir or args.run_root / "summary"
    manifest = args.selection_manifest or args.run_root / "validation_selected/best_by_model.csv"
    rows, selected = collect(args.run_root.resolve(), args.sizes, args.models)
    _write_csv(out / "all_seeds.csv", rows)
    invalid = [row for row in rows if row["status"] != "succeeded"]
    if invalid:
        raise ValueError(f"{len(invalid)} invalid runs. Check {out / 'all_seeds.csv'} before publication.")
    _write_csv(out / "selected_by_size.csv", selected)
    core = [row for row in selected if row["model_id"] in CORE_MODELS]
    if core:
        _write_csv(out / "selected_core.csv", core)
    _write_report(out / "report.md", selected)
    _write_csv(manifest, [row for row in selected if row["dataset_size"] == max(args.sizes)])
    print(f"Checked {len(rows)} lanes, selected {len(selected)} winners, published {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
