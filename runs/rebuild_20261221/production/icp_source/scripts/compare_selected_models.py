#!/usr/bin/env python3
"""Compare selected current benchmark rows under the same held-out conditions."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.benchmark.planning import evaluation_plan
from plasma_surrogate.eval.held_out import checkpoint_targets, evaluate_test_predictions
from plasma_surrogate.eval.quality_score import resolve_quality_score_protocol
from plasma_surrogate.features.geometry_feature_store import hash_array
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata


def _as_float(row: dict[str, Any], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Required metric {key!r} is missing or nonnumeric for {row.get('model_id')!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Required metric {key!r} is nonfinite for {row.get('model_id')!r}")
    return value


def _as_bool(raw: Any, *, label: str) -> bool:
    text = str(raw).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    raise ValueError(f"{label} must be an explicit boolean")


def _path(raw: Any, base: Path, *, label: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a nonempty path")
    path = Path(raw).expanduser()
    return (base / path).resolve() if not path.is_absolute() else path.resolve()


def score_target_transforms(run: Path, split: str, targets: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Read the exact normalization used by this split's spatial Huber score."""
    store = ArtifactStore(run)
    lane = Path("preprocessing/scalers/by_split") / split
    fitted = store.load_json(lane / "cond_scaler.json")
    if fitted.get("fit_split") != split:
        raise ValueError(f"{run}: target scaler fit_split does not match {split!r}")
    transforms = fitted["target_transforms"]
    scalers = store.load_json(lane / "y_scalers.json")
    for name in targets:
        if not transforms.get(name) or not scalers.get(name):
            raise ValueError(f"{run}: missing fitted transform or scaler for {name!r} in {split}")
    return {name: {"transform": transforms[name], "scaler": scalers[name]} for name in targets}


def _retained_truth(run: Path, model: str, split: str, ids: list[str], targets: list[str], scored: list[str], shape: tuple[int, ...]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    lane = run / "models" / model
    if split != "random":
        lane = lane / "eval_protocol" / split
    archive = lane / "eval/test_predictions.npz"
    if not archive.is_file():
        return None
    metadata = read_checkpoint_metadata(lane / "checkpoints")
    if metadata.get("model_id") != model or metadata.get("scaler_fit_split") != split:
        raise ValueError(f"{archive}: checkpoint model or split does not match the leaderboard")
    predicted = checkpoint_targets(metadata, targets)
    if not set(scored) <= set(predicted):
        raise ValueError(f"{archive}: checkpoint does not predict the scored targets")
    metrics = evaluate_test_predictions(
        archive, checkpoint_meta=metadata, case_ids=ids, targets=predicted, spatial_shape=shape,
    )
    order = np.argsort(ids)
    with np.load(archive, allow_pickle=False) as pairs:
        region = str(pairs["metric_region"].item())
        masks = np.broadcast_to(pairs["mask_plasma"] > 0.5, (len(ids), *shape))
        truth = {}
        for index, name in enumerate(predicted):
            if name not in scored:
                continue
            values = np.asarray(pairs[f"true_{index}"][:, 0], dtype=np.float64)
            if region == "plasma_only":
                values = np.where(masks, values, 0.0)
            truth[name] = hash_array(values[order])
        return {
            "metric_region": region,
            "domain": hash_array(masks[order]) if region == "plasma_only" else "all_domain",
            "truth": truth,
        }, metrics


def evaluation_conditions(
    leaderboard: Path, row: dict[str, Any], metric: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, Any]]]:
    """Read evaluation metadata and score normalization without loading model weights."""
    run = leaderboard.parent
    store = ArtifactStore(run)
    manifest = store.load_json("manifest.json")
    cfg = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
    schema = store.load_json("preprocessing/schema.json")
    outputs = [item["id"] for item in schema["targets"]]
    evaluation = cfg.get("eval", {})
    plan = evaluation_plan(cfg, outputs)
    protocol = plan.as_dict()
    saved = manifest.get("training", {}).get("evaluation_protocol")
    if saved is not None and saved != protocol:
        raise ValueError(f"{leaderboard}: evaluation protocol differs from manifest")
    primary = str(row["primary_metric"]).strip()
    if primary != plan.primary_metric:
        raise ValueError(f"{leaderboard}: primary_metric differs from its saved evaluation settings")
    mode = protocol["mode"]
    splits = plan.split_names
    targets = list(plan.target_vars)
    tests = {}
    retained_truth = {}
    metrics = {}
    for split in splits:
        ids = store.load_json(f"preprocessing/split/split_{split}_v1.json")["test"]
        if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError(f"{leaderboard}: test IDs must be nonempty and unique for {split}")
        if ids != manifest["artifacts"]["split"][split]["test"]:
            raise ValueError(f"{leaderboard}: test_cases differ from manifest for {split}")
        tests[split] = sorted(ids)
        retained = _retained_truth(run, row["model_id"], split, ids, outputs, targets, tuple(schema["grid_spec"]["shape"]))
        if retained is not None:
            retained_truth[split], metrics[split] = retained
    target_meta = {item["id"]: item for item in schema["targets"] if item["id"] in targets}
    region = row.get("evaluation_region")
    if region not in {"all_domain", "plasma_only"}:
        raise ValueError(f"{leaderboard}: unsupported saved evaluation region {region!r}")
    requested_region = evaluation.get("mask_metrics")
    if requested_region == "none":
        requested_region = "all_domain"
    if requested_region is not None and requested_region != region:
        raise ValueError(f"{leaderboard}: evaluation_region differs from its saved evaluation settings")
    if any(item["metric_region"] != region for item in retained_truth.values()):
        raise ValueError(f"{leaderboard}: retained evaluation region differs from its saved settings")
    dataset = cfg["dataset"]
    if dataset["type"] == "csv_npz":
        source_data = {
            "type": "csv_npz", "root": dataset["root"], "index_csv": dataset.get("index_csv", "index.csv"),
            "fields_npz_column": dataset.get("fields_npz_column", "fields_npz"),
            "structure_npz_column": dataset.get("structure_npz_column"),
            "target_sources": {item["id"]: item.get("source_key", item["id"])
                               for item in dataset["targets"] if item["id"] in targets},
        }
        if region == "plasma_only":
            source_data["geometry_root"] = dataset.get("geometry_root", "geometry")
    else:
        source_data = {key: dataset.get(key) for key in ("type", "seed", "n_cases", "axis_mode", "cond_dim")}
    conditions = {
        "primary_metric": primary,
        "scored_targets": sorted(targets),
        "target_units": {name: item["units"] for name, item in target_meta.items()},
        "evaluation_region": region,
        "grid": schema["grid_spec"],
        "test_cases": tests,
        "aggregation": {"mode": mode},
        "dataset": source_data,
        "axis_schema": schema["axis_schema"],
    }
    if mode == "dual_axis":
        conditions["aggregation"]["weights"] = {key: protocol[f"{key}_weight"] for key in splits}
    grouped = "_group_" in metric
    if primary.startswith("surrogate_quality_score") or metric.startswith("surrogate_quality_score"):
        quality = resolve_quality_score_protocol(evaluation.get("quality_score", {}))
        if str(row.get("quality_score_definition_hash", "")).strip() != quality["definition_hash"]:
            raise ValueError(f"{leaderboard}: quality score definition hash is missing or inconsistent")
        conditions["quality_score_definition_hash"] = quality["definition_hash"]
        conditions["boundary_distance_channels"] = ast.literal_eval(row["evaluation_boundary_distance_channels"])
        effective = quality["effective_config"]
        if effective["mode"] == "spatial_huber":
            grouped |= effective["target_aggregation"] == "uniform_by_group"
            if metric.startswith("surrogate_quality_score"):
                conditions["score_target_transforms"] = {
                    split: score_target_transforms(run, split, targets) for split in splits
                }
        else:
            if effective["weights"]["boundary"]:
                conditions["region_bands"] = plan.region_bands
            if effective["weights"]["sign"]:
                conditions["positive_targets"] = sorted(item["id"] for item in schema["targets"] if item.get("positive"))
    if grouped:
        conditions["target_families"] = {name: item.get("field_family") for name, item in target_meta.items()}
    if "_boundary_band" in metric or "_deep_plasma" in metric:
        conditions["region_bands"] = plan.region_bands
    return conditions, {"manifest": str(run / "manifest.json"),
                        "dataset_split_record": manifest["artifacts"]["split"],
                        "objective_mode": plan.objective_mode,
                        "retained_truth": retained_truth,
                        "evidence": "validated_retained_pairs" if len(retained_truth) == len(splits) else "metadata_only_or_partial",
                        "limitation": "Raw source files are not re-read; missing retained pairs prevent historical truth-byte verification."}, metrics


def read_comparison_row(path: Path, model: str) -> dict[str, str]:
    """Select one verified model result with a finite primary metric."""
    with path.open(encoding="utf-8", newline="") as stream:
        matches = [row for row in csv.DictReader(stream) if row.get("model_id") == model]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for model_id={model!r} in {path}; found {len(matches)}")
    row = matches[0]
    if "probe_failed" in row and _as_bool(row["probe_failed"], label=f"{path}: probe_failed"):
        raise ValueError(f"{path}: inference probe failed for model {model!r}")
    for flag in ("target_metrics_valid", "primary_metric_reliable"):
        if not _as_bool(row.get(flag), label=f"{path}: {flag}"):
            raise ValueError(f"{path}: {flag}=false for model {model!r}")
    primary = str(row.get("primary_metric", "")).strip()
    if not primary:
        raise ValueError(f"{path}: primary_metric is required")
    primary_value = _as_float(row, primary)
    if not math.isclose(primary_value, _as_float(row, "primary_metric_value"), rel_tol=1e-12, abs_tol=0):
        raise ValueError(f"{path}: primary_metric_value differs from metric {primary!r}")
    return row


def compare(config_path: Path) -> Path:
    config_path = config_path.resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = raw.get("compare", raw)
    unsupported = sorted(set(cfg) - {"rows", "output_dir", "objective_metric", "objective_mode", "require_same_input_mode", "global_reference_mode"})
    if unsupported:
        raise ValueError(f"Unsupported compare settings: {unsupported}")
    requested = cfg.get("rows")
    if not isinstance(requested, list) or not requested:
        raise ValueError("compare.rows must be a nonempty list")
    reference_mode = cfg.get("global_reference_mode", "off")
    if reference_mode not in {"off", "frozen"}:
        raise ValueError("compare.global_reference_mode must be off or frozen")
    if reference_mode == "frozen" and not any(item.get("model_id") == "global_mlp" for item in requested):
        raise ValueError("compare.global_reference_mode=frozen requires at least one row with model_id=global_mlp")
    same_input = _as_bool(cfg.get("require_same_input_mode", True), label="compare.require_same_input_mode")
    objective = str(cfg.get("objective_metric", "auto_primary")).strip()
    requested_mode = cfg.get("objective_mode", "auto")
    if requested_mode not in {"auto", "min", "max"}:
        raise ValueError("compare.objective_mode must be auto, min or max")
    rows = []
    sources = []
    anchor = None
    truth_by_split = {}
    for item in requested:
        unsupported = sorted(set(item) - {"name", "model_id", "leaderboard_csv"})
        if unsupported:
            raise ValueError(f"Unsupported compare.rows settings: {unsupported}")
        path = _path(item["leaderboard_csv"], config_path.parent, label="compare.rows[].leaderboard_csv")
        row = read_comparison_row(path, str(item["model_id"]))
        primary = row["primary_metric"]
        metric = primary if objective == "auto_primary" else objective
        value = _as_float(row, metric)
        conditions, source, _ = evaluation_conditions(path, row, metric)
        for split, retained in source["retained_truth"].items():
            if split in truth_by_split and truth_by_split[split] != retained:
                raise ValueError(f"Retained test truth or evaluation domain differs for {item['model_id']!r}, split={split}")
            truth_by_split[split] = retained
        if same_input:
            if not row.get("input_mode_effective"):
                raise ValueError(f"{path}: input_mode_effective is required")
            conditions["input_mode_effective"] = row["input_mode_effective"]
        if anchor is None:
            anchor = conditions
        else:
            differences = sorted(key for key in {*anchor, *conditions} if anchor.get(key) != conditions.get(key))
            if differences:
                raise ValueError(f"Incompatible evaluation conditions for {item['model_id']!r}: {differences}")
        saved_mode = source["objective_mode"]
        if metric == primary and requested_mode != "auto" and requested_mode != saved_mode:
            raise ValueError("compare.objective_mode conflicts with the saved primary metric direction")
        mode = saved_mode if requested_mode == "auto" else requested_mode
        if objective != "auto_primary" and metric != primary and requested_mode == "auto":
            raise ValueError("compare.objective_mode must be min or max for an explicit metric other than the primary metric")
        if rows and mode != rows[0]["objective_mode"]:
            raise ValueError("Saved primary metric directions differ between compared rows")
        row.update(name=str(item.get("name", item["model_id"])), source_leaderboard=str(path),
                   reference_type="frozen" if reference_mode == "frozen" and item["model_id"] == "global_mlp" else "candidate",
                   objective_metric=metric, objective_value=value, objective_mode=mode)
        rows.append(row)
        sources.append({"name": row["name"], "model_id": row["model_id"], **source})
    rows.sort(key=lambda row: row["objective_value"], reverse=rows[0]["objective_mode"] == "max")
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    out = _path(cfg.get("output_dir", "comparison"), config_path.parent, label="compare.output_dir")
    out.mkdir(parents=True, exist_ok=True)
    header = ["rank", "name", "model_id", "primary_metric", "primary_metric_value", "objective_metric", "objective_value", "objective_mode"]
    header += sorted(set().union(*(row.keys() for row in rows)) - set(header))
    output = ArtifactStore(out).save_csv("selected_models_comparison.csv", header, [[row.get(key, "") for key in header] for row in rows])
    ArtifactStore(out).save_json("comparison_conditions.json", {
        "evaluation": anchor, "sources": sources,
        "evidence": {
            "retained_truth_compared_for_every_source": len(sources) > 1 and all(
                source["evidence"] == "validated_retained_pairs" for source in sources
            ),
            "raw_source_teacher_files_reopened": False,
            "limitation": "Metadata-only sources do not establish unchanged historical raw teacher bytes.",
        },
    })
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML configuration; paths are relative to this file")
    args = parser.parse_args()
    print(compare(Path(args.config)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
