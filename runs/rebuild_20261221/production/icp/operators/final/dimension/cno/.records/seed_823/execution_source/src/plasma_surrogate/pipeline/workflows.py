"""Workflow orchestration for preprocess, train, inference, evaluation and visualization."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.core.config import read_config
from plasma_surrogate.core.input_modes import (
    merge_effective_runtime_metadata,
)
from plasma_surrogate.core.run_bundle import RunBundleLoader, require_artifacts
from plasma_surrogate.core.target_roles import inference_symbols, optional_physics_target
from plasma_surrogate.eval.core_metrics import build_region_metrics
from plasma_surrogate.eval.case_pairs import validate_case_pairs
from plasma_surrogate.eval.held_out import checkpoint_targets, evaluate_test_predictions
from plasma_surrogate.infer.loading import (
    load_predictor, resolve_checkpoint_dir, _resolve_checkpoint_request, INFERENCE_OPTIONS,
)
from plasma_surrogate.infer.output_writer import case_summary_row, write_case_index
from plasma_surrogate.infer.cases import parse_batch_cases, parse_single_case, run_optimization
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata
from plasma_surrogate.pipeline.runtime_context import (
    RuntimeContext, audit_data, build_feature_context, model_names,
    prepare_data, read_data, runtime_config,
)
from plasma_surrogate.preprocessing.split_plan import resolve_fit_split
from plasma_surrogate.train.execution import train_split
from plasma_surrogate.viz.runner import VizRunner


def prepare(ctx: RuntimeContext) -> dict:
    bundle = prepare_data(ctx)
    names = bundle.transforms.keys()
    return {
        "run_dir": str(ctx.run_dir), "n_cases": len(ctx.dataset.cases),
        "split_sizes": {name: {k: len(v) for k, v in bundle.split(name).items()} for name in names},
        "feature_hash": ctx.feature_meta["feature_hash"],
    }


def features(cfg: dict) -> dict[str, Any]:
    _, _, feature_meta = build_feature_context(runtime_config(cfg))
    run_dir = Path(cfg.get("run_dir", "runs/mainline"))
    cache_index = run_dir / "featurization" / "geometry_cache_index.json"
    skipped = feature_meta.get("status") == "skipped"
    payload = dict(feature_meta) if skipped else {
        "status": "succeeded",
        "feature_hash": str(feature_meta.get("feature_hash", "")),
        "cache_index": str(cache_index) if cache_index.exists() else "",
    }
    out_path = ArtifactStore(run_dir / "features").save_json("feature_meta.json", payload)
    return {
        "run_dir": str(run_dir),
        "feature_meta": str(out_path),
        **payload,
    }


def fit(ctx: RuntimeContext) -> dict:
    cfg, dataset, run_dir = ctx.cfg, ctx.dataset, ctx.run_dir
    if "eval_protocol" in cfg:
        from plasma_surrogate.benchmark.runner import BenchmarkRunner
        runner = BenchmarkRunner(cfg)
        if "sweep" in cfg:
            result = runner.run_sweep()
            return {
                "status": result.status, "summary": str(result.summary_path),
                "best_trial": result.best_trial, "locked_config": str(result.locked_config_path),
                "locked_leaderboard": str(result.locked_leaderboard_path),
            }
        result = runner.run(context=ctx)
        return {"leaderboard": str(result.leaderboard_path), "status": result.status,
                "invalid_models": result.invalid_models}
    names = model_names(cfg)
    bundle = prepare_data(ctx, reuse=True)
    model_name = names[0]
    split_name = resolve_fit_split(cfg.get("preprocessing", {}))
    geometry = ctx.geom_provider.get()
    metric_region = "all_domain" if geometry.domain_kind == "all_domain" else "plasma_only"
    result = train_split(
        bundle=bundle, dataset=dataset, run_cfg=cfg, model_name=model_name,
        model_dir=run_dir, split_name=split_name, geom_ctx=geometry,
        seed=int(cfg.get("seed", 0)), metric_region=metric_region,
    )
    split = bundle.split(split_name)
    targets = checkpoint_targets(result.checkpoint_meta, list(bundle.schemas["output_layout"]["vars"]))
    evaluation = evaluate_test_predictions(
        result.held_out_path, checkpoint_meta=result.checkpoint_meta,
        case_ids=split["test"], targets=targets, spatial_shape=dataset.shape,
    )
    ArtifactStore(run_dir / "eval").save_json("test_metrics.json", evaluation)
    return {
        "run_dir": str(run_dir), "model": model_name, "epochs": len(result.history),
        "split": split_name, "checkpoint_dir": str(run_dir / "checkpoints"),
        "test_metrics_valid": evaluation["validity_flags"]["target_metrics_valid"],
        "status": "succeeded" if evaluation["validity_flags"]["target_metrics_valid"] else "invalid",
    }


def predict(request: dict, config_dir: Path) -> dict[str, Any]:
    inf_cfg = request.get("inference", {})
    if not isinstance(inf_cfg, dict):
        raise ValueError("inference must be a mapping")
    supported = INFERENCE_OPTIONS | {"single", "batch", "optimize", "axis"}
    unknown = sorted(set(inf_cfg) - supported)
    if unknown:
        raise ValueError(f"inference has unsupported settings: {unknown}")
    operations = {name: inf_cfg[name] for name in ("single", "batch", "optimize") if name in inf_cfg}
    if not operations:
        raise ValueError("inference requires a single, batch, or optimize operation with explicit inputs")
    for name, options in operations.items():
        if not isinstance(options, dict):
            raise ValueError(f"inference.{name} must be a mapping")
        if "enabled" in options and not isinstance(options["enabled"], bool):
            raise ValueError(f"inference.{name}.enabled must be boolean")
    run_dir = Path(request.get("run_dir", "runs/mainline"))
    checkpoint_dir = resolve_checkpoint_dir(run_dir, request)
    options = {key: value for key, value in inf_cfg.items() if key in INFERENCE_OPTIONS}
    predictor = load_predictor({**request, "inference": options})
    output_dir = predictor.store.root
    checkpoint_meta = predictor.checkpoint_meta
    active = {name: dict(cfg) for name, cfg in operations.items() if cfg.get("enabled", True)}
    if "axis" in inf_cfg:
        for operation in active.values():
            operation.setdefault("axis", inf_cfg["axis"])
    inputs = dict(cond_schema=predictor.cond_schema, axis_schema=predictor.axis_schema,
                  config_dir=config_dir)
    results: dict[str, Any] = {}
    case_summary_rows = []
    if "single" in active:
        case = parse_single_case(active["single"], **inputs)
        result = predictor.predict(case.cond, geom=case.geom, axis=case.axis, save_outputs=True)
        results["single_qoi"] = result.qoi
        case_summary_rows.append(case_summary_row(role="single", case_id=case.case_id, result=result))
    if "batch" in active:
        batch = predictor.predict_batch(parse_batch_cases(active["batch"], **inputs))
        case_summary_rows.extend(batch)
        results["batch_count"] = len(batch)
    if "optimize" in active:
        results["optimize"] = run_optimization(predictor, active["optimize"])
        if (output_dir / "cases_summary.json").is_file():
            indexed = {row["case_key"] for row in case_summary_rows}
            trials = predictor.store.load_json("cases_summary.json")["cases"]
            case_summary_rows.extend(row for row in trials if row["case_key"] not in indexed)
    case_summary_paths = write_case_index(output_dir, case_summary_rows)
    if case_summary_paths is not None:
        results["cases_summary"] = {
            "csv": str(case_summary_paths[0]),
            "json": str(case_summary_paths[1]),
            "count": len(case_summary_rows),
        }
    inference_effective_meta = merge_effective_runtime_metadata(
        runtime_meta=predictor.input_mode_meta,
        dispatch_meta=checkpoint_meta,
    )
    operation_failed = any(isinstance(value, dict) and value.get("status") in {"failed", "invalid"}
                           for value in results.values())
    status = "failed" if operation_failed else ("succeeded" if results else "skipped")
    infer_summary = {
        **inference_effective_meta,
        "model_type": checkpoint_meta["model_type"],
        "checkpoint_dir": str(checkpoint_dir),
        "scaler_fit_split": checkpoint_meta.get("scaler_fit_split"),
        "weights_sha256": checkpoint_meta.get("weights_sha256"),
        "status": status,
        "result_keys": sorted(list(results.keys())),
        "inference_case_count": len(case_summary_rows),
    }
    if not results:
        infer_summary["skip_reason"] = "no inference operations enabled"
    infer_summary_path = predictor.store.save_json("summary.json", infer_summary)

    return {"run_dir": str(run_dir), "summary": str(infer_summary_path), "status": status, **results}


def evaluate(cfg: dict) -> dict[str, Any]:
    run_dir = Path(cfg.get("run_dir", "runs/mainline"))
    require_artifacts(run_dir, ["resolved_config.yaml"])
    evaluation = dict(cfg.get("evaluation", {}) or {})
    unknown = sorted(set(evaluation) - {"case_pairs", "predictions_path"})
    if unknown:
        raise ValueError(f"evaluation has unsupported settings: {unknown}")
    checkpoint_dir = resolve_checkpoint_dir(run_dir, cfg)
    default_checkpoint = checkpoint_dir == (run_dir / "checkpoints").resolve()
    checkpoint_meta = read_checkpoint_metadata(checkpoint_dir, verify_weights=True)
    bundle = RunBundleLoader.load(run_dir, load_model=False, load_case_features=False)
    input_mode_meta = _resolve_checkpoint_request(cfg, bundle, checkpoint_meta, "evaluate")
    eval_dir = (run_dir if default_checkpoint else checkpoint_dir.parent) / "eval"
    predictions = Path(evaluation.get("predictions_path", eval_dir / "test_predictions.npz"))
    if not predictions.is_file():
        hint = "Run fit to generate checkpoint-bound test pairs." if default_checkpoint else (
            "The benchmark can retain test fields with eval.save_test_predictions: true."
        )
        raise FileNotFoundError(
            f"Missing held-out predictions at {predictions}. "
            f"evaluation.predictions_path may select an existing archive. {hint}"
        )
    layout = bundle.schemas["output_layout"]
    targets = checkpoint_targets(checkpoint_meta, layout["vars"])
    split_name = checkpoint_meta["scaler_fit_split"]
    split = bundle.split(split_name)
    case_pairs = (
        validate_case_pairs(evaluation["case_pairs"], split["test"], config_key="evaluation.case_pairs")
        if "case_pairs" in evaluation else None
    )
    payload = evaluate_test_predictions(
        predictions,
        checkpoint_meta=checkpoint_meta,
        case_ids=split["test"],
        targets=targets,
        spatial_shape=tuple(layout["shape"][1:]),
        case_pairs=case_pairs,
    )
    valid = bool(payload["validity_flags"]["target_metrics_valid"])
    status = "succeeded" if valid else "invalid"
    payload["status"] = status
    payload["predictions_path"] = str(predictions)
    out_path = ArtifactStore(eval_dir).save_json("summary.json", {**payload, **input_mode_meta})
    return {
        "run_dir": str(run_dir),
        "summary": str(out_path),
        "status": status,
        "target_metrics_valid": valid,
        "predictions_path": str(predictions),
    }


def plot(cfg: dict) -> dict[str, Any]:
    """Render saved results with their own coordinates and domain."""
    run_dir = Path(cfg.get("run_dir", "runs/mainline"))
    checkpoint_dir = resolve_checkpoint_dir(run_dir, cfg)
    standalone = checkpoint_dir == (run_dir / "checkpoints").resolve()
    model_root = run_dir if standalone else checkpoint_dir.parent
    prediction_root = run_dir / "inference" if standalone else model_root / "predictions"
    viz = VizRunner(model_root / "viz")
    plots: list[str] = []
    history_path = model_root / "train/scalars/metrics.csv"
    if history_path.is_file():
        with history_path.open(encoding="utf-8", newline="") as stream:
            history = [{key: float(row[key]) for key in ("epoch", "train_loss", "val_loss")}
                       for row in csv.DictReader(stream)]
        if history:
            plots.append(str(viz.plot_loss_curve(history)))
    index = prediction_root / "cases_summary.json"
    if not index.is_file():
        return {"run_dir": str(run_dir), "plots": plots,
                "status": "succeeded" if plots else "skipped",
                "prediction_skip_reason": "No saved inference case index; run predict for the selected checkpoint."}
    checkpoint = read_checkpoint_metadata(checkpoint_dir, verify_weights=True)
    identity = ("model_id", "model_type", "weights_sha256", "preprocessing_hash", "scaler_fit_split", "prediction_config")
    cases = json.loads(index.read_text(encoding="utf-8"))["cases"]
    region_rows: list[dict[str, Any]] = []
    for case_index, row in enumerate(cases):
        references = row["artifacts"]
        paths = {key: (prediction_root / references[key]).resolve()
                 for key in ("fields_phys", "geometry", "metadata")}
        if any(not path.is_relative_to(prediction_root.resolve()) for path in paths.values()):
            raise ValueError("saved inference artifacts must be relative to their result directory")
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        if any(metadata.get(key) != checkpoint[key] for key in identity):
            raise ValueError("Saved prediction does not match the checkpoint. Run predict again before plotting.")
        with np.load(paths["geometry"], allow_pickle=False) as archive:
            mask = np.asarray(archive["mask_plasma"], dtype=np.float32) > 0.5
            coordinates = np.asarray(archive["coord_grid"])
            if coordinates.shape != (2, *mask.shape) or not np.isfinite(coordinates).all():
                raise ValueError("saved result coordinates must be finite and match its domain")
            distance = np.asarray(archive["distance_any"])
            bulk = np.asarray(archive["mask_bulk"], dtype=bool) if "mask_bulk" in archive else mask & (distance > 3.0)
        with np.load(paths["fields_phys"], allow_pickle=False) as archive:
            fields = {name: np.asarray(archive[name]) for name in archive.files}
        units = {target["id"]: target.get("units", "") for target in metadata.get("targets", [])}
        plot_targets = [target["id"] for target in metadata.get("targets", []) if target["id"] in fields] or list(fields)
        for target_index, name in enumerate(plot_targets):
            plots.append(str(viz.plot_field(
                fields[name], target=name, units=units.get(name, ""), mask=mask,
                rel_path=f"plots/case_{case_index:04d}/field_{target_index:03d}.png",
                coordinates=coordinates,
                coordinate_components=tuple(metadata.get("grid", {}).get("coord_components", ["x", "y"])),
                coordinate_units=metadata.get("grid", {}).get("coord_units", {}),
            )))
        roles = metadata.get("target_role_schema", {})
        density_key = optional_physics_target(
            "density", list(fields), target_role_schema=roles,
            symbols=inference_symbols(metadata["inference_options"]["ood"]),
        )
        if density_key is not None and metadata.get("domain_kind") != "all_domain":
            region_rows.append(build_region_metrics(
                case_key=str(row["case_key"]), density=fields[density_key][0], density_key=density_key,
                mask_plasma=mask, mask_bulk=bulk, mask_boundary=mask & ~bulk,
            ))
    viz.save_case_tables(cases, region_rows)
    summary = {"run_dir": str(run_dir), "checkpoint_dir": str(checkpoint_dir), "source": str(index),
               "case_count": len(cases), "plots": plots, "status": "succeeded"}
    viz.store.save_json("summary.json", summary)
    return summary

OPERATIONS = {
    "audit": audit_data,
    "features": features,
    "prepare": prepare,
    "fit": fit,
    "predict": predict,
    "evaluate": evaluate,
    "plot": plot,
}


def execute(command: str, config_path: str | Path) -> dict:
    """Use the same operations in a sequence or as individual commands."""
    cfg = read_config(config_path)
    if "benchmark" in cfg or "pipeline" in cfg:
        raise ValueError("Use models, eval_protocol and steps at the configuration root")
    steps = [command]
    if command == "run":
        compare = any(k in cfg for k in ("eval_protocol", "sweep", "eval")) or len(cfg.get("models", {})) > 1
        default = ["fit", "predict", "evaluate"] if "inference" in cfg and not compare else ["fit"]
        steps = cfg.get("steps", default)
    if not isinstance(steps, list) or not steps or any(s not in OPERATIONS for s in steps):
        raise ValueError(f"steps must be a nonempty list of operations in {list(OPERATIONS)}")
    if len(set(steps)) != len(steps):
        raise ValueError("steps cannot contain repeated operations")
    ctx = None
    results = {}
    status = "succeeded"
    for step in steps:
        fn = OPERATIONS[step]
        if step in {"audit", "prepare", "fit"}:
            if ctx is None:
                ctx = read_data(cfg)
            result = fn(ctx)
        else:
            result = predict(cfg, Path(config_path).resolve().parent) if step == "predict" else fn(cfg)
        if command != "run":
            return result
        results[step] = result
        if result.get("status") in {"invalid", "failed"}:
            status = result["status"]
            break
    return {"run_dir": cfg["run_dir"], "status": status, "results": results}
