"""Shared runtime context builders for CLI workflows."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from plasma_surrogate.core.data_cleaning_audit import run_data_audit
from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.core.model_specs import get_model_spec
from plasma_surrogate.core.model_input_policy import resolve_effective_input_mode_metadata_for_model
from plasma_surrogate.core.task_spec import write_run_metadata
from plasma_surrogate.data.grid_fields import grid_target_names
from plasma_surrogate.preprocessing.runner import PreprocessRunner
from plasma_surrogate.preprocessing.spatial_features import resolve_shared_distance_transform_cfg
from plasma_surrogate.benchmark.planning import protocol_axes
from plasma_surrogate.core.dataset_io import load_dataset, resolve_dataset_geometry_root
from plasma_surrogate.core.feature_cache import prepare_feature_cache
from plasma_surrogate.core.synthetic_data import materialize_synthetic_geometry
from plasma_surrogate.core.input_modes import (
    GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY,
    build_input_mode_effective_metadata,
    normalize_input_mode_cfg,
    validate_input_mode_cfg,
)
from plasma_surrogate.core.run_bundle import RunBundle, RunBundleLoader
from plasma_surrogate.preprocessing.split_plan import SplitPlanBuilder, resolve_fit_split
from plasma_surrogate.preprocessing.runner import allows_full_domain_geometry
from plasma_surrogate.data.case_record import GridDataset
from plasma_surrogate.data.geometry_provider import build_geometry_provider
from plasma_surrogate.features.geometry_feature_store import GeometryFeatureStore, hash_array, hash_json


@dataclass
class RuntimeContext:
    cfg: dict[str, Any]
    run_dir: Path
    dataset: GridDataset
    axis_mode: str
    feature_store: GeometryFeatureStore | None = None
    feature_meta: dict[str, Any] = field(default_factory=dict)
    bundle: RunBundle | None = None
    geom_provider: Any = None
    audit: dict | None = None


def runtime_config(cfg: dict[str, Any]) -> dict[str, Any]:
    obsolete = {"benchmark", "model", "profile", "output_dir", "split", "axis_mode", "guardrails", "effective_steps_floor"} & cfg.keys()
    if obsolete:
        raise ValueError(f"Unsupported settings {sorted(obsolete)}. Use run_dir, models and preprocessing.split")
    if (cfg.get("cv") or {}).get("enabled"):
        raise ValueError("cv.enabled is unsupported: each fold requires train-only transformations")
    cfg_norm = normalize_input_mode_cfg(cfg)
    validate_input_mode_cfg(cfg_norm)
    return cfg_norm


def _resolve_axis_mode(cfg: dict[str, Any], *, fallback: str = "steady") -> str:
    pre_cfg = cfg.get("preprocessing", {})
    axis_schema_cfg = pre_cfg.get("axis_schema", {})
    if "mode" in axis_schema_cfg:
        return str(axis_schema_cfg["mode"])
    ds_cfg = cfg.get("dataset", {})
    return str(ds_cfg.get("axis_mode", fallback))


def read_data(cfg: dict[str, Any]) -> RuntimeContext:
    """Load only the declared values. Feature preparation follows the audit."""
    cfg = runtime_config(cfg)
    root = Path(cfg["run_dir"])
    if "models" in cfg and (len(cfg["models"]) > 1 or "eval" in cfg or "sweep" in cfg):
        cfg.setdefault("eval_protocol", {"mode": "single"})
    dataset = load_dataset(cfg, root, materialize=False)
    return RuntimeContext(cfg, root, dataset, _resolve_axis_mode(cfg))


def model_names(cfg: dict[str, Any]) -> list[str]:
    models = cfg.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("models must map each run name to its model options")
    mode = build_input_mode_effective_metadata(cfg)
    for name, options in models.items():
        if not isinstance(name, str) or not name.isidentifier() or not isinstance(options, dict):
            raise ValueError(f"models.{name} requires an identifier and a mapping of options")
        kind = get_model_spec(options.get("kind", name)).name
        resolve_effective_input_mode_metadata_for_model(model_name=kind, input_mode_meta=mode)
    return list(models)


def _declared_feature_grid_shape(
    cfg: dict[str, Any], geometry_root: Path, coord_source: str
) -> tuple[int, int] | None:
    """Read grid support from its declaration or coordinate assets, not teachers."""
    declared = dict(cfg.get("task_spec", {}).get("grid_spec", {})).get("shape")
    if declared is not None:
        if (not isinstance(declared, (list, tuple)) or len(declared) != 2
                or any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in declared)):
            raise ValueError("task_spec.grid_spec.shape must contain two positive integers")
        return tuple(declared)
    for root in (geometry_root, geometry_root / "geometry"):
        if coord_source == "coord_grid" and (root / "coord_grid.npy").is_file():
            coordinates = np.load(root / "coord_grid.npy", allow_pickle=False, mmap_mode="r")
            if coordinates.ndim == 3 and coordinates.shape[0] == 2:
                return tuple(coordinates.shape[1:])
            if coordinates.ndim == 3 and coordinates.shape[-1] == 2:
                return tuple(coordinates.shape[:2])
            raise ValueError("preprocessing.coord_grid_source=coord_grid requires [2,H,W] or [H,W,2] coordinates")
        if coord_source == "rz_linear" and all((root / name).is_file() for name in ("r_coords.npy", "z_coords.npy")):
            r = np.load(root / "r_coords.npy", allow_pickle=False, mmap_mode="r")
            z = np.load(root / "z_coords.npy", allow_pickle=False, mmap_mode="r")
            return int(z.size), int(r.size)
    return None


def build_feature_context(cfg: dict, dataset: GridDataset | None = None):
    """Use the declared grid for feature-only requests and the loaded grid for training."""
    run_dir = Path(cfg.get("run_dir", "runs/mainline"))
    input_mode_meta = build_input_mode_effective_metadata(cfg)
    pre_cfg = dict(cfg.get("preprocessing", {}))
    feature_profile = str(input_mode_meta.get("structure_feature_profile_effective", "none"))
    descriptor_profile = str(input_mode_meta.get("descriptor_profile", "none"))
    full_domain = allows_full_domain_geometry(
        pre_cfg, feature_profile=feature_profile, descriptor_profile=descriptor_profile,
    )
    if (dataset is None and full_domain and not bool(dict(pre_cfg.get("coord_features", {})).get("enabled", False))
            and feature_profile == "none" and descriptor_profile == "none" and not cfg.get("features")):
        return None, None, {
            "status": "skipped",
            "reason": "No spatial features or domain-restricted preprocessing are requested.",
        }
    if cfg["dataset"]["type"] == "synthetic":
        materialize_synthetic_geometry(cfg["dataset"], run_dir)
    provider_mode = str(input_mode_meta.get(GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY, "fixed"))
    coord_source = str(pre_cfg.get("coord_grid_source", "normalized"))
    geometry_root = dataset.geometry_root if dataset else resolve_dataset_geometry_root(cfg["dataset"], run_dir)
    grid_shape = dataset.shape if dataset else _declared_feature_grid_shape(cfg, geometry_root, coord_source)
    if (full_domain and provider_mode == "fixed" and grid_shape is None
            and not any((root / "mask_plasma.npy").is_file() for root in (geometry_root, geometry_root / "geometry"))):
        raise ValueError(
            "feature requires task_spec.grid_spec.shape or the declared coordinate arrays "
            "when spatial features are requested without shared plasma geometry"
        )
    geometry_provider = build_geometry_provider(
        geometry_root,
        provider_mode=provider_mode, coord_grid_source=coord_source,
        grid_shape=grid_shape,
        allow_full_domain=full_domain,
    )
    feature_store, feature_meta = prepare_feature_cache(
        run_root=run_dir,
        geometry_provider=geometry_provider,
        features_cfg=cfg.get("features", {}),
        axis_mode=_resolve_axis_mode(cfg),
        axis_value=0.0,
        geom_ref={"geom_id": "default"},
    )
    return geometry_provider, feature_store, feature_meta


def preprocessing_source_hash(ctx: RuntimeContext) -> str:
    """Identify the loaded cases and shared geometry used by preprocessing."""
    dataset = ctx.dataset
    cases: list[dict[str, Any]] = []
    structure_hashes: dict[Path, str] = {}
    for case in dataset.cases:
        metadata = {key: value for key, value in case.items() if key != "y"}
        structure = case.get("structure_npz")
        if structure:
            path = Path(structure).resolve()
            if path not in structure_hashes:
                with path.open("rb") as f:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        digest.update(chunk)
                structure_hashes[path] = digest.hexdigest()
            metadata["structure_hash"] = structure_hashes[path]
        cases.append({**metadata, "targets": {name: hash_array(values) for name, values in case["y"].items()}})
    return hash_json({
        "cases": cases,
        "cond_order": dataset.cond_order,
        "shape": dataset.shape,
        "geometry_source_hash": ctx.feature_meta["source_hash"],
    })


def audit_data(ctx: RuntimeContext) -> dict:
    if ctx.audit is not None:
        return ctx.audit
    run_dir = ctx.run_dir
    dataset = ctx.dataset
    y_vars = grid_target_names(dataset.cases)
    audit = run_data_audit(
        cases=dataset.cases,
        cond_order=dataset.cond_order,
        axis_mode=ctx.axis_mode,
        required_outputs=y_vars,
        axis_unit=ctx.cfg.get("preprocessing", {}).get("axis_schema", {}).get("unit"),
    )
    report_path = ArtifactStore(run_dir / "data_cleaning").save_json("report.json", audit)
    ctx.audit = {"run_dir": str(run_dir), "n_cases": len(dataset.cases),
                 "report": str(report_path), "status": audit["status"]}
    return ctx.audit


def prepare_data(ctx: RuntimeContext, *, reuse: bool = False) -> RunBundle:
    """One preprocessing boundary for single models, comparisons and searches."""
    if ctx.bundle is not None:
        return ctx.bundle
    cfg, dataset, root = ctx.cfg, ctx.dataset, ctx.run_dir
    if not reuse:
        (root / "resolved_config.yaml").unlink(missing_ok=True)
    report = audit_data(ctx)
    if report["status"] == "invalid":
        raise ValueError(f"dataset audit failed; see {report['report']}")
    ctx.geom_provider, ctx.feature_store, ctx.feature_meta = build_feature_context(cfg, dataset)
    pre = dict(cfg.get("preprocessing", {}))
    splits = protocol_axes(cfg).split_names if "eval_protocol" in cfg else (resolve_fit_split(pre),)
    models = cfg.get("models", {})
    kinds = [get_model_spec(models[name].get("kind", name)).name for name in model_names(cfg)] if models else []
    if "deeponet_plasma" in kinds and "eval_protocol" in cfg:
        _operator_sampling(pre, dataset.shape, cfg)
    distance = resolve_shared_distance_transform_cfg(
        models, scaling_enabled=bool(pre.get("coord_features", {}).get("scaling", {}).get("enabled", False)),
    )
    source = hash_json({
        "dataset": preprocessing_source_hash(ctx), "sampling": pre.get("sampling"), "distance": distance,
    })
    resolved = {**cfg, "preprocessing_source_hash": source}
    cached = reuse and (root / "resolved_config.yaml").is_file()
    if cached:
        bundle = RunBundleLoader.load(root, load_model=False)
        for key in ("dataset", "preprocessing", "features", "runtime", "eval_protocol", "task_spec"):
            if cfg.get(key, {}) != bundle.cfg.get(key, {}):
                raise ValueError(f"{key} differs from the saved preprocessing configuration; run prepare again")
        if source != bundle.cfg["preprocessing_source_hash"]:
            raise ValueError("Dataset or base geometry differs, or model sampling or distance scaling changed; run prepare again")
    else:
        pre["cond_order"] = dataset.cond_order
        pre["grid_spec"] = cfg.get("task_spec", {}).get("grid_spec", {})
        pre["axis_schema"] = {"mode": ctx.axis_mode, "harmonics": 1, **pre.get("axis_schema", {})}
        pre["featurization_root"] = str(root / "featurization")
        scalers = dict(pre.get("scalers", {}))
        scalers.setdefault("fit_split", splits[0])
        if scalers["fit_split"] not in splits:
            raise ValueError(f"preprocessing.scalers.fit_split must be one of {splits}")
        pre["scalers"] = scalers
        runner = PreprocessRunner(
            pre, root / "preprocessing",
            runtime_cfg=cfg.get("runtime", {}), coord_distance_transform_cfg=distance,
        )
        runner.run(cases=dataset.cases, geometry_root=dataset.geometry_root,
                   target_metadata=dataset.target_metadata, split_names=splits)
        write_run_metadata(root, resolved)
        bundle = RunBundleLoader.load(root, load_model=False)
    bundle.task_spec.verify_base_geometry(ctx.geom_provider.get(), operation="prepare")
    fixed = pre.get("split", {}).get("fixed_interp") or {}
    for split in splits:
        membership = bundle.split(split)
        if cached and split == "interp" and fixed.get("path"):
            # The YAML can be unchanged while the external partition has been replaced.
            plan = SplitPlanBuilder(pre["split"])
            case_ids = [str(case["case_id"]) for case in dataset.cases]
            if plan.fixed_interp(case_ids=case_ids) != membership:
                raise ValueError("preprocessing.split.fixed_interp.path membership changed; run prepare again")
    if cached and bundle.cfg != resolved:
        write_run_metadata(root, resolved)
        bundle.cfg = resolved
    ctx.bundle = bundle
    return bundle


def _operator_sampling(pre, shape, cfg):
    size = shape[0] * shape[1]
    sampling = dict(pre.get("sampling", {}))
    options = dict(sampling.get("deeponet", {}))
    seed = int(options.get("seed", cfg.get("seed", 0)))
    tasks = dict(options.get("tasks", {}))
    tasks.setdefault("poisson_head", {"n_sensors": min(32, size), "n_queries": size, "seed": seed})
    tasks.setdefault("boundary_operator", {
        "n_sensors": min(64, size), "n_queries": min(64, size), "seed": seed + 1,
        "primary_qoi_key": cfg.get("boundary_operator", {}).get("primary_qoi_key", "Gamma_i"),
    })
    sampling["deeponet"] = {"enabled": True, "seed": seed, "n_sensors": min(32, size),
                            "n_queries": min(64, size), **options, "tasks": tasks}
    pre["sampling"] = sampling
