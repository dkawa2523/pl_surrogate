"""Load a saved model and its actual fitted inputs without teacher data."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from plasma_surrogate.core.dataset_io import resolve_dataset_geometry_root
from plasma_surrogate.core.input_modes import (
    GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY, STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY,
    attach_runtime_schema_hashes, build_input_mode_effective_metadata,
    INPUT_MODE_EFFECTIVE_KEY, validate_runtime_metadata_contract,
)
from plasma_surrogate.core.model_input_policy import resolve_effective_input_mode_metadata_for_model
from plasma_surrogate.core.model_specs import normalize_model_name
from plasma_surrogate.core.run_bundle import RunBundle, RunBundleLoader, require_artifacts
from plasma_surrogate.data.geometry_provider import GeometryProviderLike, build_geometry_provider
from plasma_surrogate.features.geometry_feature_store import GeometryFeatureStore
from plasma_surrogate.infer.engine import Predictor
from plasma_surrogate.models.checkpoint import load_checkpoint, read_checkpoint_metadata

INFERENCE_OPTIONS = frozenset({
    "ood", "qoi", "postprocess", "diagnostics", "derived_fields", "derived_fields_strict", "poisson_refine",
})


def resolve_checkpoint_dir(run_dir: Path, options: dict[str, Any]) -> Path:
    checkpoint_ref = options.get("checkpoint_dir", "checkpoints")
    if not isinstance(checkpoint_ref, (str, Path)) or not str(checkpoint_ref).strip():
        raise ValueError("checkpoint_dir must be a nonempty directory path")
    return (run_dir / checkpoint_ref).resolve()


def load_predictor(
    request: dict[str, Any], *, output_dir: str | Path | None = None,
    geometry_provider: GeometryProviderLike | str | Path | None = None,
) -> Predictor:
    """Restore only artifacts needed by prediction, without loading teachers or case packs."""
    run_dir = Path(request.get("run_dir", "runs/mainline")).expanduser()
    checkpoint_dir = resolve_checkpoint_dir(run_dir, request)
    require_artifacts(run_dir, ["resolved_config.yaml", "preprocessing/schema.json"])
    require_artifacts(checkpoint_dir, ["meta.json", "weights.npz"])
    checkpoint_meta = read_checkpoint_metadata(checkpoint_dir)
    model = load_checkpoint(checkpoint_dir, metadata=checkpoint_meta)
    bundle = RunBundleLoader.load(run_dir, model=model, load_model=False, load_case_features=False)
    if output_dir is None:
        output_dir = (run_dir / "inference" if checkpoint_dir == (run_dir / "checkpoints").resolve()
                      else checkpoint_dir.parent / "predictions")
    if geometry_provider is None:
        dataset = {**bundle.cfg.get("dataset", {}), **request.get("dataset", {})}
        dataset_root = resolve_dataset_geometry_root(dataset, run_dir)
    elif isinstance(geometry_provider, (str, Path)):
        dataset_root = Path(geometry_provider).expanduser().resolve()
        geometry_provider = None
    else:
        dataset_root = None
    features = bundle.cfg.get("features", {})
    feature_store = GeometryFeatureStore(
        run_dir / "featurization", delta_bulk=float(features.get("delta_bulk", 3.0)),
        strict_hash_check=bool(features.get("cache", {}).get("strict_hash_check", True)),
    )
    return predictor_from_bundle(
        bundle, inference_cfg=request.get("inference", {}), dataset_root=dataset_root,
        feature_store=feature_store, output_dir=Path(output_dir).expanduser(), checkpoint_meta=checkpoint_meta,
        geometry_provider=geometry_provider, request=request,
    )


def predictor_from_bundle(
    bundle: RunBundle, *, inference_cfg: dict[str, Any], dataset_root: Path | None, output_dir: Path,
    checkpoint_meta: dict[str, Any], feature_store: GeometryFeatureStore | None = None,
    geometry_provider: GeometryProviderLike | None = None, request: dict[str, Any] | None = None,
) -> Predictor:
    if not isinstance(inference_cfg, dict):
        raise ValueError("inference engine options must be a mapping")
    unknown = sorted(set(inference_cfg) - INFERENCE_OPTIONS)
    if unknown:
        raise ValueError(f"inference has unsupported engine settings: {unknown}")
    input_mode_meta = _resolve_checkpoint_request(request or {}, bundle, checkpoint_meta, "infer")
    task = bundle.task_spec
    grid = task.grid_spec
    if geometry_provider is None:
        geometry_provider = build_geometry_provider(
            dataset_root, provider_mode=input_mode_meta[GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY],
            coord_grid_source=grid.coord_source, grid_shape=tuple(grid.shape),
            allow_full_domain=grid.domain_kind == "all_domain",
        )
    geometry = geometry_provider.get()
    if bundle.schemas.get("case_structure_feature_pack_meta", {}).get("case_varying_domain"):
        grid.verify_geometry(geometry, operation="infer")
    else:
        task.verify_base_geometry(geometry, operation="infer")
    prediction_cfg = checkpoint_meta["prediction_config"]
    phi_mode = str(prediction_cfg["phi_mode"])
    ood_cfg = dict(inference_cfg.get("ood", {}) or {})
    for key in ("qoi", "postprocess", "diagnostics", "derived_fields", "derived_fields_strict"):
        if key in inference_cfg:
            ood_cfg[key] = inference_cfg[key]
    spatial_transforms = bundle.spatial_transform_artifacts_for_checkpoint(checkpoint_meta)
    input_features = dict(prediction_cfg["input_features"])
    deeponet_head = None
    if phi_mode == "deeponet_poisson":
        deeponet_head = getattr(bundle.model, "poisson_head", None) or bundle.model
    predictor = Predictor(
        input_mode=input_mode_meta[INPUT_MODE_EFFECTIVE_KEY],
        model=bundle.model,
        cond_schema=bundle.cond_schema_obj(),
        axis_schema=bundle.axis_schema_obj(),
        geometry_provider=geometry_provider,
        output_dir=output_dir,
        transform_bundle=bundle.transform_bundle(checkpoint_meta["scaler_fit_split"]),
        cond_stats=bundle.transforms[checkpoint_meta["scaler_fit_split"]]["cond_scaler"]["cond_stats"],
        phi_mode=phi_mode,
        phi_hybrid_steps=int(prediction_cfg["phi_hybrid_steps"]),
        poisson_refine_iters=int(inference_cfg.get("poisson_refine", {}).get("iters", 0)),
        ood_cfg=ood_cfg,
        feature_store=feature_store,
        coord_feature_scaler=spatial_transforms["coord_feature_scaler"],
        coord_feature_pack=bundle.schemas.get("coord_feature_pack"),
        coord_distance_transform_stats=spatial_transforms["distance_transform_stats"],
        input_mode_meta=input_mode_meta,
        checkpoint_meta=checkpoint_meta,
        target_role_schema=bundle.schemas.get("target_role_schema", {}),
        static_spatial_feature_pack=bundle.schemas.get("static_spatial_feature_pack"),
        case_structure_feature_pack_meta=bundle.schemas.get("case_structure_feature_pack_meta"),
        structure_descriptor_pack_meta=bundle.schemas.get("structure_descriptor_pack_meta"),
        deeponet_head=deeponet_head,
        grid_input_features_cfg=input_features,
    )
    declared_fields = dict(bundle.schemas.get("case_structure_feature_pack_meta", {}).get("case_input_fields", {}))
    spatial_channels = predictor.spatial_channels
    predictor.result_metadata = {
        "grid": bundle.task_spec.to_dict()["grid_spec"],
        "inputs": {
            "conditions": list(predictor.cond_schema.order),
            "spatial_channels": list(spatial_channels),
            "case_input_fields": {
                name: units for name, units in declared_fields.items() if name in spatial_channels
            },
            "structure_adapter": checkpoint_meta.get("structure_adapter_mode_effective", "none"),
            "descriptor_profile": checkpoint_meta.get("descriptor_profile", "none"),
        },
        "targets": [{"id": name, "units": bundle.task_spec.units.get(name, "")}
                    for name in bundle.schemas["output_layout"]["vars"]],
        "model_id": checkpoint_meta["model_id"],
        "model_type": checkpoint_meta["model_type"],
        "weights_sha256": checkpoint_meta["weights_sha256"],
        "scaler_fit_split": checkpoint_meta["scaler_fit_split"],
        "preprocessing_hash": checkpoint_meta["preprocessing_hash"],
        "derived_coordinate_system": "grid_index",
        "target_role_schema": bundle.schemas.get("target_role_schema", {}),
        "prediction_config": checkpoint_meta["prediction_config"],
        "inference_options": {"ood": dict(predictor.ood_cfg), "poisson_refine_iters": predictor.poisson_refine_iters},
    }
    return predictor


def _resolve_checkpoint_request(
    request_cfg: dict[str, Any], bundle: RunBundle, checkpoint_meta: dict[str, Any], operation: str
) -> dict[str, Any]:
    missing = [key for key in ("model_id", "prediction_config", "preprocessing_hash", "scaler_fit_split") if not checkpoint_meta.get(key)]
    if missing:
        raise ValueError(f"{operation}: checkpoint metadata is missing required fields: {missing}")
    model_name = normalize_model_name(checkpoint_meta["model_type"])
    if "model" in request_cfg:
        raise ValueError(f"{operation}: use models for named model settings")
    if "models" in request_cfg:
        models = request_cfg["models"]
        if not isinstance(models, dict) or not all(isinstance(entry, dict) for entry in models.values()):
            raise ValueError(f"{operation}: models must map run names to model options")
        name = checkpoint_meta["model_id"]
        requested = models.get(name)
        if requested is None or normalize_model_name(requested.get("kind", name)) != model_name:
            raise ValueError(f"{operation}: models {list(models)!r} does not match checkpoint {name!r} ({model_name})")
        for key in ("phi_mode", "phi_hybrid_steps"):
            if key in requested and requested[key] != checkpoint_meta["prediction_config"][key]:
                raise ValueError(f"{operation}: models.{name}.{key} differs from the checkpoint")
    cfg = {**bundle.cfg, **request_cfg}
    runtime = dict(cfg.get("runtime", {}) or {})
    structure = dict(runtime.get("structure", {}) or {})
    saved_adapter = checkpoint_meta.get(STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY)
    if str(structure.get("adapter_mode", "auto")).strip().lower() == "auto" and saved_adapter:
        cfg["runtime"] = {**runtime, "structure": {**structure, "adapter_mode": saved_adapter}}
    meta = attach_runtime_schema_hashes(
        build_input_mode_effective_metadata(cfg), schema_hashes=bundle.verified_schema_hashes()
    )
    meta = resolve_effective_input_mode_metadata_for_model(model_name=model_name, input_mode_meta=meta)
    validate_runtime_metadata_contract(request_meta=meta, checkpoint_meta=checkpoint_meta, context=operation)
    expected = checkpoint_meta["preprocessing_hash"]
    if bundle.preprocessing_hash(checkpoint_meta["scaler_fit_split"]) != expected:
        raise ValueError(f"{operation}: preprocessing schemas, features or transforms do not match the checkpoint")
    return meta


