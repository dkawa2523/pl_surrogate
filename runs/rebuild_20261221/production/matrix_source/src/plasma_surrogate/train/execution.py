"""Train and save one model on one preprocessing-owned split.

Entry points choose the model, split and output location.  This module owns
the fitted inputs, numerical lane, physical predictions and saved identity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from plasma_surrogate.core.boundary_distance import boundary_distance_channels_from_loss_cfg
from plasma_surrogate.core.cond_utils import build_cond_matrix_with_axis
from plasma_surrogate.core.input_modes import (
    DESCRIPTOR_PROFILE_KEY,
    GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY,
    INPUT_MODE_EFFECTIVE_KEY,
    STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY,
    attach_runtime_schema_hashes,
    build_input_mode_effective_metadata,
)
from plasma_surrogate.core.model_input_policy import resolve_effective_input_mode_metadata_for_model
from plasma_surrogate.core.model_specs import get_model_spec
from plasma_surrogate.core.physics_contract import build_physics_cfg
from plasma_surrogate.core.run_bundle import RunBundle
from plasma_surrogate.core.target_roles import optional_physics_target
from plasma_surrogate.data.case_record import GridDataset, split_case_indices
from plasma_surrogate.data.grid_fields import assemble_grid_targets
from plasma_surrogate.data.geometry_provider import build_geometry_provider
from plasma_surrogate.eval.held_out import checkpoint_targets, save_test_predictions
from plasma_surrogate.eval.metrics import r2_by_var, rmse_by_var
from plasma_surrogate.eval.spatial_geometry import resolve_evaluation_spatial_geometry
from plasma_surrogate.models.checkpoint import read_checkpoint_metadata, save_checkpoint
from plasma_surrogate.models._config import checked_config
from plasma_surrogate.models.heads.plasma_head import PlasmaHead
from plasma_surrogate.preprocessing.scalers import TransformBundle
from plasma_surrogate.train.loss_protocols import resolve_loss_protocol
from plasma_surrogate.train.model_artifacts import merge_checkpoint_dispatch_metadata
from plasma_surrogate.train.model_dispatch import TrainDispatchContext, TrainDispatchResult, run_model_train_predict


def _family_defaults(cfg: dict, model_name: str) -> dict:
    prefix = f"models.{model_name}"
    if model_name == "coord_mlp_siren":
        cfg.setdefault("epochs", 160)
        cfg.setdefault("lr", 3e-4)
    elif model_name == "coord_mlp_pod_residual":
        cfg.setdefault("epochs", 100)
        cfg.setdefault("lr", 6e-4)
    elif model_name != "deeponet_pod":
        return cfg

    optimizer = checked_config(cfg.get("optimizer"), path=f"{prefix}.optimizer")
    optimizer.setdefault("type", "adamw")
    optimizer.setdefault("schedule", "cosine")
    optimizer.setdefault("warmup_epochs", 20 if model_name == "coord_mlp_siren" else 10)
    selection = checked_config(cfg.get("selection"), path=f"{prefix}.selection")
    selection.setdefault("mode", "best_val_loss")
    return {**cfg, "optimizer": optimizer, "selection": selection}


def build_training_geometry(*, bundle: RunBundle, dataset: GridDataset, run_cfg: dict[str, Any]) -> Any:
    """Load the reference geometry declared by the fitted grid."""
    grid = bundle.task_spec.grid_spec
    runtime = build_input_mode_effective_metadata(run_cfg)
    provider = build_geometry_provider(
        dataset.geometry_root,
        provider_mode=runtime[GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY],
        coord_grid_source=grid.coord_source,
        grid_shape=tuple(grid.shape),
        allow_full_domain=getattr(grid, "domain_kind", "plasma") == "all_domain",
    )
    geometry = provider.get()
    bundle.task_spec.verify_base_geometry(geometry, operation="train")
    return geometry


def _assemble_training_targets(
    cases: list[dict[str, Any]],
    output_layout: dict[str, Any],
    transforms: TransformBundle,
    *,
    evaluate_test: bool,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Keep physical truth only when test evaluation needs it.

    Fitted field transforms act independently on each value.  For deferred test
    evaluation, assembling and transforming one case at a time therefore keeps
    exactly the same scaled targets without another full physical target stack.
    The dataset's original physical arrays remain unchanged.
    """
    if evaluate_test:
        physical = assemble_grid_targets(cases, output_layout)
        return physical, transforms.transform_fields(physical)

    # Reuse the assembler's layout validation, including for an empty case list.
    shape = assemble_grid_targets([], output_layout).shape[1:]
    scaled = np.empty((len(cases), *shape), dtype=np.float32)
    for index, case in enumerate(cases):
        physical_case = assemble_grid_targets([case], output_layout)
        scaled[index:index + 1] = transforms.transform_fields(physical_case)
    return None, scaled


def train_split(
    *,
    bundle: RunBundle,
    dataset: GridDataset,
    run_cfg: dict[str, Any],
    model_name: str,
    model_dir: Path,
    split_name: str,
    geom_ctx: Any,
    seed: int,
    metric_region: str = "plasma_only",
    retain_test_predictions: bool = True,
    evaluate_test: bool = True,
    config_base_dir: Path | None = None,
) -> TrainDispatchResult:
    """Train/select one fitted split, optionally deferring test prediction and evaluation."""
    if not isinstance(evaluate_test, bool):
        raise ValueError("train_split.evaluate_test must be a boolean")
    model_id = model_name
    selected_cfg = dict(run_cfg["models"][model_id])
    model_name = get_model_spec(selected_cfg.pop("kind", model_id)).name
    train_cfg = checked_config(run_cfg.get("train"), path="train", allowed={
        "epochs", "lr", "loss", "curriculum", "physics", "optimizer_contract", "unet_like",
    })
    phi_mode = str(selected_cfg.pop("phi_mode", "direct"))
    phi_hybrid_steps = int(selected_cfg.pop("phi_hybrid_steps", 1))
    selected_cfg = _family_defaults(selected_cfg, model_name)
    selected_cfg.setdefault("epochs", train_cfg.get("epochs", 20))
    selected_cfg.setdefault("lr", train_cfg.get("lr", 1e-3))
    split = bundle.split(split_name)
    case_ids = [str(case["case_id"]) for case in dataset.cases]
    tr, va, te = split_case_indices(split, dict(zip(case_ids, range(len(case_ids)))), split_name=split_name)
    transforms = bundle.transform_bundle(split_name)
    spatial_transforms = bundle.spatial_transform_artifacts_for_checkpoint({"scaler_fit_split": split_name})
    y_vars = list(bundle.schemas["output_layout"]["vars"])
    y_phys, y_scaled = _assemble_training_targets(
        dataset.cases, bundle.schemas["output_layout"], transforms, evaluate_test=evaluate_test,
    )
    cond = transforms.transform_cond(build_cond_matrix_with_axis(
        dataset.cases, bundle.cond_schema_obj(), bundle.axis_schema_obj()
    ))
    target_roles = dict(bundle.schemas.get("target_role_schema", {}))
    loss_cfg = resolve_loss_protocol(dict(train_cfg.get("loss", {})), target_role_schema=target_roles)
    physics_cfg = build_physics_cfg(
        raw_cfg=train_cfg.get("physics", {}), geom_ctx=geom_ctx, default_enabled=False,
        default_primary_qoi_key=str(run_cfg.get("boundary_operator", {}).get("primary_qoi_key", "Gamma_i")),
    )
    physics_cfg["target_role_schema"] = target_roles
    plasma_loss = str(loss_cfg.get("supervised", {}).get("mask", "none")).lower() == "plasma_only"
    if getattr(geom_ctx, "domain_kind", "plasma") == "all_domain":
        if plasma_loss:
            raise ValueError("train.loss.supervised.mask=plasma_only requires a declared plasma domain")
        if metric_region == "plasma_only":
            raise ValueError("plasma_only evaluation requires a declared plasma domain")
    input_meta = resolve_effective_input_mode_metadata_for_model(
        model_name=model_name,
        input_mode_meta=attach_runtime_schema_hashes(
            build_input_mode_effective_metadata(run_cfg), schema_hashes=bundle.verified_schema_hashes()
        ),
    )
    dispatch = run_model_train_predict(TrainDispatchContext(
        run_cfg=run_cfg, options=selected_cfg,
        prediction_config={"phi_mode": phi_mode, "primary_qoi_key": physics_cfg.get("boundary_operator", {}).get("primary_qoi_key", "Gamma_i")},
        model_name=model_name, model_dir=Path(model_dir), seed=int(seed),
        n_cases=len(dataset.cases), h=int(dataset.shape[0]), w=int(dataset.shape[1]), y_vars=y_vars,
        cond_scaled=cond, y=y_phys, y_scaled=y_scaled, tr=tr, va=va, te=te,
        transforms=transforms, physics_cfg=physics_cfg, geom_ctx=geom_ctx,
        deeponet_index=dict(bundle.schemas.get("deeponet_index", {})),
        deeponet_index_meta=dict(bundle.schemas.get("deeponet_index_meta", {})),
        deeponet_poisson_index=dict(bundle.schemas.get("deeponet_poisson_head_index", {})),
        deeponet_poisson_meta=dict(bundle.schemas.get("deeponet_poisson_head_meta", {})),
        deeponet_boundary_index=dict(bundle.schemas.get("deeponet_boundary_operator_index", {})),
        deeponet_boundary_meta=dict(bundle.schemas.get("deeponet_boundary_operator_meta", {})),
        evaluate_test=evaluate_test,
        config_base_dir=config_base_dir, loss_cfg=loss_cfg, curriculum_cfg=dict(train_cfg.get("curriculum", {})),
        supervised_mask=np.asarray(geom_ctx.mask_plasma, dtype=np.float32) if plasma_loss else None,
        supervised_distance=np.asarray(geom_ctx.distance_any, dtype=np.float32) if plasma_loss else None,
        coord_feature_pack=bundle.schemas.get("coord_feature_pack"),
        static_spatial_feature_pack=bundle.schemas.get("static_spatial_feature_pack"),
        case_structure_feature_pack=bundle.schemas.get("case_structure_feature_pack"),
        coord_feature_scaler=spatial_transforms["coord_feature_scaler"],
        coord_distance_transform_stats=spatial_transforms["distance_transform_stats"],
        structure_descriptor_pack=bundle.schemas.get("structure_descriptor_pack"), case_ids=case_ids,
        input_mode_effective=input_meta[INPUT_MODE_EFFECTIVE_KEY],
        structure_adapter_mode_effective=input_meta[STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY],
        structure_descriptor_profile_effective=input_meta.get(DESCRIPTOR_PROFILE_KEY, "none"),
    ))
    potential = None
    if evaluate_test:
        potential = optional_physics_target(
            "potential", list(dispatch.pred_eval), symbols=physics_cfg.get("symbols"), target_role_schema=target_roles,
        )
        if phi_mode != "direct":
            if geom_ctx is None or potential is None:
                raise ValueError(f"model.phi_mode={phi_mode!r} requires geometry and a unique potential target")
            head = getattr(dispatch.model, "poisson_head", None) or dispatch.model
            def inverse_potential(values: np.ndarray) -> np.ndarray:
                return transforms.inverse_field_dict({potential: values})[potential]
            fields, auxiliary = PlasmaHead(mode=phi_mode, jacobi_iters=phi_hybrid_steps).apply(
                dispatch.pred_eval, geom_ctx=geom_ctx, potential_key=potential,
                deeponet_head=head if phi_mode == "deeponet_poisson" else None,
                cond_vec=cond[te], rho_eff_model=dispatch.pred_eval.get("rho_eff"),
                inverse_potential=inverse_potential if phi_mode == "deeponet_poisson" else None,
            )
            dispatch.pred_eval = {**fields, **{key: value for key, value in auxiliary.items() if key not in fields}}
        expected_shape = (len(te), 1, *dataset.shape)
        if not dispatch.true_eval:
            raise ValueError("training requires at least one held-out target field")
        for target, truth in dispatch.true_eval.items():
            prediction = dispatch.pred_eval.get(target)
            if prediction is None or np.shape(truth) != expected_shape or np.shape(prediction) != expected_shape:
                raise ValueError(
                    f"held-out field {target!r} must match ordered cases and grid {expected_shape}; "
                    f"truth={np.shape(truth)}, prediction={np.shape(prediction)}"
                )
        dispatch.evaluation_geometry = resolve_evaluation_spatial_geometry(
            dataset_case_ids=tuple(case_ids), spatial_shape=dataset.shape, geom_ctx=geom_ctx,
            eval_indices=te, metric_mask_enabled=metric_region == "plasma_only",
            case_structure_feature_pack=bundle.schemas.get("case_structure_feature_pack"),
            static_spatial_feature_pack=bundle.schemas.get("static_spatial_feature_pack"),
            coord_feature_pack=bundle.schemas.get("coord_feature_pack"),
            boundary_distance_channels=boundary_distance_channels_from_loss_cfg(loss_cfg),
        )
        dispatch.metrics = rmse_by_var(dispatch.true_eval, {key: dispatch.pred_eval[key] for key in dispatch.true_eval})
        dispatch.r2_scores = r2_by_var(dispatch.true_eval, {key: dispatch.pred_eval[key] for key in dispatch.true_eval})
    dispatch.prediction_config = {
        "phi_mode": phi_mode, "phi_hybrid_steps": phi_hybrid_steps,
        "input_features": dict(selected_cfg.get("input_features", {})),
    }
    dispatch.extra_artifacts["resolved_train_config"] = selected_cfg
    dispatch.test_case_ids = tuple(split["test"])
    dispatch.extra_artifacts["effective_seed"] = int(seed)
    checkpoint_meta = merge_checkpoint_dispatch_metadata(runtime_meta=input_meta, dispatch_meta=dispatch.extra_artifacts)
    training_run_id = uuid4().hex
    checkpoint_meta.update(
        model_id=model_id, training_run_id=training_run_id,
        scaler_fit_split=split_name, scaler_train_only=True,
        preprocessing_hash=bundle.preprocessing_hash(split_name), prediction_config=dispatch.prediction_config,
        resolved_train_config=selected_cfg, effective_seed=int(seed),
        test_evaluation=dict(dispatch.extra_artifacts["test_evaluation"]),
    )
    checkpoint_dir = save_checkpoint(dispatch.model, Path(model_dir) / "checkpoints", extra_meta=checkpoint_meta)
    dispatch.checkpoint_meta = read_checkpoint_metadata(checkpoint_dir)
    if dispatch.checkpoint_meta.get("training_run_id") != training_run_id:
        raise ValueError(f"Checkpoint at {checkpoint_dir} was replaced by another training run")
    if evaluate_test and retain_test_predictions:
        targets = checkpoint_targets(dispatch.checkpoint_meta, y_vars)
        dispatch.held_out_path = save_test_predictions(
            Path(model_dir) / "eval", checkpoint_meta=dispatch.checkpoint_meta,
            case_ids=split["test"], targets=targets, true_eval=dispatch.true_eval, pred_eval=dispatch.pred_eval,
            mask_plasma=dispatch.evaluation_geometry.mask_plasma, metric_region=metric_region, potential_key=potential,
        )
    return dispatch
