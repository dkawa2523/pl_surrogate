"""Grid-family train/eval lane for shared model dispatch."""

from __future__ import annotations

import copy
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from plasma_surrogate.models._config import checked_config

from plasma_surrogate.core.model_specs import get_model_spec
from plasma_surrogate.models.factory import build_model_from_name
from plasma_surrogate.models.deeponet.pod_deeponet_torch import fit_pod_basis_from_targets
from plasma_surrogate.models.heads.role_grouped import (
    is_grouped_output_head_mode,
)
from plasma_surrogate.models.mlp.coord_mlp_pod_residual import normalize_coord_mlp_pod_residual_cfg
from plasma_surrogate.models.operator_response import check_density_target_affine
from plasma_surrogate.train.grid_contracts import resolve_geom_deeponet_siren_descriptor_contract
from plasma_surrogate.train.loss_contract import validate_supervised_keys
from plasma_surrogate.train.model_artifacts import TrainDispatchResult
from plasma_surrogate.train.trainer import Trainer
from plasma_surrogate.train.physics_terms import active_physics_weights
from plasma_surrogate.train.selection import SPATIAL_SELECTION_MODE
from plasma_surrogate.train.spatial_supervision import (
    materialize_supervised_geometry,
    resolve_case_supervision_splits,
)
from plasma_surrogate.preprocessing.spatial_features import (
    apply_coord_feature_scaling,
    apply_distance_transform,
    build_case_spatial_features,
    build_coord_feature_rows,
    materialize_case_spatial_batch,
    resolve_coord_feature_channels,
    resolve_distance_transform_cfg,
    resolve_distance_transform_effective,
)
from plasma_surrogate.train.target_contracts import (
    resolve_allvars_target_family,
    resolve_target_vars,
    validate_mainline_selection_contract,
)


def _resolve_physical_point_weighting(
    *,
    ctx: Any,
    loss_cfg: dict[str, Any],
    target_vars: list[str],
) -> tuple[np.ndarray | None, dict[str, dict[str, float]] | None]:
    supervised = dict(loss_cfg.get("supervised", {}) or {})
    physical = dict(supervised.get("physical_weighting", {}) or {})
    axisymmetric = bool(physical.get("axisymmetric_volume", False))
    density_targets = [str(name) for name in physical.get("density_weighted_targets", [])]
    density_decomposition = dict(supervised.get("density_decomposition", {}) or {})
    affine_targets = set()
    if density_targets:
        affine_targets.add(str(physical.get("density_source", "ne")))
    if bool(density_decomposition.get("enabled", False)):
        affine_targets.update(str(name) for name in density_decomposition.get("targets", ["ne", "ni"]))
    derived_qoi = dict(supervised.get("derived_qoi", {}) or {})
    bohm_qoi = dict(derived_qoi.get("bohm_wafer_profile", {}) or {})
    if bool(bohm_qoi.get("enabled", False)):
        affine_targets.add(str(bohm_qoi.get("ion_density_key", "ni")))
        affine_targets.add(str(bohm_qoi.get("temperature_key", "Te")))
    if not axisymmetric and not affine_targets:
        return None, None

    point_weight = None
    if axisymmetric:
        if ctx.geom_ctx is None:
            raise ValueError("axisymmetric_volume weighting requires GeometryContext")
        coord = np.asarray(ctx.geom_ctx.coord_grid, dtype=np.float32)
        if coord.shape != (2, int(ctx.h), int(ctx.w)):
            raise ValueError(
                "axisymmetric_volume weighting requires coord_grid [2,H,W], "
                f"got={coord.shape}"
            )
        point_weight = np.asarray(coord[0], dtype=np.float32)
        if np.any(~np.isfinite(point_weight)) or np.any(point_weight < 0.0) or not np.any(point_weight > 0.0):
            raise ValueError("axisymmetric radial coordinates must be finite, non-negative, and non-zero")

    target_affine: dict[str, dict[str, float]] = {}
    for target_name in sorted(affine_targets):
        if target_name not in target_vars:
            raise ValueError(f"physical affine target {target_name!r} must be a trained target")
        transform_spec = dict(ctx.transforms.target_transforms.get(target_name, {}) or {})
        if str(transform_spec.get("value_transform", "identity")).strip().lower() != "identity":
            raise ValueError("physical supervised loss requires a linear identity target transform")
        scaler = dict(ctx.transforms.y_scalers[target_name].to_dict())
        if str(scaler.get("type", "")).strip().lower() != "zscore":
            raise ValueError("physical supervised loss requires a zscore target scaler")
        mean = np.asarray(scaler.get("mean"), dtype=np.float64).reshape(-1)
        std = np.asarray(scaler.get("std"), dtype=np.float64).reshape(-1)
        if mean.size != 1 or std.size != 1 or not np.isfinite(mean[0]) or not np.isfinite(std[0]) or std[0] <= 0.0:
            raise ValueError("physical target zscore scaler must contain one finite mean and positive std")
        target_affine[target_name] = {"mean": float(mean[0]), "scale": float(std[0])}
    return point_weight, (target_affine or None)


def _predict_features_batched(
    model: Any,
    cond: np.ndarray,
    *,
    spatial_features: Any | None,
    batch_size_cases: int,
) -> dict[str, np.ndarray]:
    n_cases = int(np.asarray(cond).shape[0])
    batch_size = n_cases if int(batch_size_cases) <= 0 else min(max(1, int(batch_size_cases)), n_cases)
    chunks: list[dict[str, np.ndarray]] = []
    for start in range(0, n_cases, batch_size):
        stop = min(start + batch_size, n_cases)
        spatial_batch = materialize_case_spatial_batch(spatial_features, np.arange(start, stop, dtype=np.int64))
        raw = model.predict_fields(cond[start:stop], spatial_features=spatial_batch)
        chunks.append({str(k): np.asarray(v, dtype=np.float32) for k, v in raw.items()})
    keys = sorted({key for chunk in chunks for key in chunk})
    return {
        key: np.concatenate([chunk[key] for chunk in chunks if key in chunk], axis=0).astype(np.float32)
        for key in keys
    }


def run_grid_torch_train_predict(ctx: Any, extra_artifacts: dict[str, Any]) -> TrainDispatchResult:
    spec = get_model_spec(ctx.model_name)
    model_name = spec.name
    is_unet = spec.family in {"unet", "unetpp", "unet_operator"}
    train_cfg = ctx.run_cfg.get("train", {})
    cfg = checked_config(ctx.options, path=f"models.{model_name}", allowed={
        "epochs", "lr", "model_cfg", "target_family", "target_vars", "input_features", "selection", "optimizer", "initial_weights_path",
    })
    for key in ("model_cfg", "input_features", "selection", "optimizer"):
        cfg[key] = checked_config(cfg.get(key), path=f"models.{model_name}.{key}")
    h, w = int(ctx.h), int(ctx.w)
    grid_like_cfg = checked_config(train_cfg.get("unet_like"), path="train.unet_like", allowed={"batch_size_cases", "shuffle_cases"})
    grid_loss_cfg = copy.deepcopy(ctx.loss_cfg or {})
    grid_batch_size_cases = int(grid_like_cfg.get("batch_size_cases", 0))
    grid_shuffle_cases = bool(grid_like_cfg.get("shuffle_cases", True))
    grid_cond_train = np.asarray(ctx.cond_scaled[ctx.tr], dtype=np.float32)
    grid_cond_val = np.asarray(ctx.cond_scaled[ctx.va], dtype=np.float32)
    grid_cond_test = np.asarray(ctx.cond_scaled[ctx.te], dtype=np.float32)
    grid_supervised_distance_signed = None
    grid_supervised_bc_dir_mask = None
    grid_supervised_wafer_mask = None
    train_key = f"models.{model_name}"

    resolve_allvars_target_family(
        cfg.get("target_family", "allvars"),
        cfg_key=f"{train_key}.target_family",
    )
    grid_target_vars = resolve_target_vars(
        cfg.get("target_vars"),
        available=ctx.y_vars,
        cfg_key=f"{train_key}.target_vars",
    )
    grid_point_weight, grid_target_affine = _resolve_physical_point_weighting(
        ctx=ctx,
        loss_cfg=grid_loss_cfg,
        target_vars=grid_target_vars,
    )
    input_features_cfg = checked_config(cfg.get("input_features"), path=f"{train_key}.input_features",
        allowed={"mode", "features", "distance_transform"})
    grid_input_features_mode = str(input_features_cfg.get("mode", "geom_feature_pack")).strip().lower()
    if grid_input_features_mode != "geom_feature_pack":
        raise ValueError(f"{train_key}.input_features.mode must be geom_feature_pack")
    requested_channels = input_features_cfg.get("features")
    case_pack = getattr(ctx, "case_structure_feature_pack", None) or {}
    case_input_fields = tuple(case_pack.get("case_input_fields", {}))
    pack_channels = case_pack.get("logical_channels")
    if requested_channels is None:
        if pack_channels is None and spec.mainline_geom_pack:
            pack_channels = (ctx.coord_feature_pack or {}).get("channels")
        if pack_channels is not None:
            requested_channels = np.asarray(pack_channels).reshape(-1).tolist()
    grid_feature_channels = resolve_coord_feature_channels(requested_channels, case_input_fields=case_input_fields)
    if case_input_fields and grid_feature_channels != list(pack_channels):
        raise ValueError(f"{train_key}.input_features.features must match the fitted channel order when case_input_fields are declared")
    if spec.family in {"coord_mlp", "geom_deeponet_siren"} and grid_target_vars != list(ctx.y_vars):
        raise ValueError(
            f"{train_key}.target_vars must match target_family=allvars output_layout.vars order: "
            f"expected={ctx.y_vars}, got={grid_target_vars}"
        )
    grid_selection_cfg = cfg["selection"]
    if spec.mainline_geom_pack or is_unet:
        grid_selection_cfg.setdefault("mode", "best_val_loss")
        grid_selection_cfg["weights"] = validate_mainline_selection_contract(
            selection_cfg=grid_selection_cfg, target_vars=grid_target_vars, cfg_prefix=train_key,
        )
    if str(grid_selection_cfg.get("mode", "")).strip().lower() == SPATIAL_SELECTION_MODE:
        grid_selection_cfg.setdefault("target_role_schema", (ctx.physics_cfg or {}).get("target_role_schema", {}))
    if is_unet:
        validate_supervised_keys(dict(grid_loss_cfg.get("supervised", {})))
    grid_optimizer_cfg = cfg["optimizer"]

    if spec.family == "geom_deeponet_siren":
        grid_descriptor_input, geom_descriptor_meta = resolve_geom_deeponet_siren_descriptor_contract(
            input_mode=ctx.input_mode_effective,
            adapter_mode=ctx.structure_adapter_mode_effective,
            descriptor_profile=ctx.structure_descriptor_profile_effective,
            descriptor_pack=ctx.structure_descriptor_pack,
        )
        extra_artifacts.update(dict(geom_descriptor_meta))
        descriptor_input = np.asarray(grid_descriptor_input, dtype=np.float32)
        if descriptor_input.ndim == 1:
            desc_train = np.repeat(descriptor_input.reshape(1, -1), grid_cond_train.shape[0], axis=0)
            desc_val = np.repeat(descriptor_input.reshape(1, -1), grid_cond_val.shape[0], axis=0)
            desc_test = np.repeat(descriptor_input.reshape(1, -1), grid_cond_test.shape[0], axis=0)
        elif descriptor_input.ndim == 2:
            if int(descriptor_input.shape[0]) != int(ctx.n_cases):
                raise ValueError(
                    "geom_deeponet_siren case descriptor row count mismatch: "
                    f"rows={int(descriptor_input.shape[0])}, n_cases={int(ctx.n_cases)}"
                )
            descriptor_case_ids = [
                str(value)
                for value in np.asarray(dict(ctx.structure_descriptor_pack or {}).get("case_ids", [])).reshape(-1).tolist()
            ]
            runtime_case_ids = [str(value) for value in list(ctx.case_ids or [])]
            if runtime_case_ids and descriptor_case_ids != runtime_case_ids:
                raise ValueError(
                    "geom_deeponet_siren descriptor case_ids are not aligned with runtime dataset case_ids"
                )
            desc_train = descriptor_input[np.asarray(ctx.tr, dtype=np.int64)]
            desc_val = descriptor_input[np.asarray(ctx.va, dtype=np.int64)]
            desc_test = descriptor_input[np.asarray(ctx.te, dtype=np.int64)]
        else:
            raise ValueError(
                "geom_deeponet_siren descriptor input must be [D] or [N,D]; "
                f"got shape={descriptor_input.shape}"
            )
        desc_train = np.asarray(desc_train, dtype=np.float32)
        desc_val = np.asarray(desc_val, dtype=np.float32)
        desc_test = np.asarray(desc_test, dtype=np.float32)
        grid_cond_train = np.concatenate([grid_cond_train, desc_train], axis=1).astype(np.float32)
        grid_cond_val = np.concatenate([grid_cond_val, desc_val], axis=1).astype(np.float32)
        grid_cond_test = np.concatenate([grid_cond_test, desc_test], axis=1).astype(np.float32)
    model_cfg_for_build = dict(cfg.get("model_cfg", {}))
    conv_cfg_for_build = checked_config(model_cfg_for_build.get("conv_cfg"), path=f"models.{model_name}.model_cfg.conv_cfg")
    is_unet_response = str(conv_cfg_for_build.get("architecture", "unet")).strip().lower() == "response_scale"
    operator_response_cfg = checked_config(model_cfg_for_build.get("operator_response_cfg"), path=f"models.{model_name}.model_cfg.operator_response_cfg")
    if is_unet_response or bool(operator_response_cfg.get("enabled", False)):
        response_cfg = (
            checked_config(conv_cfg_for_build.get("response_scale_cfg"), path=f"models.{model_name}.model_cfg.conv_cfg.response_scale_cfg")
            if is_unet_response
            else operator_response_cfg
        )
        target_affine: dict[str, dict[str, float]] = {}
        for density_name in ("ne", "ni"):
            if density_name not in grid_target_vars:
                raise ValueError(f"response_scale requires target {density_name!r}")
            transform = dict(ctx.transforms.target_transforms.get(density_name, {}) or {})
            if str(transform.get("value_transform", "identity")).strip().lower() != "identity":
                raise ValueError("response_scale density reconstruction requires identity target transforms")
            scaler = dict(ctx.transforms.y_scalers[density_name].to_dict())
            if str(scaler.get("type", "")).strip().lower() != "zscore":
                raise ValueError("response_scale density reconstruction requires zscore target scalers")
            mean = np.asarray(scaler.get("mean"), dtype=np.float64).reshape(-1)
            std = np.asarray(scaler.get("std"), dtype=np.float64).reshape(-1)
            if mean.size != 1 or std.size != 1 or not np.isfinite(mean[0]) or not np.isfinite(std[0]) or std[0] <= 0:
                raise ValueError(f"invalid response_scale target scaler for {density_name}")
            target_affine[density_name] = {"mean": float(mean[0]), "scale": float(std[0])}
        if "target_affine" in response_cfg:
            requested_affine = check_density_target_affine(response_cfg["target_affine"],
                path=f"models.{model_name}.model_cfg.target_affine")
            matches = set(requested_affine) == set(target_affine) and all(
                set(requested_affine[name]) == {"mean", "scale"} and all(
                    np.isclose(float(requested_affine[name][key]), target_affine[name][key], rtol=1e-7, atol=0.0)
                    for key in ("mean", "scale")
                ) for name in target_affine
            )
            if not matches:
                raise ValueError(f"models.{model_name}.model_cfg target_affine must match the fitted training transforms; remove the manual override")
        response_cfg["target_affine"] = target_affine
        if is_unet_response:
            conv_cfg_for_build["response_scale_cfg"] = response_cfg
            model_cfg_for_build["conv_cfg"] = conv_cfg_for_build
        else:
            model_cfg_for_build["operator_response_cfg"] = response_cfg
    if is_grouped_output_head_mode(dict(model_cfg_for_build.get("output_heads", {})).get("mode", "shared")):
        model_cfg_for_build["target_role_schema"] = dict(dict(ctx.physics_cfg or {}).get("target_role_schema", {}) or {})

    case_spatial_source: Any | None = None
    scaling_applied = False
    distance_transform_cfg = resolve_distance_transform_cfg(
        dict(dict(cfg.get("input_features", {})).get("distance_transform") or {})
    )
    distance_transform_cfg_effective, _ = resolve_distance_transform_effective(
        distance_transform_cfg,
        stats=ctx.coord_distance_transform_stats,
    )
    case_spatial_source, source = build_case_spatial_features(
        channels=grid_feature_channels,
        h=h,
        w=w,
        static_pack=getattr(ctx, "static_spatial_feature_pack", None),
        case_pack=getattr(ctx, "case_structure_feature_pack", None),
        distance_transform_cfg=distance_transform_cfg_effective,
        coord_feature_scaler_artifact=ctx.coord_feature_scaler,
        expected_case_ids=getattr(ctx, "case_ids", None),
    )
    if case_spatial_source is not None:
        scaling_applied = bool(getattr(case_spatial_source, "scaling_applied", False))
        extra_artifacts["case_spatial_pack_used"] = True
        extra_artifacts["case_spatial_pack_storage"] = str(source)
        extra_artifacts["case_spatial_feature_channels"] = list(grid_feature_channels)
        extra_artifacts["case_spatial_feature_shape"] = [int(v) for v in case_spatial_source.shape]
    else:
        static_supported = {
            "x",
            "y",
            "distance_signed",
            "distance_any",
            "mask_plasma",
            "normal_x",
            "normal_y",
            "curvature_proxy",
            "boundary_band",
        }
        unsupported_static = sorted(set(grid_feature_channels) - static_supported)
        if unsupported_static:
            raise ValueError(
                f"{model_name} input-feature contract: case-specific spatial pack was not used; "
                f"effective_source={source}; missing_static_channels={unsupported_static}"
            )
        rows, source = build_coord_feature_rows(
            channels=grid_feature_channels,
            pack=ctx.coord_feature_pack,
            geom_ctx=ctx.geom_ctx,
            h=h,
            w=w,
        )
        if source != "preprocess_pack":
            raise ValueError(
                f"{model_name} input-feature contract: preprocessing coord_feature_pack is required; "
                f"effective_source={source}"
            )
        rows, _ = apply_distance_transform(
            rows.astype(np.float32),
            channels=grid_feature_channels,
            cfg=distance_transform_cfg_effective,
        )
        rows, _, scaling_applied = apply_coord_feature_scaling(
            rows.astype(np.float32),
            channels=grid_feature_channels,
            coord_feature_scaler_artifact=ctx.coord_feature_scaler,
            distance_transform_cfg=distance_transform_cfg_effective,
        )
    if spec.requires_scaled_spatial_features and not scaling_applied:
        raise ValueError(f"models.{model_name} requires preprocessing.coord_features.scaling.enabled=true")

    spatial_train = case_spatial_source.subset(ctx.tr) if case_spatial_source is not None else None
    spatial_val = case_spatial_source.subset(ctx.va) if case_spatial_source is not None else None
    spatial_test = case_spatial_source.subset(ctx.te) if case_spatial_source is not None else None
    spatial = None if case_spatial_source is not None else rows.reshape(h, w, len(grid_feature_channels)).astype(np.float32)

    supervision_train, supervision_val = resolve_case_supervision_splits(
        ctx, extra_artifacts, loss_cfg=grid_loss_cfg, selection_cfg=grid_selection_cfg,
    )

    grid_y_train = ctx.scaled_targets(ctx.tr, grid_target_vars)
    pod_basis_bundle = None
    coord_pod_basis_rank_by_var: dict[str, int] = {}
    if model_name == "coord_mlp_pod_residual":
        coord_pod_cfg = normalize_coord_mlp_pod_residual_cfg(model_cfg_for_build)
        basis_cfg = dict(coord_pod_cfg.get("basis", {}))
        basis_geometry = materialize_supervised_geometry(
            supervision_train,
            np.arange(int(len(ctx.tr)), dtype=np.int64),
            mask=ctx.supervised_mask,
            distance_any=ctx.supervised_distance,
        )
        pod_basis_bundle = fit_pod_basis_from_targets(
            grid_y_train,
            output_keys=list(grid_target_vars),
            requested_rank=int(basis_cfg.get("rank", 32)),
            center=bool(basis_cfg.get("center", True)),
            per_var=bool(basis_cfg.get("per_var", True)),
            active_mask=basis_geometry["mask"],
        )
        coord_pod_basis_rank_by_var = {
            str(k): int(v) for k, v in pod_basis_bundle.rank_by_var.items()
        }
        extra_artifacts["coord_mlp_pod_residual_basis_rank_by_var"] = dict(
            coord_pod_basis_rank_by_var
        )

    model = build_model_from_name(
        model_name=model_name,
        input_dim=int(grid_cond_train.shape[1]),
        grid_shape=(h, w),
        model_cfg=model_cfg_for_build,
        seed=ctx.seed,
        out_channels=len(grid_target_vars),
        output_keys=grid_target_vars,
        unet_feature_channels=grid_feature_channels,
        pod_basis_bundle=pod_basis_bundle,
    )
    has_rho_head = bool(getattr(model, "with_rho_eff_head", False))
    if bool(model_cfg_for_build.get("rho_eff_head", False)) and not has_rho_head:
        raise ValueError(f"models.{model_name}.model_cfg.rho_eff_head is unsupported for this model")
    if has_rho_head and "rho" not in active_physics_weights(ctx.physics_cfg):
        raise ValueError("rho_eff_head requires an active train.physics.terms.rho for supervision")
    if has_rho_head and "rho_eff" in grid_target_vars:
        raise ValueError("rho_eff_head conflicts with the declared rho_eff target")
    initial_weights_raw = cfg.get("initial_weights_path")
    if initial_weights_raw:
        initial_weights_path = Path(str(initial_weights_raw)).expanduser()
        if not initial_weights_path.is_absolute():
            if ctx.config_base_dir is None:
                raise ValueError(f"{train_key}.initial_weights_path requires a configuration directory for a relative path")
            initial_weights_path = Path(ctx.config_base_dir) / initial_weights_path
        initial_weights_path = initial_weights_path.resolve()
        if not initial_weights_path.is_file():
            raise FileNotFoundError(f"initial grid-model weights not found: {initial_weights_path}")
        if not hasattr(model, "load_state_dict_numpy"):
            raise TypeError(f"{model_name} does not support initial_weights_path")
        initial_weights_bytes = initial_weights_path.read_bytes()
        with np.load(BytesIO(initial_weights_bytes), allow_pickle=False) as state:
            model.load_state_dict_numpy(
                {str(name): np.asarray(state[name], dtype=np.float32) for name in state.files}
            )
        extra_artifacts["initial_weights_path"] = str(initial_weights_path)
        extra_artifacts["initial_weights_sha256"] = hashlib.sha256(initial_weights_bytes).hexdigest()
        extra_artifacts["initial_weights_loaded"] = True
    if spatial is not None and hasattr(model, "set_static_spatial_features"):
        model.set_static_spatial_features(spatial)
    if ctx.geom_ctx is not None:
        raw_signed = getattr(ctx.geom_ctx, "distance_signed", None)
        if raw_signed is not None:
            grid_supervised_distance_signed = np.asarray(raw_signed, dtype=np.float32)
        raw_bc_dir = getattr(ctx.geom_ctx, "bc_dir_mask", None)
        if raw_bc_dir is not None:
            grid_supervised_bc_dir_mask = np.asarray(raw_bc_dir, dtype=np.float32)
        raw_wafer = getattr(ctx.geom_ctx, "regions", {}).get("wafer_mask") if hasattr(ctx.geom_ctx, "regions") else None
        if raw_wafer is not None:
            grid_supervised_wafer_mask = np.asarray(raw_wafer, dtype=np.float32)

    out = Trainer(ctx.model_dir / "train").run_unet(
        model,
        grid_cond_train,
        grid_y_train,
        grid_cond_val,
        ctx.scaled_targets(ctx.va, grid_target_vars),
        epochs=int(cfg.get("epochs", train_cfg.get("epochs", 20))),
        lr=float(cfg.get("lr", train_cfg.get("lr", 1e-3))),
        physics_cfg=ctx.physics_cfg,
        loss_cfg=grid_loss_cfg,
        curriculum_cfg=ctx.curriculum_cfg,
        supervised_mask=ctx.supervised_mask,
        supervised_distance=ctx.supervised_distance,
        supervised_distance_signed=grid_supervised_distance_signed,
        supervised_bc_dir_mask=grid_supervised_bc_dir_mask,
        supervised_wafer_mask=grid_supervised_wafer_mask,
        optimizer_contract=train_cfg.get("optimizer_contract", {}),
        unet_optimizer_cfg=grid_optimizer_cfg,
        spatial_train=spatial_train,
        spatial_val=spatial_val,
        batch_size_cases=grid_batch_size_cases,
        shuffle_cases=grid_shuffle_cases,
        seed=ctx.seed,
        selection_cfg=grid_selection_cfg,
        supervision_train=supervision_train,
        supervision_val=supervision_val,
        supervised_point_weight=grid_point_weight,
        target_affine=grid_target_affine,
    )

    del grid_y_train
    history = out.history
    steps_per_epoch = int(np.ceil(len(ctx.tr) / max(1, grid_batch_size_cases))) if grid_batch_size_cases > 0 else 1
    extra_artifacts["effective_steps"] = int(max(steps_per_epoch, 1) * len(history))

    if not ctx.evaluate_test:
        return TrainDispatchResult(model=model, history=history, pred_eval={}, true_eval={})
    pred_features = _predict_features_batched(
        model,
        grid_cond_test,
        spatial_features=spatial_test,
        batch_size_cases=grid_batch_size_cases,
    )
    pred_eval = ctx.transforms.inverse_field_dict(
        {name: np.asarray(pred_features[name], dtype=np.float32) for name in grid_target_vars}
    )
    if has_rho_head and "rho_eff" in pred_features:
        pred_eval["rho_eff"] = np.asarray(pred_features["rho_eff"], dtype=np.float32)
    true_eval = ctx.test_targets(grid_target_vars)
    return TrainDispatchResult(
        model=model,
        history=history,
        pred_eval=pred_eval,
        true_eval=true_eval,
    )
