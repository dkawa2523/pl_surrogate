"""DeepONet train-time runtime builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from plasma_surrogate.models._config import checked_config

from plasma_surrogate.core.deeponet_contract import (
    load_supervised_boundary_targets,
    resolve_sample_idx_source,
    validate_deeponet_task_meta,
)
from plasma_surrogate.models.deeponet.boundary_operator_torch import BoundaryOperatorTorch
from plasma_surrogate.models.deeponet.plasma_operator_torch import (
    DeepONetPlasmaOperatorTorch,
    check_deeponet_plasma_model_cfg,
    plasma_operator_options,
)
from plasma_surrogate.models.deeponet.poisson_head_torch import (
    POISSON_POTENTIAL_OUTPUT_KEY,
    POISSON_SENSOR_FEATURE_NAMES,
    DeepONetPoissonHeadTorch,
)


@dataclass
class DeeponetRuntime:
    model: DeepONetPlasmaOperatorTorch
    supervised_targets: dict[str, np.ndarray] | None
    physics_cfg: dict[str, Any]


def resolve_deeponet_runtime(
    ctx: Any,
    deeponet_plasma_cfg: dict[str, Any],
    *,
    output_keys: list[str] | None = None,
    sensor_feature_names: list[str] | None = None,
    operator_mode: str = "pde_coupled",
) -> DeeponetRuntime:
    h, w = ctx.h, ctx.w
    physics_cfg = dict(ctx.physics_cfg or {})
    mode = str(operator_mode).strip().lower()
    if mode not in {"plain", "pde_coupled"}:
        raise ValueError("models.deeponet_plasma.operator_mode must be one of: plain, pde_coupled")
    model_cfg = check_deeponet_plasma_model_cfg(
        deeponet_plasma_cfg.get("model_cfg"),
        extra_keys=("poisson_head", "boundary_operator") if mode == "pde_coupled" else (),
    )
    options = plasma_operator_options(model_cfg)
    branch_mode = str(options.get("branch_mode", "moments")).strip().lower()
    plain_output_keys = list(output_keys or ctx.y_vars)
    if mode == "plain":
        sensor_idx = None
        query_idx = None
        flatten_order = "C"
        if branch_mode != "cond_only" and isinstance(ctx.deeponet_index, dict) and ctx.deeponet_index:
            sensor_idx_arr = np.asarray(ctx.deeponet_index.get("sensor_indices", []), dtype=np.int64).reshape(-1)
            query_idx_arr = np.asarray(ctx.deeponet_index.get("query_indices", []), dtype=np.int64).reshape(-1)
            sensor_idx = sensor_idx_arr if sensor_idx_arr.size > 0 else None
            query_idx = query_idx_arr if query_idx_arr.size > 0 else None
            flatten_order = str(dict(ctx.deeponet_index_meta or {}).get("flatten_order", "C"))
        model = DeepONetPlasmaOperatorTorch(
            cond_dim=ctx.cond_scaled.shape[1],
            grid_shape=(h, w),
            output_keys=plain_output_keys,
            sensor_indices=sensor_idx,
            query_indices=query_idx,
            flatten_order=flatten_order,
            sensor_feature_names=sensor_feature_names,
            seed=ctx.seed,
            **options,
        )
        return DeeponetRuntime(model=model, supervised_targets=None, physics_cfg=physics_cfg)

    if not ctx.deeponet_poisson_index or not ctx.deeponet_boundary_index:
        raise ValueError("deeponet_plasma requires task artifacts for poisson_head and boundary_operator")
    if "rho_eff" in plain_output_keys:
        raise ValueError("coupled DeepONet's auxiliary rho_eff conflicts with the declared rho_eff target")
    validate_deeponet_task_meta("poisson_head", ctx.deeponet_poisson_meta, expected_shape=(h, w))
    validate_deeponet_task_meta(
        "boundary_operator",
        ctx.deeponet_boundary_meta,
        expected_shape=(h, w),
        expected_order=str(ctx.deeponet_poisson_meta.get("flatten_order", "C")),
    )
    sensor_indices = np.asarray(ctx.deeponet_poisson_index["sensor_indices"], dtype=np.int64)
    query_indices = np.asarray(ctx.deeponet_poisson_index["query_indices"], dtype=np.int64)
    flatten_order = str(ctx.deeponet_poisson_meta.get("flatten_order", "C"))
    model = DeepONetPlasmaOperatorTorch(
        cond_dim=ctx.cond_scaled.shape[1],
        grid_shape=(h, w),
        output_keys=plain_output_keys + ["rho_eff"],
        sensor_indices=sensor_indices,
        query_indices=query_indices,
        flatten_order=flatten_order,
        sensor_feature_names=sensor_feature_names,
        seed=ctx.seed,
        **options,
    )
    poisson_cfg = checked_config(model_cfg.get("poisson_head"), path="models.deeponet_plasma.model_cfg.poisson_head", allowed={
        "latent_dim", "hidden_dim", "trunk_input_mode", "sensor_pool_mode", "sensor_embed_dim", "branch_mode",
        "trunk_fourier_n_freq", "trunk_fourier_mode", "trunk_cond_modulation", "trunk_cond_mod_hidden", "residual_head",
        "latent_layer_norm", "output_path_mode", "output_path_dot_skip", "output_path_dot_skip_mode", "output_path_fused_hidden_dim",
        "output_path_global_local_enabled", "output_path_global_hidden_dim", "missing_geom_feature_policy", "seed", "freeze",
    })
    # The Poisson net inherits trunk and output settings. Its branch and pooling
    # use their own defaults. A separate residual head inherits only the gain.
    poisson_options = {**options, "branch_mode": "moments", "sensor_pool_mode": "moments"}
    if "residual_head" in poisson_cfg:
        residual = checked_config(
            poisson_cfg.pop("residual_head"), path="models.deeponet_plasma.model_cfg.poisson_head.residual_head",
            allowed={"enabled", "hidden_dim", "scale_init", "gain_mode", "gain_value"},
        )
        for key in ("enabled", "hidden_dim", "scale_init"):
            poisson_options.pop(f"residual_head_{key}", None)
        poisson_options.update({f"residual_head_{key}": value for key, value in residual.items()})
    freeze = bool(poisson_cfg.pop("freeze", True))
    poisson_options.update(poisson_cfg)
    poisson_options.setdefault("seed", ctx.seed + 1000)
    poisson_net = DeepONetPlasmaOperatorTorch(
        cond_dim=ctx.cond_scaled.shape[1],
        grid_shape=(h, w),
        output_keys=[POISSON_POTENTIAL_OUTPUT_KEY],
        sensor_indices=sensor_indices,
        query_indices=query_indices,
        flatten_order=flatten_order,
        sensor_feature_names=list(POISSON_SENSOR_FEATURE_NAMES),
        query_feature_names=[],
        **poisson_options,
    )
    model.poisson_head = DeepONetPoissonHeadTorch(poisson_net, freeze=freeze)
    bo_cfg = checked_config(model_cfg.get("boundary_operator"), path="models.deeponet_plasma.model_cfg.boundary_operator",
                            allowed={"primary_qoi_key", "freeze"})
    bo_phys_cfg = dict(physics_cfg.get("boundary_operator", {}) or {})
    primary_qoi_key = str(
        bo_phys_cfg.get("primary_qoi_key", ctx.prediction_config.get("primary_qoi_key", bo_cfg.get("primary_qoi_key", "Gamma_i")))
    )
    model.boundary_operator = BoundaryOperatorTorch(
        primary_qoi_key=primary_qoi_key,
        freeze=bool(bo_cfg.get("freeze", True)),
    )

    supervised_targets = None
    if bool(bo_phys_cfg.get("enabled", False)):
        sample_idx = resolve_sample_idx_source(
            bo_phys_cfg.get("sample_idx_source"),
            boundary_sensor_idx=np.asarray(ctx.deeponet_boundary_index["sensor_indices"], dtype=np.int64),
            boundary_query_idx=np.asarray(ctx.deeponet_boundary_index["query_indices"], dtype=np.int64),
            poisson_sensor_idx=sensor_indices,
            poisson_query_idx=query_indices,
        )
        if sample_idx is not None:
            if sample_idx.size == 0 or np.any((sample_idx < 0) | (sample_idx >= h * w)):
                raise ValueError("train.physics.boundary_operator.sample_idx_source must select valid nonempty grid points")
            mask = np.asarray(bo_phys_cfg["mask_band"]).reshape(-1)
            if not np.any(mask[sample_idx] > 0.5):
                raise ValueError("train.physics.boundary_operator.sample_idx_source selects no active boundary points")
        physics_cfg["boundary_operator"] = {**bo_phys_cfg, "sample_idx": sample_idx}
        if str(bo_phys_cfg.get("mode", "operator_prior")) == "supervised":
            supervised_targets = load_supervised_boundary_targets(
                bo_phys_cfg.get("supervised_targets_npz"),
                primary_qoi_key=primary_qoi_key,
                expected_grid_shape=(h, w),
                base_dir=ctx.config_base_dir,
            )
            if supervised_targets is None or supervised_targets[primary_qoi_key].shape[:2] != (1, 1):
                raise ValueError("train.physics.boundary_operator requires one shared supervised target grid")
    return DeeponetRuntime(model=model, supervised_targets=supervised_targets, physics_cfg=physics_cfg)


__all__ = ["DeeponetRuntime", "resolve_deeponet_runtime"]
