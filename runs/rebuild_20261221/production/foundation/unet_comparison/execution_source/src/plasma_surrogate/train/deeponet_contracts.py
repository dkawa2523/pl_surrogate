"""DeepONet-family training defaults and contract validation."""

from __future__ import annotations

from typing import Any

import numpy as np
from plasma_surrogate.models._config import checked_config

from plasma_surrogate.core.contracts import validate_pod_descriptor_contract
from plasma_surrogate.core.input_modes import (
    DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
    TABLE_ONLY,
    TABLE_PLUS_STRUCTURE,
)
from plasma_surrogate.core.vector_pack import load_vector_from_pack
from plasma_surrogate.features.structure_feature_registry import (
    validate_coord_feature_channels,
)
from plasma_surrogate.train.selection import SPATIAL_SELECTION_MODE, resolve_spatial_selection_config
from plasma_surrogate.train.target_contracts import validate_mainline_selection_contract


def _normalize_profile_name(value: Any, *, default: str = "none") -> str:
    text = str(value if value is not None else default).strip().lower()
    return text if text else default


def _load_descriptor_input_from_pack(
    *,
    pack: dict[str, Any] | None,
) -> tuple[np.ndarray, str]:
    payload = dict(pack or {})
    if "vectors" not in payload:
        vector, _ = load_vector_from_pack(
            pack=payload,
            pack_name="structure_descriptor_pack",
        )
        return vector.astype(np.float32), "static_provider_geometry"

    rows = np.asarray(payload["vectors"], dtype=np.float32)
    if rows.ndim != 2 or int(rows.shape[0]) < 1 or int(rows.shape[1]) < 1:
        raise ValueError(
            "structure_descriptor_pack vectors must be a non-empty [N,D] matrix; "
            f"got shape={rows.shape}"
        )
    if not np.all(np.isfinite(rows)):
        raise ValueError("structure_descriptor_pack vectors must contain finite values")
    if "vector" in payload:
        static_vector, _ = load_vector_from_pack(
            pack=payload,
            pack_name="structure_descriptor_pack",
        )
        if int(static_vector.shape[0]) != int(rows.shape[1]):
            raise ValueError(
                "structure_descriptor_pack vector/vectors dimension mismatch: "
                f"vector={static_vector.shape[0]}, vectors={rows.shape[1]}"
            )
    if "feature_names" in payload:
        names = [str(v) for v in np.asarray(payload["feature_names"]).reshape(-1).tolist()]
        if names and len(names) != int(rows.shape[1]):
            raise ValueError(
                "structure_descriptor_pack feature_names length mismatch: "
                f"len(names)={len(names)}, dim={int(rows.shape[1])}"
            )
    if "case_ids" not in payload:
        raise ValueError("case-specific structure_descriptor_pack must include case_ids")
    case_ids = [str(v) for v in np.asarray(payload["case_ids"]).reshape(-1).tolist()]
    if len(case_ids) != int(rows.shape[0]):
        raise ValueError(
            "structure_descriptor_pack case_ids length mismatch: "
            f"len(case_ids)={len(case_ids)}, rows={int(rows.shape[0])}"
        )
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("structure_descriptor_pack case_ids must be unique")
    return rows.astype(np.float32), "case_specific"


def resolve_pod_descriptor_contract(
    *,
    input_mode: str,
    adapter_mode: str,
    descriptor_profile: str,
    descriptor_pack: dict[str, Any] | None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    meta = validate_pod_descriptor_contract(
        input_mode=input_mode,
        adapter_mode=adapter_mode,
        descriptor_profile=descriptor_profile,
    )
    desc_profile = str(meta[DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY])
    mode = _normalize_profile_name(input_mode, default=TABLE_PLUS_STRUCTURE)

    if mode == TABLE_ONLY:
        return None, meta

    descriptor_input: np.ndarray | None = None
    descriptor_dim = 0
    if desc_profile != "none":
        descriptor_input, descriptor_scope = _load_descriptor_input_from_pack(pack=descriptor_pack)
        descriptor_dim = int(descriptor_input.shape[-1])
    else:
        descriptor_scope = "none"

    return descriptor_input, {
        **meta,
        DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY: int(descriptor_dim),
        "deeponet_pod_descriptor_scope_effective": str(descriptor_scope),
    }


def validate_deeponet_mainline_contract(
    *,
    deeponet_cfg: dict[str, Any],
    selection_cfg: dict[str, Any],
    loss_cfg: dict[str, Any],
    y_vars: list[str],
    target_family: str,
    target_vars: list[str],
    input_features_mode: str,
    input_feature_channels: list[str],
) -> None:
    del loss_cfg
    cfg_prefix = "models.deeponet_plasma"
    family = str(target_family).strip().lower()
    if family != "allvars":
        raise ValueError(f"{cfg_prefix}.target_family must be allvars for mainline")
    expected = list(y_vars)
    if list(target_vars) != list(expected):
        raise ValueError(f"{cfg_prefix}.target_vars must match allvars order: expected={expected}, got={target_vars}")
    if str(input_features_mode).strip().lower() != "geom_feature_pack":
        raise ValueError(f"{cfg_prefix}.input_features.mode must be geom_feature_pack for mainline")
    validate_coord_feature_channels(input_feature_channels)
    input_features_cfg = dict(deeponet_cfg.get("input_features", {}))
    distance_transform_cfg = dict(input_features_cfg.get("distance_transform", {}))
    dt_mode = str(distance_transform_cfg.get("mode", "raw")).strip().lower()
    if dt_mode not in {"raw", "bounded_auto"}:
        raise ValueError(
            f"{cfg_prefix}.input_features.distance_transform.mode must be one of: raw, bounded_auto for mainline"
        )
    operator_mode = str(deeponet_cfg.get("operator_mode", "plain")).strip().lower()
    if operator_mode != "plain":
        raise ValueError(f"{cfg_prefix}.operator_mode must be plain for mainline")
    model_cfg = dict(deeponet_cfg.get("model_cfg", {}))
    trunk_mode = str(model_cfg.get("trunk_input_mode", "geom_feature_pack")).strip().lower()
    if trunk_mode != "geom_feature_pack":
        raise ValueError(f"{cfg_prefix}.model_cfg.trunk_input_mode must be geom_feature_pack for mainline")
    branch_mode = str(model_cfg.get("branch_mode", "moments")).strip().lower()
    if branch_mode not in {"cond_only", "set_mlp_pool"}:
        raise ValueError(
            f"{cfg_prefix}.model_cfg.branch_mode must be one of: cond_only, set_mlp_pool"
        )
    sensor_pool_mode = str(model_cfg.get("sensor_pool_mode", "moments")).strip().lower()
    expected_pool_mode = "moments" if branch_mode == "cond_only" else "set_mlp_pool"
    if sensor_pool_mode != expected_pool_mode:
        raise ValueError(
            f"{cfg_prefix}.model_cfg.sensor_pool_mode must be {expected_pool_mode} "
            f"when branch_mode={branch_mode}"
        )
    output_path_cfg = dict(model_cfg.get("output_path", {}))
    output_path_mode = str(output_path_cfg.get("mode", "dot")).strip().lower()
    if output_path_mode not in {"dot", "fused"}:
        raise ValueError(f"{cfg_prefix}.model_cfg.output_path.mode must be one of: dot, fused")
    output_path_dot_skip = float(output_path_cfg.get("dot_skip", 0.25))
    if not np.isfinite(output_path_dot_skip):
        raise ValueError(f"{cfg_prefix}.model_cfg.output_path.dot_skip must be finite")
    output_path_dot_skip_mode = str(output_path_cfg.get("dot_skip_mode", "fixed")).strip().lower()
    if output_path_dot_skip_mode not in {"fixed", "learned_per_var"}:
        raise ValueError(f"{cfg_prefix}.model_cfg.output_path.dot_skip_mode must be one of: fixed, learned_per_var")
    output_path_global_hidden = int(output_path_cfg.get("global_hidden_dim", 64))
    if output_path_global_hidden < 1:
        raise ValueError(f"{cfg_prefix}.model_cfg.output_path.global_hidden_dim must be >= 1")
    residual_cfg = dict(model_cfg.get("residual_head", {}))
    if bool(residual_cfg.get("enabled", False)):
        raise ValueError(f"{cfg_prefix}.model_cfg.residual_head.enabled is removed from deeponet mainline")
    if bool(model_cfg.get("latent_layer_norm", False)):
        raise ValueError(f"{cfg_prefix}.model_cfg.latent_layer_norm is removed from deeponet mainline")
    trunk_fourier_n_freq = int(model_cfg.get("trunk_fourier_n_freq", 1))
    if trunk_fourier_n_freq < 1:
        raise ValueError(f"{cfg_prefix}.model_cfg.trunk_fourier_n_freq must be >= 1")
    trunk_fourier_mode = str(model_cfg.get("trunk_fourier_mode", "symmetric")).strip().lower()
    if trunk_fourier_mode != "symmetric":
        raise ValueError(f"{cfg_prefix}.model_cfg.trunk_fourier_mode must be symmetric")
    trunk_cond_modulation = str(model_cfg.get("trunk_cond_modulation", "none")).strip().lower()
    if trunk_cond_modulation not in {"none", "film"}:
        raise ValueError(f"{cfg_prefix}.model_cfg.trunk_cond_modulation must be one of: none, film")
    missing_geom_feature_policy = str(model_cfg.get("missing_geom_feature_policy", "error")).strip().lower()
    if missing_geom_feature_policy != "error":
        raise ValueError(f"{cfg_prefix}.model_cfg.missing_geom_feature_policy must be error")
    validate_mainline_selection_contract(
        selection_cfg=selection_cfg,
        target_vars=target_vars,
        cfg_prefix=cfg_prefix,
    )
