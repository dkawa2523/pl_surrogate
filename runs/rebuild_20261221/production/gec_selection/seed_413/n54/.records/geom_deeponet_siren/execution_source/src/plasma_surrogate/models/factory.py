"""Construct the registered models from run settings or saved effective options."""

from __future__ import annotations

from typing import Any

from plasma_surrogate.core.model_specs import get_model_spec, resolve_model_backend
from plasma_surrogate.models._config import checked_config
from plasma_surrogate.models.cno.operator_unet import CNOOperatorUNet
from plasma_surrogate.models.cno.simple_cno import CNOBaseline
from plasma_surrogate.models.deeponet.geom_deeponet_siren import GeomDeepONetSIREN
from plasma_surrogate.models.deeponet.plasma_operator_torch import (
    DeepONetPlasmaOperatorTorch,
    check_deeponet_plasma_model_cfg,
    plasma_operator_options,
)
from plasma_surrogate.models.deeponet.pod_deeponet_torch import PODBasisBundle, PODDeepONetTorch
from plasma_surrogate.models.fno.factorized_fno import FFNOBaseline
from plasma_surrogate.models.fno.simple_fno import FNOBaseline
from plasma_surrogate.models.heads.role_grouped import (
    ROLE_GROUPED_OUTPUT_HEAD_MODELS,
    is_grouped_output_head_mode,
)
from plasma_surrogate.models.mlp.coord_mlp_pod_residual import CoordMLPPODResidual
from plasma_surrogate.models.mlp.coord_mlp_torch import CoordMLPTorch
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP, normalize_global_mlp_cfg
from plasma_surrogate.models.mlp.global_vector_mlp import GLOBAL_VECTOR_MLP_MODEL_TYPES, GlobalVectorMLP
from plasma_surrogate.models.unet.operator_v2 import UNetOperatorV2
from plasma_surrogate.models.unet.simple_unet import UNetBaseline
from plasma_surrogate.models.unet.unetpp import UNetPPBaseline
from plasma_surrogate.models.uno.simple_uno import UNOBaseline

__all__ = ["build_model_from_name"]


# Only these named options pass directly from YAML or checkpoint metadata
# to a grid constructor. Each constructor owns its nested configuration.
_SPECTRAL_OPTIONS = ("spectral_cfg", "n_modes", "operator_response_cfg")
GRID_CONSTRUCTORS = {
    "unet": (UNetBaseline, ("conv_cfg",)),
    "unetpp": (UNetPPBaseline, ("conv_cfg",)),
    "unet_operator_v2": (UNetOperatorV2, ("unet_operator_v2_cfg",)),
    "fno": (FNOBaseline, _SPECTRAL_OPTIONS),
    "ffno": (FFNOBaseline, _SPECTRAL_OPTIONS),
    "u_no": (UNOBaseline, ("uno_cfg", "n_modes", "operator_response_cfg")),
    "cno": (CNOBaseline, ("cno_cfg", "operator_response_cfg")),
    "cno_operator_unet": (CNOOperatorUNet, ("cno_operator_unet_cfg",)),
    "geom_deeponet_siren": (GeomDeepONetSIREN, ("geom_deeponet_siren_cfg",)),
}


def _grid_options(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    path = f"models.{name}.model_cfg"
    _, keys = GRID_CONSTRUCTORS[name]
    allowed = {"backend", "rho_eff_head", *keys}
    if name in ROLE_GROUPED_OUTPUT_HEAD_MODELS:
        allowed.update(("output_heads", "target_role_schema"))
    options = checked_config(cfg, path=path, allowed=allowed)
    options["with_rho_eff_head"] = bool(options.pop("rho_eff_head", False))
    if name in {"fno", "ffno"}:
        options.setdefault("n_modes", 2)
    return options


def build_model_from_name(
    *,
    model_name: str,
    input_dim: int,
    grid_shape: tuple[int, int],
    model_cfg: dict[str, Any] | None = None,
    seed: int = 0,
    out_channels: int = 3,
    output_keys: list[str] | None = None,
    unet_feature_channels: list[str] | None = None,
    pod_basis_bundle: PODBasisBundle | None = None,
    pod_descriptor_normalization_stats: dict[str, Any] | None = None,
) -> Any:
    """Build a model instance from a public model name."""

    spec = get_model_spec(model_name)
    name = spec.name
    cfg = checked_config(model_cfg, path=f"models.{name}.model_cfg")
    cfg["backend"] = resolve_model_backend(name, cfg.get("backend"))
    head_cfg = checked_config(cfg.get("output_heads"), path=f"models.{name}.model_cfg.output_heads")
    if is_grouped_output_head_mode(head_cfg.get("mode")) and name not in ROLE_GROUPED_OUTPUT_HEAD_MODELS:
        raise ValueError(
            f"output_heads.mode={head_cfg['mode']} is supported only for "
            f"{sorted(ROLE_GROUPED_OUTPUT_HEAD_MODELS)}; got model={name!r}"
        )
    shape = dict(
        input_dim=int(input_dim),
        grid_shape=tuple(grid_shape),
        out_channels=int(out_channels),
        output_keys=output_keys,
        seed=int(seed),
    )
    if name == "global_mlp":
        opts = normalize_global_mlp_cfg(cfg)
        return GlobalMLP(
            **shape, hidden=opts["hidden"], dropout=opts["dropout"], weight_decay=opts["weight_decay"]
        )
    if name in GLOBAL_VECTOR_MLP_MODEL_TYPES:
        return GlobalVectorMLP(**shape, model_type=name, model_cfg=cfg)
    if spec.family == "pod_deeponet":
        if pod_basis_bundle is None:
            raise ValueError("deeponet_pod requires a train-split POD basis bundle")
        return PODDeepONetTorch(
            **shape, model_cfg=cfg, backend=cfg["backend"],
            pod_basis_bundle=pod_basis_bundle,
            descriptor_normalization_stats=pod_descriptor_normalization_stats,
        )
    if spec.family == "deeponet_plasma":
        return DeepONetPlasmaOperatorTorch(
            cond_dim=int(input_dim), grid_shape=tuple(grid_shape), seed=int(seed),
            output_keys=output_keys or [f"target_{idx}" for idx in range(int(out_channels))],
            sensor_feature_names=unet_feature_channels,
            **plasma_operator_options(check_deeponet_plasma_model_cfg(cfg)),
        )
    channels = unet_feature_channels
    if not channels and name == "unet_operator_v2":
        channels = ["x", "y", "mask_plasma", "distance_signed", "distance_any"]
    if spec.family == "coord_mlp":
        if name == "coord_mlp_pod_residual":
            if pod_basis_bundle is None:
                raise ValueError("coord_mlp_pod_residual requires a train-split POD basis bundle")
            return CoordMLPPODResidual(
                **shape, input_feature_channels=channels, model_cfg=cfg,
                backend=cfg["backend"], pod_basis_bundle=pod_basis_bundle,
            )
        return CoordMLPTorch(
            **shape, input_feature_channels=channels, model_cfg=cfg,
            backend=cfg["backend"], model_name=name,
        )
    if name in GRID_CONSTRUCTORS:
        constructor, _ = GRID_CONSTRUCTORS[name]
        return constructor(**shape, input_feature_channels=channels, **_grid_options(name, cfg))
    raise ValueError(f"Unsupported model family: model={name}, family={spec.family}")
