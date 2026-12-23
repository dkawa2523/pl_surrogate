"""POD-coarse plus coordinate residual decoder for full-field regression."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.models._config import checked_config

from plasma_surrogate.models._torch_spatial_base import SpatialInput
from plasma_surrogate.models._torch_spatial_common import _resolve_torch_device
from plasma_surrogate.models.deeponet.pod_deeponet_torch import PODBasisBundle, PODField
from plasma_surrogate.models.mlp.coord_mlp_torch import (
    _activation_module,
    _resolve_hidden_list,
    _softplus_inverse,
)

COORD_MLP_POD_RESIDUAL_IMPL_VERSION = "coord_mlp_pod_residual_v1"

try:  # pragma: no cover - torch availability is checked at runtime.
    import torch as _torch_mod
    import torch.nn as _torch_nn
except Exception:  # pragma: no cover - torch is optional at import time.
    _torch_mod = None
    _torch_nn = None


def _cfg_prefix() -> str:
    return "models.coord_mlp_pod_residual"


def _resolve_positive_float(raw: Any, *, default: float, cfg_key: str) -> float:
    value = float(default if raw is None else raw)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{cfg_key} must be > 0")
    return float(value)


def _resolve_nonnegative_float(raw: Any, *, default: float, cfg_key: str) -> float:
    value = float(default if raw is None else raw)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{cfg_key} must be finite and >= 0")
    return float(value)


def _resolve_basis_cfg(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    prefix = _cfg_prefix()
    cfg = checked_config(raw_cfg.get("basis"), path=f"{prefix}.model_cfg.basis",
                         allowed={"rank", "fit_scope", "per_var", "center"})
    rank = int(cfg.get("rank", 32))
    if rank < 1:
        raise ValueError(f"{prefix}.model_cfg.basis.rank must be >= 1")
    fit_scope = str(cfg.get("fit_scope", "train_only")).strip().lower()
    if fit_scope != "train_only":
        raise ValueError(f"{prefix}.model_cfg.basis.fit_scope must be train_only")
    per_var = bool(cfg.get("per_var", True))
    if not per_var:
        raise ValueError(f"{prefix}.model_cfg.basis.per_var must be true")
    return {
        "rank": int(rank),
        "fit_scope": "train_only",
        "per_var": True,
        "center": bool(cfg.get("center", True)),
    }


def normalize_coord_mlp_pod_residual_cfg(raw_cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize the public config for ``coord_mlp_pod_residual``.

    The model intentionally exposes only a small set of knobs: POD rank,
    condition branch size, residual branch size, and xy Fourier encoding.
    """

    prefix = _cfg_prefix()
    cfg = checked_config(raw_cfg, path=f"{prefix}.model_cfg", allowed={
        "backend", "basis", "cond_hidden", "latent_dim", "residual_hidden", "residual_activation",
        "point_encoder", "decoder_input_norm", "coeff_loss_weight", "residual_scale_init", "embedding", "siren",
    })
    if str(cfg.get("backend", "torch")).strip().lower() != "torch":
        raise ValueError(f"{prefix}.model_cfg.backend must be torch")
    point_raw = checked_config(cfg.get("point_encoder"), path=f"{prefix}.model_cfg.point_encoder", allowed={
        "type", "xy_fourier_frequencies", "xy_frequency_scale", "include_xy_raw", "include_aux_raw",
    })
    if point_raw.get("type", "xy_fourier_aux_raw") != "xy_fourier_aux_raw":
        raise ValueError(f"{prefix}.model_cfg.point_encoder.type must be xy_fourier_aux_raw")
    checked_config(cfg.get("decoder_input_norm"), path=f"{prefix}.model_cfg.decoder_input_norm", allowed={"enabled"})
    xy_freq = int(point_raw.get("xy_fourier_frequencies", 8))
    if xy_freq < 1:
        raise ValueError(f"{prefix}.model_cfg.point_encoder.xy_fourier_frequencies must be >= 1")
    xy_scale = _resolve_positive_float(
        point_raw.get("xy_frequency_scale"),
        default=10.0,
        cfg_key=f"{prefix}.model_cfg.point_encoder.xy_frequency_scale",
    )
    latent_dim = int(cfg.get("latent_dim", 128))
    if latent_dim < 1:
        raise ValueError(f"{prefix}.model_cfg.latent_dim must be >= 1")
    coeff_loss_weight = _resolve_nonnegative_float(
        cfg.get("coeff_loss_weight"),
        default=0.1,
        cfg_key=f"{prefix}.model_cfg.coeff_loss_weight",
    )
    residual_scale_init = _resolve_positive_float(
        cfg.get("residual_scale_init"),
        default=0.05,
        cfg_key=f"{prefix}.model_cfg.residual_scale_init",
    )
    residual_activation = str(cfg.get("residual_activation", "gelu")).strip().lower()
    # Validate activation through the shared helper without creating a module here.
    if residual_activation not in {"relu", "gelu", "tanh"}:
        raise ValueError(f"{prefix}.model_cfg.residual_activation must be one of: relu, gelu, tanh")
    encoder_cfg = {
        "type": "xy_fourier_aux_raw",
        "xy_fourier_frequencies": int(xy_freq),
        "xy_frequency_scale": float(xy_scale),
        "include_xy_raw": bool(point_raw.get("include_xy_raw", True)),
        "include_aux_raw": bool(point_raw.get("include_aux_raw", True)),
    }
    # These two fields are also saved as representation metadata.  They cannot
    # request a different encoder or enable a branch this model does not have.
    if "embedding" in cfg and cfg["embedding"] != encoder_cfg:
        raise ValueError(f"{prefix}.model_cfg.embedding must match the resolved point_encoder")
    if "siren" in cfg and cfg["siren"] != {"enabled": False}:
        raise ValueError(f"{prefix}.model_cfg.siren must be {{'enabled': False}}")
    return {
        "basis": _resolve_basis_cfg(cfg),
        "cond_hidden": _resolve_hidden_list(
            cfg.get("cond_hidden"),
            default=[128, 128],
            cfg_key=f"{prefix}.model_cfg.cond_hidden",
        ),
        "latent_dim": int(latent_dim),
        "residual_hidden": _resolve_hidden_list(
            cfg.get("residual_hidden"),
            default=[256, 256, 256],
            cfg_key=f"{prefix}.model_cfg.residual_hidden",
        ),
        "residual_activation": residual_activation,
        "point_encoder": encoder_cfg,
        "decoder_input_norm": {
            "enabled": bool(dict(cfg.get("decoder_input_norm", {})).get("enabled", True)),
        },
        "coeff_loss_weight": float(coeff_loss_weight),
        "residual_scale_init": float(residual_scale_init),
        # Keep the resolved contract shape close to the existing Coord MLP family.
        "embedding": dict(encoder_cfg),
        "siren": {"enabled": False},
    }


if _torch_nn is not None and _torch_mod is not None:  # pragma: no branch - definition guard only.

    class _XyFourierAuxPointEncoder(_torch_nn.Module):
        def __init__(
            self,
            *,
            spatial_feature_dim: int,
            xy_indices: tuple[int, int],
            include_xy_raw: bool,
            include_aux_raw: bool,
            n_frequencies: int,
            frequency_scale: float,
        ) -> None:
            super().__init__()
            self.spatial_feature_dim = int(spatial_feature_dim)
            self.xy_indices = tuple(int(v) for v in xy_indices)
            self.include_xy_raw = bool(include_xy_raw)
            self.include_aux_raw = bool(include_aux_raw)
            self.n_frequencies = int(n_frequencies)
            scales = [
                (float(2**k) * float(np.pi)) / float(frequency_scale)
                for k in range(self.n_frequencies)
            ]
            self.register_buffer(
                "_fourier_scales",
                _torch_mod.as_tensor(np.asarray(scales, dtype=np.float32)),
                persistent=False,
            )

        def output_dim(self) -> int:
            raw_xy = 2 if self.include_xy_raw else 0
            aux_dim = max(self.spatial_feature_dim - 2, 0) if self.include_aux_raw else 0
            return int(raw_xy + aux_dim + (2 * self.n_frequencies * 2))

        def forward(self, spatial_t):
            xy = spatial_t[..., list(self.xy_indices)]
            pieces = []
            if self.include_xy_raw:
                pieces.append(xy)
            aux_indices = [idx for idx in range(self.spatial_feature_dim) if idx not in set(self.xy_indices)]
            if self.include_aux_raw and aux_indices:
                pieces.append(spatial_t[..., aux_indices])
            scaled = xy.unsqueeze(-2) * self._fourier_scales.view(1, 1, 1, -1, 1)
            pieces.append(_torch_mod.sin(scaled).reshape(*xy.shape[:3], -1))
            pieces.append(_torch_mod.cos(scaled).reshape(*xy.shape[:3], -1))
            return _torch_mod.cat(pieces, dim=-1)


    class _CoordMLPPODResidualNet(_torch_nn.Module):
        def __init__(
            self,
            *,
            cond_encoder: _torch_nn.Module,
            coeff_heads: _torch_nn.ModuleDict,
            point_encoder: _torch_nn.Module,
            residual_decoder: _torch_nn.Module,
            decoder_input_norm: _torch_nn.Module | None,
            latent_dim: int,
            out_channels: int,
            residual_scale_init: float,
        ) -> None:
            super().__init__()
            self.cond_encoder = cond_encoder
            self.coeff_heads = coeff_heads
            self.point_encoder = point_encoder
            self.residual_decoder = residual_decoder
            self.decoder_input_norm = decoder_input_norm
            self.latent_dim = int(latent_dim)
            self.out_channels = int(out_channels)
            self._residual_scale_raw = _torch_nn.Parameter(
                _torch_mod.tensor([_softplus_inverse(float(residual_scale_init))], dtype=_torch_mod.float32)
            )

        def residual_scale(self):
            return _torch_nn.functional.softplus(self._residual_scale_raw)

        def encode_cond(self, cond_t):
            return self.cond_encoder(cond_t)

        def predict_coeff_norm(self, latent_t, basis_keys: list[str]):
            return _torch_mod.cat([self.coeff_heads[str(name)](latent_t) for name in basis_keys], dim=1)

        def decode_residual(self, latent_t, spatial_t):
            bsz, h, w, _ = spatial_t.shape
            point_t = self.point_encoder(spatial_t)
            latent_grid = latent_t[:, None, None, :].expand(bsz, h, w, self.latent_dim)
            dec_in = _torch_mod.cat([latent_grid, point_t], dim=-1)
            flat = dec_in.reshape(bsz * h * w, dec_in.shape[-1])
            if self.decoder_input_norm is not None:
                flat = self.decoder_input_norm(flat)
            residual = self.residual_decoder(flat).reshape(bsz, h, w, self.out_channels)
            return residual.permute(0, 3, 1, 2).contiguous()


else:  # pragma: no cover - only used when torch is unavailable at import time.
    _XyFourierAuxPointEncoder = None
    _CoordMLPPODResidualNet = None


def _build_mlp(
    *,
    torch: Any,
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    activation_name: str,
):
    nn = torch.nn
    layers: list[Any] = []
    dims = [int(input_dim), *[int(v) for v in hidden_dims], int(output_dim)]
    last = len(dims) - 2
    for idx, (fan_in, fan_out) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(int(fan_in), int(fan_out)))
        if idx != last:
            layers.append(_activation_module(nn, activation_name, cfg_prefix=_cfg_prefix()))
    return nn.Sequential(*layers)


class CoordMLPPODResidual(SpatialInput, PODField):
    """Condition-POD coarse model with a geometry-aware coordinate residual."""

    model_type = "coord_mlp_pod_residual"
    coefficient_loss_key = model_type
    tensor_supervision = False
    impl_version = COORD_MLP_POD_RESIDUAL_IMPL_VERSION
    requires_spatial_features = True
    requires_scaled_spatial_features = True

    def __init__(
        self,
        *,
        input_dim: int,
        grid_shape: tuple[int, int],
        out_channels: int = 4,
        output_keys: list[str] | None = None,
        input_feature_channels: list[str] | None = None,
        pod_basis_bundle: PODBasisBundle,
        model_cfg: dict[str, Any] | None = None,
        seed: int = 0,
        backend: str = "torch",
    ) -> None:
        self.input_dim = int(input_dim)
        self.grid_shape = tuple(int(v) for v in grid_shape)
        self.out_channels = int(out_channels)
        self.output_keys = list(output_keys or [f"out_{i}" for i in range(self.out_channels)])[: self.out_channels]
        self.backend = str(backend).strip().lower()
        if self.backend != "torch":
            raise ValueError(f"{_cfg_prefix()}.model_cfg.backend must be torch")
        self.model_cfg = normalize_coord_mlp_pod_residual_cfg(model_cfg)
        channels = list(input_feature_channels or ["x", "y", "mask_plasma", "distance_signed", "distance_any"])
        if len(channels) == 0:
            raise ValueError(f"{_cfg_prefix()}.input_features.features must be a non-empty list")
        if len(set(str(v) for v in channels)) != len(channels):
            raise ValueError(f"{_cfg_prefix()}.input_features.features must not contain duplicates")
        self.input_feature_channels = [str(v) for v in channels]
        self.spatial_feature_dim = int(len(self.input_feature_channels))
        if "x" in self.input_feature_channels and "y" in self.input_feature_channels:
            self.xy_indices = (
                self.input_feature_channels.index("x"),
                self.input_feature_channels.index("y"),
            )
        elif self.spatial_feature_dim >= 2:
            self.xy_indices = (0, 1)
        else:
            raise ValueError(f"{_cfg_prefix()}.input_features.features must include at least x/y-like channels")
        self._static_spatial_features: np.ndarray | None = None
        self._set_basis_layout(pod_basis_bundle)

        from plasma_surrogate.core.torch_backend import require_torch

        self.torch = require_torch()
        self.device = _resolve_torch_device(self.torch)
        self.torch.manual_seed(int(seed))
        nn = self.torch.nn
        point_cfg = dict(self.model_cfg["point_encoder"])
        if _XyFourierAuxPointEncoder is None or _CoordMLPPODResidualNet is None:
            raise RuntimeError("CoordMLPPODResidual requires torch modules to be available")
        point_encoder = _XyFourierAuxPointEncoder(
            spatial_feature_dim=self.spatial_feature_dim,
            xy_indices=self.xy_indices,
            include_xy_raw=bool(point_cfg["include_xy_raw"]),
            include_aux_raw=bool(point_cfg["include_aux_raw"]),
            n_frequencies=int(point_cfg["xy_fourier_frequencies"]),
            frequency_scale=float(point_cfg["xy_frequency_scale"]),
        )
        cond_encoder = _build_mlp(
            torch=self.torch,
            input_dim=self.input_dim,
            hidden_dims=list(self.model_cfg["cond_hidden"]),
            output_dim=int(self.model_cfg["latent_dim"]),
            activation_name="gelu",
        )
        residual_input_dim = int(self.model_cfg["latent_dim"]) + int(point_encoder.output_dim())
        residual_decoder = _build_mlp(
            torch=self.torch,
            input_dim=residual_input_dim,
            hidden_dims=list(self.model_cfg["residual_hidden"]),
            output_dim=self.out_channels,
            activation_name=str(self.model_cfg["residual_activation"]),
        )
        decoder_input_norm = (
            nn.LayerNorm(residual_input_dim) if bool(dict(self.model_cfg["decoder_input_norm"]).get("enabled", True)) else None
        )
        coeff_heads = nn.ModuleDict(
            {
                str(name): nn.Linear(int(self.model_cfg["latent_dim"]), int(self.basis_rank_by_var[name]))
                for name in self.basis_keys
            }
        )
        self.net = _CoordMLPPODResidualNet(
            cond_encoder=cond_encoder,
            coeff_heads=coeff_heads,
            point_encoder=point_encoder,
            residual_decoder=residual_decoder,
            decoder_input_norm=decoder_input_norm,
            latent_dim=int(self.model_cfg["latent_dim"]),
            out_channels=self.out_channels,
            residual_scale_init=float(self.model_cfg["residual_scale_init"]),
        )
        self._register_basis(pod_basis_bundle)

    def field_tensors(self, cond, spatial_features=None):
        cond_t, spatial_t = self._coordinate_inputs(cond, spatial_features)
        latent = self.net.encode_cond(cond_t)
        coefficients = self.net.predict_coeff_norm(latent, self.basis_keys)
        coarse = self._reconstruct_from_coeff_norm(coefficients)
        residual = self.net.decode_residual(latent, spatial_t)
        return coarse + self.net.residual_scale() * residual, coefficients


__all__ = [
    "COORD_MLP_POD_RESIDUAL_IMPL_VERSION",
    "CoordMLPPODResidual",
    "normalize_coord_mlp_pod_residual_cfg",
]
