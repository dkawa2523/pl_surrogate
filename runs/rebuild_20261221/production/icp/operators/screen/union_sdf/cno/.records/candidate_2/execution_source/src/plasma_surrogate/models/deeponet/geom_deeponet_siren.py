"""Geometry-aware DeepONet + SIREN trunk baseline (torch-only)."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.models._config import checked_config

from plasma_surrogate.models._torch_spatial_base import SpatialInput, TorchField
from plasma_surrogate.models._torch_spatial_common import (
    _build_unit_coord_grid,
    _resolve_torch_device,
)


def normalize_geom_deeponet_siren_cfg(raw_cfg: dict[str, Any] | None) -> dict[str, Any]:
    cfg = checked_config(raw_cfg, path="models.geom_deeponet_siren.model_cfg.geom_deeponet_siren_cfg", allowed={
        "latent_dim", "trunk_hidden", "trunk_layers", "branch_hidden", "branch_layers", "dropout", "trunk_w0",
    })
    latent_dim = int(cfg.get("latent_dim", 48))
    trunk_hidden = int(cfg.get("trunk_hidden", 64))
    trunk_layers = int(cfg.get("trunk_layers", 3))
    branch_hidden = int(cfg.get("branch_hidden", 128))
    branch_layers = int(cfg.get("branch_layers", 2))
    dropout = float(cfg.get("dropout", 0.0))
    trunk_w0 = float(cfg.get("trunk_w0", 30.0))
    if latent_dim < 1:
        raise ValueError("models.geom_deeponet_siren.model_cfg.geom_deeponet_siren_cfg.latent_dim must be >= 1")
    if trunk_hidden < 1:
        raise ValueError("models.geom_deeponet_siren.model_cfg.geom_deeponet_siren_cfg.trunk_hidden must be >= 1")
    if trunk_layers < 1:
        raise ValueError("models.geom_deeponet_siren.model_cfg.geom_deeponet_siren_cfg.trunk_layers must be >= 1")
    if branch_hidden < 1:
        raise ValueError("models.geom_deeponet_siren.model_cfg.geom_deeponet_siren_cfg.branch_hidden must be >= 1")
    if branch_layers < 1:
        raise ValueError("models.geom_deeponet_siren.model_cfg.geom_deeponet_siren_cfg.branch_layers must be >= 1")
    if not np.isfinite(dropout) or dropout < 0.0 or dropout >= 1.0:
        raise ValueError("models.geom_deeponet_siren.model_cfg.geom_deeponet_siren_cfg.dropout must be in [0, 1)")
    if not np.isfinite(trunk_w0) or trunk_w0 <= 0.0:
        raise ValueError("models.geom_deeponet_siren.model_cfg.geom_deeponet_siren_cfg.trunk_w0 must be > 0")
    return {
        "latent_dim": int(latent_dim),
        "trunk_hidden": int(trunk_hidden),
        "trunk_layers": int(trunk_layers),
        "branch_hidden": int(branch_hidden),
        "branch_layers": int(branch_layers),
        "dropout": float(dropout),
        "trunk_w0": float(trunk_w0),
    }


class GeomDeepONetSIREN(SpatialInput, TorchField):
    tensor_supervision = False
    """Experimental DeepONet variant with SIREN trunk over geometry features."""

    model_type = "geom_deeponet_siren"
    impl_version = "geom_deeponet_siren_v1"
    requires_spatial_features = True
    requires_scaled_spatial_features = False

    def __init__(
        self,
        *,
        input_dim: int,
        grid_shape: tuple[int, int],
        out_channels: int = 3,
        output_keys: list[str] | None = None,
        seed: int = 0,
        with_rho_eff_head: bool = False,
        input_feature_channels: list[str] | None = None,
        geom_deeponet_siren_cfg: dict[str, Any] | None = None,
        backend: str = "torch",
    ) -> None:
        self.input_dim = int(input_dim)
        self.grid_shape = tuple(int(v) for v in grid_shape)
        self.out_channels = int(out_channels)
        if output_keys is None:
            self.output_keys = [f"target_{i}" for i in range(self.out_channels)]
        else:
            self.output_keys = list(output_keys)[: self.out_channels]
        self.with_rho_eff_head = bool(with_rho_eff_head)
        self.raw_out_channels = int(self.out_channels + (1 if self.with_rho_eff_head else 0))
        self.backend = str(backend).strip().lower()
        if self.backend != "torch":
            raise ValueError("models.geom_deeponet_siren.model_cfg.backend must be torch")

        channels = [str(v) for v in list(input_feature_channels or ["x", "y"])]
        if len(channels) == 0:
            raise ValueError("models.geom_deeponet_siren.input_features.features must be non-empty")
        if len(set(channels)) != len(channels):
            raise ValueError("models.geom_deeponet_siren.input_features.features must not contain duplicates")
        self.input_feature_channels = channels
        self.spatial_feature_dim = int(len(self.input_feature_channels))
        self.geom_deeponet_siren_cfg = normalize_geom_deeponet_siren_cfg(geom_deeponet_siren_cfg)
        self.coord_grid = _build_unit_coord_grid(self.grid_shape)
        self._static_spatial_features: np.ndarray | None = None

        from plasma_surrogate.core.torch_backend import require_torch

        self.torch = require_torch()
        self.device = _resolve_torch_device(self.torch)
        self.torch.manual_seed(int(seed))
        nn = self.torch.nn

        latent_dim = int(self.geom_deeponet_siren_cfg["latent_dim"])
        trunk_hidden = int(self.geom_deeponet_siren_cfg["trunk_hidden"])
        trunk_layers = int(self.geom_deeponet_siren_cfg["trunk_layers"])
        branch_hidden = int(self.geom_deeponet_siren_cfg["branch_hidden"])
        branch_layers = int(self.geom_deeponet_siren_cfg["branch_layers"])
        dropout = float(self.geom_deeponet_siren_cfg["dropout"])
        trunk_w0 = float(self.geom_deeponet_siren_cfg["trunk_w0"])

        class _Sine(nn.Module):
            def __init__(self, *, w0: float) -> None:
                super().__init__()
                self.w0 = float(w0)

            def forward(self, x):
                return self.torch.sin(self.w0 * x)

            @property
            def torch(self):
                import torch as _torch

                return _torch

        class _SirenMLP(nn.Module):
            def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int, w0: float) -> None:
                super().__init__()
                layers: list[Any] = []
                dims = [int(in_dim)] + [int(hidden_dim)] * int(max(int(n_layers), 1))
                for i in range(len(dims) - 1):
                    layers.append(nn.Linear(dims[i], dims[i + 1]))
                    layers.append(_Sine(w0=w0 if i == 0 else 1.0))
                layers.append(nn.Linear(dims[-1], int(out_dim)))
                self.net = nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x)

        class _BranchMLP(nn.Module):
            def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int, dropout: float) -> None:
                super().__init__()
                layers: list[Any] = []
                dims = [int(in_dim)] + [int(hidden_dim)] * int(max(int(n_layers), 1))
                for i in range(len(dims) - 1):
                    layers.append(nn.Linear(dims[i], dims[i + 1]))
                    layers.append(nn.GELU())
                    if float(dropout) > 0.0:
                        layers.append(nn.Dropout(float(dropout)))
                layers.append(nn.Linear(dims[-1], int(out_dim)))
                self.net = nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x)

        self.net = nn.Module()
        self.net.trunk = _SirenMLP(
            in_dim=int(self.spatial_feature_dim),
            hidden_dim=int(trunk_hidden),
            out_dim=int(latent_dim),
            n_layers=int(trunk_layers),
            w0=float(trunk_w0),
        )
        self.net.branch = _BranchMLP(
            in_dim=int(self.input_dim),
            hidden_dim=int(branch_hidden),
            out_dim=int(self.raw_out_channels * latent_dim),
            n_layers=int(branch_layers),
            dropout=float(dropout),
        )
        self.net.out_bias = nn.Parameter(self.torch.zeros((self.raw_out_channels,), dtype=self.torch.float32))
        self.net.to(self.device)

    def field_tensors(self, cond, spatial_features=None):
        cond_t, spatial_t = self._coordinate_inputs(cond, spatial_features)
        bsz = cond_t.shape[0]
        latent_dim = self.geom_deeponet_siren_cfg["latent_dim"]
        branch = self.net.branch(cond_t).reshape(bsz, self.raw_out_channels, latent_dim)
        trunk = self.net.trunk(spatial_t.reshape(-1, self.spatial_feature_dim))
        fields = self.torch.einsum("bol,bnl->bon", branch, trunk.reshape(bsz, -1, latent_dim))
        fields = fields + self.net.out_bias.reshape(1, self.raw_out_channels, 1)
        return fields.reshape(bsz, self.raw_out_channels, *self.grid_shape), None

    def _torch_step_reference(self):
        return self.net.branch.net[0].weight, self.net.trunk.net[-1].weight


__all__ = ["GeomDeepONetSIREN", "normalize_geom_deeponet_siren_cfg"]
