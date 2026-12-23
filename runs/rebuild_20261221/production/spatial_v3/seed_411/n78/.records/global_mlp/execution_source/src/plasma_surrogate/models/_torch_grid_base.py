"""Shared constructor and public methods for Torch grid-to-field models."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.models.heads.role_grouped import (
    configure_output_head_metadata,
)
from plasma_surrogate.models._torch_spatial_base import _TorchSpatialFieldMixin
from plasma_surrogate.models._torch_spatial_common import _build_unit_coord_grid


class _TorchGridFieldBaseline(_TorchSpatialFieldMixin):
    """Shared wrapper for torch-based grid field models with spatial features."""

    def __init__(
        self,
        *,
        input_dim: int,
        grid_shape: tuple[int, int],
        out_channels: int,
        output_keys: list[str] | None,
        seed: int,
        with_rho_eff_head: bool,
        input_feature_channels: list[str] | None,
        backend: str,
        cfg_prefix: str,
        default_output_keys: list[str],
        impl_version: str,
        output_heads: dict[str, Any] | None = None,
        target_role_schema: dict[str, Any] | None = None,
    ) -> None:
        self.input_dim = int(input_dim)
        self.grid_shape = tuple(grid_shape)
        self.out_channels = int(out_channels)
        if output_keys is None:
            base = list(default_output_keys)
            extra = [f"out_{i}" for i in range(max(0, self.out_channels - len(base)))]
            self.output_keys = (base + extra)[: self.out_channels]
        else:
            self.output_keys = list(output_keys)[: self.out_channels]
        self.with_rho_eff_head = bool(with_rho_eff_head)
        self.raw_out_channels = self.out_channels + (1 if self.with_rho_eff_head else 0)
        self.backend = str(backend).strip().lower()
        if self.backend != "torch":
            raise ValueError(f"{type(self).__name__} supports only backend='torch'")
        self._config_prefix = str(cfg_prefix)
        self._spatial_label = str(getattr(self, "model_type", type(self).__name__))
        configure_output_head_metadata(
            self,
            output_heads=output_heads,
            output_keys=list(self.output_keys),
            target_role_schema=dict(target_role_schema or {}),
            cfg_prefix=self._config_prefix,
        )

        channels = list(input_feature_channels or ["x", "y"])
        if len(channels) == 0:
            raise ValueError(f"{cfg_prefix}.input_features.features must be a non-empty list")
        if len(set(channels)) != len(channels):
            raise ValueError(f"{cfg_prefix}.input_features.features must not contain duplicates")
        self.input_feature_channels = [str(v) for v in channels]
        self.spatial_feature_dim = int(len(self.input_feature_channels))
        self.feature_dim = int(self.input_dim + self.spatial_feature_dim)
        self.impl_version = impl_version
        self.coord = _build_unit_coord_grid(self.grid_shape)
        self._static_spatial_features: np.ndarray | None = None

        from plasma_surrogate.core.torch_backend import require_torch

        torch = require_torch()
        torch.manual_seed(int(seed))
        self.torch = torch
        self.device = torch.device("cuda" if bool(torch.cuda.is_available()) else "cpu")
        self.net: Any = None

    def _torch_step_reference(self):
        if hasattr(self.net, "step_reference"):
            reference = self.net.step_reference()
            if isinstance(reference, tuple):
                return reference
        if getattr(self.net, "head", None) is not None:
            return self.net.in_proj.weight, self.net.head.step_reference()
        return self.net.in_proj.weight, self.net.post[-1].weight
