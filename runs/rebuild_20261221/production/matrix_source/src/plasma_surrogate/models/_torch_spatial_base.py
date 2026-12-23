"""Torch wrapper for models consuming conditions and declared spatial fields."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.models._torch_spatial_common import (
    TorchNetwork,
    _resolve_batched_spatial_features,
    _resolve_torch_device,
    _validate_static_spatial_features,
)


class TorchField(TorchNetwork):
    """The caller owns the graph and chooses training or evaluation mode."""

    with_rho_eff_head = False
    tensor_supervision = True

    def _condition(self, cond: np.ndarray):
        array = np.asarray(cond, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        if array.ndim != 2 or array.shape[1] != self.input_dim:
            raise ValueError(f"{self.model_type} cond must be [B,{self.input_dim}], got {array.shape}")
        if not len(array) or not np.isfinite(array).all():
            raise ValueError(f"{self.model_type} cond must contain at least one case and only finite values")
        return self.torch.as_tensor(array, device=self.device)

    def forward(self, cond: np.ndarray, spatial_features: np.ndarray | None = None) -> np.ndarray:
        self.net.eval()
        with self.torch.no_grad():
            fields, _ = self.field_tensors(cond, spatial_features)
        return fields[:, : self.out_channels].cpu().numpy()

    def predict_fields(self, cond: np.ndarray, spatial_features: np.ndarray | None = None) -> dict[str, np.ndarray]:
        self.net.eval()
        with self.torch.no_grad():
            fields, _ = self.field_tensors(cond, spatial_features)
        values = fields.cpu().numpy()
        keys = list(self.output_keys)
        if self.with_rho_eff_head:
            keys.append("rho_eff")
        return {name: values[:, i : i + 1] for i, name in enumerate(keys)}


class SpatialInput:
    """Static and per-case inputs share the same ordered channel layout."""

    requires_spatial_features = True
    requires_scaled_spatial_features = False

    def _torch_label(self) -> str:
        return str(getattr(self, "_spatial_label", self.model_type)).strip().lower()

    def _init_torch_device(self) -> None:
        self.device = _resolve_torch_device(self.torch)

    def _ensure_net_device(self) -> None:
        if getattr(self, "net", None) is not None:
            self.net.to(self.device)

    def set_static_spatial_features(self, spatial_features: np.ndarray | None) -> None:
        if spatial_features is None:
            self._static_spatial_features = None
            return
        self._static_spatial_features = _validate_static_spatial_features(
            spatial_features,
            grid_shape=self.grid_shape,
            spatial_feature_dim=self.spatial_feature_dim,
            label=self._torch_label(),
        )

    def _resolve_spatial_features(self, cond: np.ndarray, spatial_features: np.ndarray | None) -> np.ndarray:
        return _resolve_batched_spatial_features(
            cond,
            spatial_features,
            static_spatial_features=self._static_spatial_features,
            grid_shape=self.grid_shape,
            spatial_feature_dim=self.spatial_feature_dim,
            label=self._torch_label(),
            explicit_requirement_message=(
                f"{self._torch_label()} requires explicit geom_feature_pack spatial features for channels "
                f"{self.input_feature_channels}"
            ),
        )

    def _coordinate_inputs(self, cond, spatial_features):
        cond_t = self._condition(cond)
        spatial = self._resolve_spatial_features(cond, spatial_features)
        return cond_t, self.torch.as_tensor(spatial, device=self.device)


class _TorchSpatialFieldMixin(SpatialInput, TorchField):
    """Convolutional grids consume channels of conditions and spatial fields."""

    def _torch_forward(self, xt):
        return self.net(xt)

    def field_tensors(self, cond, spatial_features=None):
        cond_t, spatial_t = self._coordinate_inputs(cond, spatial_features)
        cond_map = cond_t[:, None, None, :].expand(-1, *self.grid_shape, -1)
        features = self.torch.cat((cond_map, spatial_t), dim=-1).movedim(-1, 1)
        return self._torch_forward(features), None
