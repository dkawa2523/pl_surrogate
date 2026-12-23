"""Shared private helpers for torch models with explicit spatial feature maps."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.core.torch_backend import require_torch, torch_runtime_available


# NumPy-only installations can import the product without a torch runtime.
TorchModule = require_torch().nn.Module if torch_runtime_available() else object


def _build_unit_coord_grid(grid_shape: tuple[int, int]) -> np.ndarray:
    h, w = tuple(grid_shape)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)
    yv, xv = np.meshgrid(yy, xx, indexing="ij")
    return np.stack([xv, yv], axis=-1).astype(np.float32)


def _validate_static_spatial_features(
    spatial_features: np.ndarray,
    *,
    grid_shape: tuple[int, int],
    spatial_feature_dim: int,
    label: str,
) -> np.ndarray:
    arr = np.asarray(spatial_features, dtype=np.float32)
    h, w = tuple(grid_shape)
    if arr.ndim != 3:
        raise ValueError(f"{label} spatial features must be [H,W,C], got {arr.shape}")
    if tuple(arr.shape[:2]) != (h, w):
        raise ValueError(f"{label} spatial features shape mismatch: expected {(h, w, arr.shape[2])}, got {arr.shape}")
    if int(arr.shape[2]) != int(spatial_feature_dim):
        raise ValueError(
            f"{label} spatial feature channels mismatch: expected {int(spatial_feature_dim)}, got {int(arr.shape[2])}"
        )
    return arr.astype(np.float32)


def _resolve_batched_spatial_features(
    cond: np.ndarray,
    spatial_features: np.ndarray | None,
    *,
    static_spatial_features: np.ndarray | None,
    grid_shape: tuple[int, int],
    spatial_feature_dim: int,
    label: str,
    explicit_requirement_message: str | None = None,
) -> np.ndarray:
    x = np.asarray(cond, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    bsz = int(x.shape[0])
    h, w = tuple(grid_shape)
    src = spatial_features if spatial_features is not None else static_spatial_features
    if src is None:
        if explicit_requirement_message:
            raise ValueError(str(explicit_requirement_message))
        raise ValueError(f"{label} input_features requires explicit spatial features")

    arr = np.asarray(src, dtype=np.float32)
    if arr.ndim == 3:
        if tuple(arr.shape[:2]) != (h, w):
            raise ValueError(f"{label} spatial features shape mismatch: expected {(h, w)}, got {arr.shape[:2]}")
        if int(arr.shape[2]) != int(spatial_feature_dim):
            raise ValueError(
                f"{label} spatial feature channels mismatch: expected {int(spatial_feature_dim)}, got {int(arr.shape[2])}"
            )
        return np.repeat(arr[None, ...], bsz, axis=0).astype(np.float32)
    if arr.ndim == 4:
        if tuple(arr.shape[1:3]) != (h, w):
            raise ValueError(f"{label} spatial features shape mismatch: expected {(h, w)}, got {arr.shape[1:3]}")
        if int(arr.shape[3]) != int(spatial_feature_dim):
            raise ValueError(
                f"{label} spatial feature channels mismatch: expected {int(spatial_feature_dim)}, got {int(arr.shape[3])}"
            )
        if int(arr.shape[0]) == bsz:
            return arr.astype(np.float32)
        if int(arr.shape[0]) == 1:
            return np.repeat(arr, bsz, axis=0).astype(np.float32)
        raise ValueError(f"{label} spatial features batch mismatch: cond batch={bsz}, features batch={arr.shape[0]}")
    raise ValueError(f"{label} spatial features must be [H,W,C] or [B,H,W,C], got {arr.shape}")


def _state_dict_numpy_torch(net: Any) -> dict[str, np.ndarray]:
    return {
        f"torch::{name}": tensor.detach().cpu().numpy().copy()
        for name, tensor in net.state_dict().items()
    }


def _resolve_torch_device(torch: Any) -> Any:
    return torch.device("cuda" if bool(torch.cuda.is_available()) else "cpu")


def _load_state_dict_numpy_torch(net: Any, state: dict[str, np.ndarray]) -> None:
    torch = require_torch()
    tensors = {}
    for key, value in state.items():
        if not key.startswith("torch::"):
            raise ValueError(f"Unexpected torch state key {key!r}")
        tensors[key.removeprefix("torch::")] = torch.from_numpy(np.asarray(value))
    try:
        net.load_state_dict(tensors, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Invalid torch state: {exc}") from exc


class TorchNetwork:
    """NumPy archive boundary for models whose torch module is net."""

    def state_dict_numpy(self) -> dict[str, np.ndarray]:
        return _state_dict_numpy_torch(self.net)

    def load_state_dict_numpy(self, state: dict[str, np.ndarray]) -> None:
        _load_state_dict_numpy_torch(self.net, state)
