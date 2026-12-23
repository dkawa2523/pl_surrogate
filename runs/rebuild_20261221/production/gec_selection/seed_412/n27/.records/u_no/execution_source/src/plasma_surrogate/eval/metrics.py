"""Evaluation metrics for the target-driven surrogate mainline."""

from __future__ import annotations

import numpy as np

from plasma_surrogate.core.physics_numeric import laplacian2d


def metric_mask(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Broadcast only across cases and channels, never across grid points."""
    m = np.asarray(mask)
    if not np.isfinite(m).all():
        raise ValueError("metrics require a finite evaluation mask")
    if len(shape) not in (2, 3, 4):
        raise ValueError(f"masked metrics require 2D/3D/4D tensors, got {shape}")
    if len(shape) == 2 and m.ndim == 3 and m.shape[0] == 1:
        m = m[0]
    if len(shape) == 3 and m.ndim == 4 and m.shape[1] == 1:
        m = m[:, 0]
    if len(shape) == 4 and m.ndim == 3:
        m = m[:, None]
    if m.ndim > len(shape) or m.shape[-2:] != shape[-2:]:
        raise ValueError(f"evaluation mask mismatch: expected {shape}, got {m.shape}")
    try:
        return np.broadcast_to(m if m.dtype == bool else m > 0.5, shape)
    except ValueError as exc:
        raise ValueError(f"evaluation mask mismatch: expected {shape}, got {m.shape}") from exc


def selected_pairs(
    y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select corresponding points once. Keep nonfinite values for reporting."""
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"metric shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    if mask is not None:
        active = metric_mask(mask, yt.shape)
        yt, yp = yt[active], yp[active]
    return np.asarray(yt, dtype=np.float64), np.asarray(yp, dtype=np.float64)


def _finite_pair_or_nan(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    yt, yp = selected_pairs(y_true, y_pred)
    if not yt.size or not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        return None
    return yt, yp


def finite_pair_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Count finite/non-finite paired values used by evaluation metrics."""

    yt, yp = selected_pairs(y_true, y_pred, mask)
    n_active = yt.size
    n_finite = np.count_nonzero(np.isfinite(yt) & np.isfinite(yp))
    n_nonfinite = n_active - n_finite
    return {
        "n_active": float(n_active),
        "n_finite": float(n_finite),
        "n_nonfinite": float(n_nonfinite),
        "finite_ratio": n_finite / n_active if n_active else 0.0,
    }


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pair = _finite_pair_or_nan(y_true, y_pred)
    if pair is None:
        return float("nan")
    yt, yp = pair
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pair = _finite_pair_or_nan(y_true, y_pred)
    if pair is None:
        return float("nan")
    yt, yp = pair
    return float(np.mean(np.abs(yt - yp)))


def rmse_by_var(y_true: dict[str, np.ndarray], y_pred: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: rmse(y_true[k], y_pred[k]) for k in y_true.keys()}


def rmse_masked(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> float:
    return rmse(*selected_pairs(y_true, y_pred, mask))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pair = _finite_pair_or_nan(y_true, y_pred)
    if pair is None:
        return float("nan")
    yt, yp = pair
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return float(1.0 - (ss_res / ss_tot))


def r2_by_var(y_true: dict[str, np.ndarray], y_pred: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: r2(y_true[k], y_pred[k]) for k in y_true.keys()}


def r2_masked(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> float:
    return r2(*selected_pairs(y_true, y_pred, mask))


def uniformity(values: np.ndarray) -> float:
    """Scale-invariant CV; undefined for empty, nonfinite or zero-mean values."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    if vals.size == 0:
        return float("nan")
    if not np.all(np.isfinite(vals)):
        return float("nan")
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    if (not np.isfinite(mean)) or (not np.isfinite(std)):
        return float("nan")
    return float(std / abs(mean)) if mean != 0.0 else float("nan")


def grid_laplacian_proxy(phi: np.ndarray, eps: np.ndarray | None = None) -> np.ndarray:
    """Unit-index Laplacian with optional pointwise permittivity weight."""
    f = np.asarray(phi, dtype=np.float32)
    if f.ndim == 2:
        f = f[None, ...]
    lap = laplacian2d(f)
    if eps is not None:
        lap = lap * np.broadcast_to(np.asarray(eps, dtype=np.float32), lap.shape)
    return lap


def bc_mae(phi: np.ndarray, bc_mask: np.ndarray, bc_value: np.ndarray | float = 0.0) -> float:
    p = np.asarray(phi, dtype=np.float32)
    m = np.asarray(bc_mask, dtype=np.float32)
    if p.ndim == 3:
        p = p[0]
    if np.isscalar(bc_value):
        v = np.full_like(m, float(bc_value), dtype=np.float32)
    else:
        v = np.asarray(bc_value, dtype=np.float32)
    active = m > 0.5
    if not np.any(active):
        return float("nan")
    pred, target = p[active].astype(np.float64), v[active].astype(np.float64)
    if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(target))):
        return float("nan")
    return float(np.mean(np.abs(pred - target)))


def boundary_band_mask(
    mask_plasma: np.ndarray,
    distance_any: np.ndarray,
    delta_edge: float = 1.5,
    wafer_mask: np.ndarray | None = None,
    wafer_only: bool = False,
) -> np.ndarray:
    m = (np.asarray(mask_plasma, dtype=np.float32) > 0.5) & (np.asarray(distance_any, dtype=np.float32) <= float(delta_edge))
    if wafer_only:
        if wafer_mask is None:
            raise ValueError("inference boundary_operator.wafer_only requires a wafer_mask")
        m = m & (np.asarray(wafer_mask, dtype=np.float32) > 0.5)
    return m.astype(np.float32)


def boundary_gamma_proxy(
    density: np.ndarray,
    te: np.ndarray,
    phi: np.ndarray,
    mask_band: np.ndarray,
) -> np.ndarray:
    dens = np.asarray(density, dtype=np.float32)
    tt = np.asarray(te, dtype=np.float32)
    p = np.asarray(phi, dtype=np.float32)
    m = np.asarray(mask_band, dtype=np.float32) > 0.5
    gy, gx = np.gradient(p, edge_order=1)
    e_mag = np.sqrt(gx**2 + gy**2).astype(np.float32)
    gamma = dens * np.sqrt(np.maximum(tt, 0.0) + 1e-6) * e_mag
    return gamma[m].astype(np.float32)
