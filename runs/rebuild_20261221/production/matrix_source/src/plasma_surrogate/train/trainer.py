"""Mainline trainers for baseline surrogate models."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from plasma_surrogate.models._config import checked_config

from plasma_surrogate.core.artifact_store import ArtifactStore
from plasma_surrogate.core.physics_contract import resolve_epoch_scaled_physics
from plasma_surrogate.core.target_roles import resolve_physics_symbol_keys
from plasma_surrogate.models.unet.simple_unet import UNetBaseline
from plasma_surrogate.train.artifact_writers import (
    save_numpy_optimization_diagnostics,
    save_physics_terms,
    save_resolved_physics,
    save_training_progress,
)
from plasma_surrogate.train.loss_composer import compose_numpy, compose_supervised_numpy, compose_supervised_torch
from plasma_surrogate.train.losses import laplacian2d
from plasma_surrogate.train.physics_terms import active_physics_weights
from plasma_surrogate.preprocessing.spatial_features import materialize_case_spatial_batch
from plasma_surrogate.train.selection import ValidationSelection
from plasma_surrogate.train.spatial_supervision import (
    materialize_supervised_geometry,
    objective_boundary_distance_channels,
    slice_case_map,
)


@dataclass
class TrainOutput:
    history: list[dict[str, float]]
    model: Any


def _mse_grad(x: np.ndarray, pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    err = pred - target
    loss = float(np.mean(err**2))
    grad_y = (2.0 / pred.shape[0]) * err
    grad_w = x.T @ grad_y
    grad_b = np.sum(grad_y, axis=0)
    return grad_w.astype(np.float32), grad_b.astype(np.float32), loss


def _forward_model(model: Any, x: np.ndarray, *, training: bool) -> np.ndarray:
    try:
        return model.forward(x, training=training)
    except TypeError:
        return model.forward(x)


def _backward_model(model: Any, grad_output: np.ndarray, *, lr: float, weight_decay: float = 0.0) -> bool:
    if hasattr(model, "backward"):
        model.backward(grad_output, lr=lr, weight_decay=weight_decay)
        return True
    return False


def _resolve_numpy_trainer_physics_fields(
    pred_fields: np.ndarray,
    y_vars: list[str],
    physics_cfg: dict[str, Any] | None,
) -> tuple[dict[str, np.ndarray], int]:
    cfg = dict(physics_cfg or {})
    role_schema = cfg.get("target_role_schema")
    if role_schema is None:
        role_schema = cfg.get("target_roles")
    resolved = resolve_physics_symbol_keys(
        [str(v) for v in y_vars],
        symbols=dict(cfg.get("symbols", {}) or {}),
        target_role_schema=dict(role_schema or {}),
        required=("potential",),
        context="physics-aware training",
    )
    potential_key = resolved["potential"]
    return (
        {key: np.asarray(pred_fields[:, idx], dtype=np.float32) for idx, key in enumerate(y_vars)},
        int(y_vars.index(potential_key)),
    )


def _resolve_numpy_trainer_potential_index(
    y_vars: list[str],
    *,
    physics_cfg: dict[str, Any] | None = None,
    loss_cfg: dict[str, Any] | None = None,
) -> int:
    cfg = dict(physics_cfg or {})
    loss = dict(loss_cfg or {})
    role_schema = cfg.get("target_role_schema") or loss.get("target_role_schema") or cfg.get("target_roles")
    resolved = resolve_physics_symbol_keys(
        [str(v) for v in y_vars],
        symbols=dict(cfg.get("symbols", {}) or {}),
        target_role_schema=dict(role_schema or {}),
        required=("potential",),
        context="rho auxiliary training",
    )
    return int(y_vars.index(resolved["potential"]))


def _rho_auxiliary_error(raw_pred: np.ndarray, targets: np.ndarray, potential_index: int) -> np.ndarray:
    out_channels = targets.shape[1]
    if raw_pred.shape[1] <= out_channels:
        raise ValueError("train.physics.terms.rho received no auxiliary rho_eff prediction")
    rho_pred = raw_pred[:, out_channels : out_channels + 1]
    return rho_pred + laplacian2d(targets[:, potential_index])[:, None]


def _model_output_keys(model: Any) -> list[str]:
    keys = [str(v) for v in list(getattr(model, "output_keys", []) or [])]
    if keys:
        return keys
    n_outputs = int(getattr(model, "out_channels", 0) or 0)
    return [f"target_{idx}" for idx in range(max(n_outputs, 0))]


def resolve_adamw_config(raw: dict[str, Any] | None, *, default_lr: float, path: str) -> dict[str, Any]:
    cfg = checked_config(raw, path=path,
        allowed={"type", "lr", "weight_decay", "betas", "eps", "schedule", "warmup_epochs"})
    opt_type = str(cfg.get("type", "adamw")).strip().lower()
    if opt_type != "adamw":
        raise ValueError(f"{path}.type must be: adamw")
    lr = float(cfg.get("lr", default_lr))
    if not np.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"{path}.lr must be > 0")
    weight_decay = float(cfg.get("weight_decay", 0.0))
    if not np.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(f"{path}.weight_decay must be >= 0")
    betas_raw = cfg.get("betas", [0.9, 0.999])
    if not isinstance(betas_raw, list) or len(betas_raw) != 2:
        raise ValueError(f"{path}.betas must be [beta1, beta2]")
    beta1 = float(betas_raw[0])
    beta2 = float(betas_raw[1])
    if not (0 <= beta1 < 1 and 0 <= beta2 < 1):
        raise ValueError(f"{path}.betas must both be in [0,1)")
    eps = float(cfg.get("eps", 1.0e-8))
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"{path}.eps must be > 0")
    schedule = str(cfg.get("schedule", "none")).strip().lower()
    if schedule not in {"none", "cosine"}:
        raise ValueError(f"{path}.schedule must be one of: none, cosine")
    warmup_epochs = int(max(int(cfg.get("warmup_epochs", 0)), 0))
    return {
        "type": opt_type,
        "lr": lr,
        "weight_decay": weight_decay,
        "betas": (beta1, beta2),
        "eps": eps,
        "schedule": schedule,
        "warmup_epochs": warmup_epochs,
    }


def set_optimizer_epoch_lr(optimizer: Any, *, base_lr: float, epoch: int, epochs: int, schedule: str, warmup_epochs: int) -> float:
    if warmup_epochs > 0 and epoch < warmup_epochs:
        scale = float(epoch + 1) / float(max(warmup_epochs, 1))
    elif schedule == "cosine":
        tail = max(int(epochs) - int(warmup_epochs), 1)
        t = float(max(epoch - warmup_epochs, 0)) / float(max(tail - 1, 1))
        scale = 0.5 * (1.0 + float(np.cos(np.pi * t)))
    else:
        scale = 1.0
    lr_now = float(base_lr) * float(scale)
    for group in optimizer.param_groups:
        group["lr"] = lr_now
    return lr_now


def _resolve_global_grad_scale(
    grad_scale_cfg: dict[str, Any] | None,
    *,
    mask: np.ndarray | None,
    grid_shape: tuple[int, int],
) -> float:
    cfg = checked_config(grad_scale_cfg, path="train.<model>.grad_scale",
        allowed={"mode", "fixed_value", "auto_ref", "auto_power"})
    raw_mode = cfg.get("mode", "off")
    if isinstance(raw_mode, bool):
        mode = "auto" if raw_mode else "off"
    else:
        mode = str(raw_mode).strip().lower()
    if mode == "on":
        mode = "auto"
    if mode == "off":
        return 1.0
    if mode == "fixed":
        return float(max(float(cfg.get("fixed_value", 1.0)), 0.0))
    if mode == "auto":
        auto_ref = str(cfg.get("auto_ref", "active_pixels")).strip().lower()
        auto_power = float(cfg.get("auto_power", 0.5))
        if auto_ref not in {"active_pixels", "total_pixels"}:
            raise ValueError("global_mlp.grad_scale.auto_ref must be one of: active_pixels, total_pixels")
        if auto_ref == "active_pixels" and mask is not None:
            m = np.asarray(mask, dtype=np.float32)
            if m.ndim == 3 and int(m.shape[0]) == 1:
                m = m[0]
            if m.ndim == 2:
                ref = float(np.sum(m > 0.5))
            else:
                ref = float(grid_shape[0] * grid_shape[1])
        else:
            ref = float(grid_shape[0] * grid_shape[1])
        return float(max(ref, 1.0) ** auto_power)
    raise ValueError("global_mlp.grad_scale.mode must be one of: off, auto, fixed")


def _clip_grad_global_norm(grad: np.ndarray, clip_norm: float) -> np.ndarray:
    c = float(clip_norm)
    if c <= 0.0:
        return grad
    nrm = float(grad.norm()) if hasattr(grad, "detach") else float(np.linalg.norm(grad.reshape(-1)))
    if nrm <= c or nrm <= 0.0:
        return grad
    return grad * (c / nrm)


def _clip_grad_per_sample_norm(grad: np.ndarray, clip_norm: float) -> np.ndarray:
    c = float(clip_norm)
    if c <= 0.0:
        return grad
    if hasattr(grad, "detach"):
        nrm = grad.reshape(grad.shape[0], -1).norm(dim=1)
        scale = nrm.new_ones(nrm.shape)
        active = nrm > c
        scale[active] = c / nrm[active].clamp_min(1e-12)
        return grad * scale.reshape((grad.shape[0],) + (1,) * (grad.ndim - 1))
    g = np.asarray(grad, dtype=np.float32)
    flat = g.reshape(g.shape[0], -1)
    nrm = np.linalg.norm(flat, axis=1)
    scale = np.ones_like(nrm, dtype=np.float32)
    active = nrm > c
    scale[active] = c / np.maximum(nrm[active], 1e-12)
    scale_shape = (g.shape[0],) + (1,) * (g.ndim - 1)
    return g * scale.reshape(scale_shape)


def _tensor_supervision_available(model: Any, loss_cfg: dict[str, Any] | None) -> bool:
    """Numerical capability; NumPy physics and its raw gradients stay in their lane."""
    supervised = dict(dict(loss_cfg or {}).get("supervised", {}) or {})
    return (
        model.tensor_supervision
        and str(supervised.get("sample_mean_group_mode", "batch")).strip().lower() == "batch"
    )


def _raw_gradient_diagnostics(grad: Any) -> tuple[float, float]:
    if hasattr(grad, "detach"):
        norms = grad.reshape(grad.shape[0], -1).norm(dim=1)
        return float(norms.mean()), float((grad != 0).float().mean())
    return (float(np.mean(np.linalg.norm(grad.reshape(grad.shape[0], -1), axis=1))),
            float(np.mean(np.abs(grad) > 0.0)))


def _resolve_global_clip(
    *,
    grad_clip_cfg: dict[str, Any] | None,
    mask: np.ndarray | None,
    grid_shape: tuple[int, int],
    out_channels: int,
) -> tuple[str, float]:
    cfg = checked_config(grad_clip_cfg, path="train.<model>.grad_clip", allowed={"mode", "norm", "adaptive_by_dim"})
    raw_mode = cfg.get("mode", "off")
    if isinstance(raw_mode, bool):
        mode = "global" if raw_mode else "off"
    else:
        mode = str(raw_mode).strip().lower()
    if mode == "on":
        mode = "global"
    if mode not in {"off", "global", "per_sample"}:
        raise ValueError("global_mlp.grad_clip.mode must be one of: off, global, per_sample")
    base_norm = float(cfg.get("norm", 0.0))
    if mode == "off" or base_norm <= 0.0:
        return "off", 0.0
    adaptive = bool(cfg.get("adaptive_by_dim", False))
    if not adaptive:
        return mode, float(base_norm)

    if mask is not None:
        m = np.asarray(mask, dtype=np.float32)
        if m.ndim == 3 and int(m.shape[0]) == 1:
            m = m[0]
        active_pixels = float(np.sum(m > 0.5)) if m.ndim == 2 else float(grid_shape[0] * grid_shape[1])
    else:
        active_pixels = float(grid_shape[0] * grid_shape[1])
    factor = np.sqrt(max(active_pixels * float(max(out_channels, 1)), 1.0))
    return mode, float(base_norm) * float(factor)


def _resolve_clip_contract(
    optimizer_contract: dict[str, Any] | None,
    *,
    default_mode: str = "off",
    default_norm: float = 0.0,
    adaptive_ref_count: float = 1.0,
    out_channels: int = 1,
    mode_error_prefix: str = "train.optimizer_contract.grad_clip",
) -> tuple[str, float]:
    raw = dict(optimizer_contract or {})
    cfg = dict(raw.get("grad_clip", raw))
    raw_mode = cfg.get("mode", default_mode)
    if isinstance(raw_mode, bool):
        mode = "global" if raw_mode else "off"
    else:
        mode = str(raw_mode).strip().lower()
    if mode == "on":
        mode = "global"
    if mode not in {"off", "global", "per_sample"}:
        raise ValueError(f"{mode_error_prefix}.mode must be one of: off, global, per_sample")
    norm = float(cfg.get("norm", default_norm))
    if mode == "off" or norm <= 0.0:
        return "off", 0.0
    if bool(cfg.get("adaptive_by_dim", False)):
        factor = np.sqrt(max(float(adaptive_ref_count) * float(max(out_channels, 1)), 1.0))
        norm = norm * float(factor)
    return mode, float(norm)


def _is_effective_clip(
    *,
    clip_ratio: float,
    threshold: float,
    direction: str,
) -> bool:
    mode = str(direction).strip().lower()
    if mode == "lt":
        return float(clip_ratio) < float(threshold)
    if mode == "gt":
        return float(clip_ratio) > float(threshold)
    raise ValueError("train.optimizer_contract.diagnostics.alert.clip_effective_direction must be one of: lt, gt")


def train_one_epoch_global(
    model: Any,
    cond_matrix: np.ndarray,
    y_flat: np.ndarray,
    lr: float = 1e-3,
) -> float:
    pred = _forward_model(model, cond_matrix, training=True)
    err = pred - y_flat
    loss = float(np.mean(err**2))
    grad_y = (2.0 / float(max(pred.size, 1))) * err
    if not _backward_model(model, grad_y.astype(np.float32), lr=lr):
        grad_w, grad_b, _ = _mse_grad(cond_matrix, pred, y_flat)
        model.W -= lr * grad_w
        model.b -= lr * grad_b
    return loss


def train_one_epoch_global_physics(
    model: Any,
    cond_matrix: np.ndarray,
    y_field: np.ndarray,
    lr: float = 1e-3,
    physics_cfg: dict[str, Any] | None = None,
    resolved_terms: list[dict[str, Any]] | None = None,
    loss_cfg: dict[str, Any] | None = None,
    supervised_mask: np.ndarray | None = None,
    supervised_distance: np.ndarray | None = None,
    batch_size_cases: int = 0,
    shuffle_cases: bool = True,
    rng: np.random.Generator | None = None,
    grad_scale_cfg: dict[str, Any] | None = None,
    layer_lr_multiplier: dict[str, float] | None = None,
    grad_clip_cfg: dict[str, Any] | None = None,
    epoch_idx: int | None = None,
    supervision_spatial_features: Any | None = None,
) -> dict[str, float]:
    n_cases = int(cond_matrix.shape[0])
    if n_cases == 0:
        raise ValueError("global training batch is empty")
    bsz = n_cases if int(batch_size_cases) <= 0 else min(int(batch_size_cases), n_cases)
    order = np.arange(n_cases, dtype=np.int64)
    if shuffle_cases and n_cases > 1:
        (rng or np.random.default_rng(0)).shuffle(order)

    h, w = model.grid_shape
    y_vars = _model_output_keys(model)
    weights = active_physics_weights(physics_cfg, resolved_terms)
    if "rho" in weights:
        raise ValueError("train.physics.terms.rho requires a spatial model with an auxiliary rho_eff head")
    accum = {
        "total": 0.0,
        "data": 0.0,
        "aux": 0.0,
        "physics": 0.0,
        "poisson": 0.0,
        "boundary": 0.0,
        "boundary_operator": 0.0,
        "rho": 0.0,
        "grad_l2_total": 0.0,
        "active_weight_ratio": 0.0,
        "step_rel_hidden_mean": 0.0,
        "step_rel_output": 0.0,
        "step_rel_output_to_hidden": 0.0,
        "grad_scale_applied": 0.0,
        "grad_norm_pre_scale": 0.0,
        "grad_norm_post_scale": 0.0,
        "grad_norm_post_clip": 0.0,
        "clip_ratio": 0.0,
    }
    total_seen = 0
    grad_scale = _resolve_global_grad_scale(
        grad_scale_cfg,
        mask=supervised_mask,
        grid_shape=(h, w),
    )
    clip_mode, clip_norm = _resolve_global_clip(
        grad_clip_cfg=grad_clip_cfg,
        mask=supervised_mask,
        grid_shape=(h, w),
        out_channels=int(model.out_channels),
    )

    for start in range(0, n_cases, bsz):
        sl = order[start : start + bsz]
        x_batch = cond_matrix[sl]
        y_batch = y_field[sl]
        supervision = materialize_supervised_geometry(
            supervision_spatial_features,
            sl,
            mask=supervised_mask,
            distance_any=supervised_distance,
            boundary_distance_channels=objective_boundary_distance_channels(loss_cfg=loss_cfg),
        )
        pred = _forward_model(model, x_batch, training=True)
        pred_fields = pred.reshape(pred.shape[0], model.out_channels, h, w)
        pred_dict = {name: pred_fields[:, i] for i, name in enumerate(y_vars)}
        tgt_dict = {name: np.asarray(y_batch[:, i], dtype=np.float32) for i, name in enumerate(y_vars)}
        data_loss, grad_by_var, loss_parts = compose_supervised_numpy(
            pred_dict,
            tgt_dict,
            y_order=y_vars,
            loss_cfg=loss_cfg,
            mask=supervision["mask"],
            distance_any=supervision["distance_any"],
            epoch_idx=epoch_idx,
        )
        grad_fields = np.stack([grad_by_var[name] for name in y_vars], axis=1).astype(np.float32)
        grad_y = grad_fields.reshape(pred.shape)
        total_loss = float(data_loss)
        phys_loss = 0.0
        terms = {"poisson": 0.0, "boundary": 0.0, "boundary_operator": 0.0, "rho": 0.0}

        if weights:
            physics_pred_fields, phi_idx = _resolve_numpy_trainer_physics_fields(pred_fields, y_vars, physics_cfg)
            phys_loss, grad_phi, terms = compose_numpy(
                physics_pred_fields,
                physics_cfg=physics_cfg,
                resolved_terms=resolved_terms,
            )
            if phys_loss > 0.0:
                grad_phys_fields = np.zeros_like(pred_fields, dtype=np.float32)
                grad_phys_fields[:, phi_idx] = grad_phi
                grad_y = grad_y + grad_phys_fields.reshape(pred.shape)
            total_loss = float(data_loss + phys_loss)

        grad_norm_pre = float(np.mean(np.linalg.norm(grad_y.reshape(grad_y.shape[0], -1), axis=1)))
        grad_y = grad_y * float(grad_scale)
        grad_norm_post_scale = float(np.mean(np.linalg.norm(grad_y.reshape(grad_y.shape[0], -1), axis=1)))
        if clip_mode == "global":
            grad_y = _clip_grad_global_norm(grad_y, float(clip_norm))
        elif clip_mode == "per_sample":
            grad_y = _clip_grad_per_sample_norm(grad_y, float(clip_norm))
        grad_norm_post_clip = float(np.mean(np.linalg.norm(grad_y.reshape(grad_y.shape[0], -1), axis=1)))
        clip_ratio = grad_norm_post_clip / max(grad_norm_post_scale, 1e-12)

        back_diag = {"step_rel_hidden_mean": 0.0, "step_rel_output": 0.0}
        if hasattr(model, "backward"):
            ret = model.backward(
                grad_y.astype(np.float32),
                lr=lr,
                layer_lr_multipliers=layer_lr_multiplier,
            )
            if isinstance(ret, dict):
                back_diag["step_rel_hidden_mean"] = float(ret.get("step_rel_hidden_mean", 0.0))
                back_diag["step_rel_output"] = float(ret.get("step_rel_output", 0.0))
        else:
            grad_w = x_batch.T @ grad_y
            grad_b = np.sum(grad_y, axis=0)
            model.W -= lr * grad_w
            model.b -= lr * grad_b

        seen = int(sl.size)
        total_seen += seen
        accum["total"] += float(total_loss) * seen
        accum["data"] += float(data_loss) * seen
        for key, value in loss_parts.items():
            if str(key).startswith("loss_supervised_"):
                accum.setdefault(str(key), 0.0)
                accum[str(key)] += float(value) * seen
        accum["physics"] += float(phys_loss) * seen
        accum["poisson"] += float(terms.get("poisson", 0.0)) * seen
        accum["boundary"] += float(terms.get("boundary", 0.0)) * seen
        accum["boundary_operator"] += float(terms.get("boundary_operator", 0.0)) * seen
        accum["rho"] += float(terms.get("rho", 0.0)) * seen
        accum["step_rel_hidden_mean"] += float(back_diag.get("step_rel_hidden_mean", 0.0)) * seen
        accum["step_rel_output"] += float(back_diag.get("step_rel_output", 0.0)) * seen
        accum["step_rel_output_to_hidden"] += (
            float(back_diag.get("step_rel_output", 0.0))
            / max(float(back_diag.get("step_rel_hidden_mean", 0.0)), 1e-12)
        ) * seen
        accum["grad_scale_applied"] += float(grad_scale) * seen
        accum["grad_norm_pre_scale"] += float(grad_norm_pre) * seen
        accum["grad_norm_post_scale"] += float(grad_norm_post_scale) * seen
        accum["grad_norm_post_clip"] += float(grad_norm_post_clip) * seen
        accum["clip_ratio"] += float(clip_ratio) * seen

        grad_flat = grad_y.reshape(seen, -1)
        accum["grad_l2_total"] += float(np.mean(np.linalg.norm(grad_flat, axis=1))) * seen
        accum["active_weight_ratio"] += float(np.mean(np.abs(grad_y) > 0.0)) * seen

    denom = float(max(total_seen, 1))
    return {k: float(v / denom) for k, v in accum.items()}


def train_one_epoch_unet(
    model: UNetBaseline,
    cond_matrix: np.ndarray,
    y_field: np.ndarray,
    lr: float = 1e-3,
    physics_cfg: dict[str, Any] | None = None,
    resolved_terms: list[dict[str, Any]] | None = None,
    loss_cfg: dict[str, Any] | None = None,
    supervised_mask: np.ndarray | None = None,
    supervised_distance: np.ndarray | None = None,
    supervised_distance_signed: np.ndarray | None = None,
    supervised_bc_dir_mask: np.ndarray | None = None,
    supervised_wafer_mask: np.ndarray | None = None,
    spatial_features: Any | None = None,
    optimizer_contract: dict[str, Any] | None = None,
    torch_optimizer: Any | None = None,
    batch_size_cases: int = 0,
    shuffle_cases: bool = True,
    rng: np.random.Generator | None = None,
    epoch_idx: int | None = None,
    supervision_spatial_features: Any | None = None,
    supervised_point_weight: np.ndarray | None = None,
    target_affine: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    n_cases = int(cond_matrix.shape[0])
    if n_cases == 0:
        raise ValueError("unet-like training batch is empty")
    bsz = n_cases if int(batch_size_cases) <= 0 else min(int(batch_size_cases), n_cases)
    order = np.arange(n_cases, dtype=np.int64)
    if shuffle_cases and n_cases > 1:
        (rng or np.random.default_rng(0)).shuffle(order)

    y_vars = _model_output_keys(model)
    weights = active_physics_weights(physics_cfg, resolved_terms)
    rho_weight = weights.pop("rho", 0.0)
    if rho_weight > 0.0 and not getattr(model, "with_rho_eff_head", False):
        raise ValueError("train.physics.terms.rho requires a spatial model with an auxiliary rho_eff head")
    accum = {
        "total": 0.0,
        "data": 0.0,
        "aux": 0.0,
        "physics": 0.0,
        "rho": 0.0,
        "poisson": 0.0,
        "boundary": 0.0,
        "boundary_operator": 0.0,
        "grad_l2_total": 0.0,
        "active_weight_ratio": 0.0,
        "step_rel_hidden_mean": 0.0,
        "step_rel_output": 0.0,
        "step_rel_output_to_hidden": 0.0,
        "grad_norm_post_clip": 0.0,
        "clip_ratio": 0.0,
    }
    total_seen = 0
    torch = model.torch
    model.net.train()
    if torch_optimizer is None:
        torch_optimizer = torch.optim.SGD(model.net.parameters(), lr=lr)
    tensor_supervision = _tensor_supervision_available(model, loss_cfg) and not weights and rho_weight == 0.0

    for start in range(0, n_cases, bsz):
        sl = order[start : start + bsz]
        cond_batch = cond_matrix[sl]
        y_batch = y_field[sl]
        spatial_batch = materialize_case_spatial_batch(spatial_features, sl)
        supervision = materialize_supervised_geometry(
            spatial_features if supervision_spatial_features is None else supervision_spatial_features,
            sl,
            mask=supervised_mask,
            distance_any=supervised_distance,
            distance_signed=supervised_distance_signed,
            boundary_distance_channels=objective_boundary_distance_channels(loss_cfg=loss_cfg),
        )
        batch_bc_dir_mask = slice_case_map(supervised_bc_dir_mask, sl, key="supervised_bc_dir_mask")
        batch_wafer_mask = slice_case_map(supervised_wafer_mask, sl, key="supervised_wafer_mask")
        torch_optimizer.zero_grad(set_to_none=True)
        fields, coefficients = model.field_tensors(cond_batch, spatial_batch)
        if tensor_supervision:
            raw_pred = fields
            pred = raw_pred[:, : model.out_channels]
            data_tensor, loss_parts = compose_supervised_torch(
                {name: pred[:, i : i + 1] for i, name in enumerate(y_vars)},
                y_batch, y_order=y_vars, loss_cfg=loss_cfg,
                mask=supervision["mask"], distance_any=supervision["distance_any"],
                point_weight=supervised_point_weight, target_affine=target_affine,
            )
            data_loss = float(data_tensor.detach())
            # Retain only the model graph for the existing raw-gradient/auxiliary
            # backward.  The loss gradient itself is not a second-order graph.
            raw_grad = model.torch.autograd.grad(data_tensor, raw_pred, retain_graph=True)[0].detach()
            del data_tensor
        else:
            raw_pred = fields.detach().cpu().numpy()
            pred = raw_pred[:, : model.out_channels]
            pred_dict = {name: pred[:, i] for i, name in enumerate(y_vars)}
            tgt_dict = {name: np.asarray(y_batch[:, i], dtype=np.float32) for i, name in enumerate(y_vars)}
            data_loss, grad_by_var, loss_parts = compose_supervised_numpy(
                pred_dict, tgt_dict, y_order=y_vars, loss_cfg=loss_cfg,
                mask=supervision["mask"], distance_any=supervision["distance_any"],
                distance_signed=supervision["distance_signed"], bc_dir_mask=batch_bc_dir_mask,
                wafer_mask=batch_wafer_mask, epoch_idx=epoch_idx,
                point_weight=supervised_point_weight, target_affine=target_affine,
            )
            grad_y = np.stack([grad_by_var[name] for name in y_vars], axis=1).astype(np.float32)
            raw_grad = np.zeros_like(raw_pred, dtype=np.float32)
            raw_grad[:, : model.out_channels] = grad_y
        total_loss = float(data_loss)
        phys_loss = 0.0
        terms = {"poisson": 0.0, "boundary": 0.0, "boundary_operator": 0.0, "rho": 0.0}
        rho_loss = 0.0

        if weights:
            physics_pred_fields, phi_idx = _resolve_numpy_trainer_physics_fields(pred, y_vars, physics_cfg)
            phys_loss, grad_phi, terms = compose_numpy(
                physics_pred_fields,
                physics_cfg=physics_cfg,
                resolved_terms=resolved_terms,
            )
            raw_grad[:, phi_idx] += grad_phi
            total_loss = float(data_loss + phys_loss)

        if rho_weight > 0.0:
            phi_idx = _resolve_numpy_trainer_potential_index(y_vars, physics_cfg=physics_cfg, loss_cfg=loss_cfg)
            rho_err = _rho_auxiliary_error(raw_pred, y_batch, phi_idx)
            rho_loss = float(np.mean(rho_err**2))
            phys_loss += rho_weight * rho_loss
            total_loss = float(data_loss + phys_loss)
            raw_grad[:, model.out_channels : model.out_channels + 1] += (
                rho_weight * (2.0 / float(rho_err.size)) * rho_err
            )

        if supervision["mask"] is not None:
            m = np.asarray(supervision["mask"], dtype=np.float32)
            active_pixels = float(np.mean(np.sum(m > 0.5, axis=(-2, -1)))) if m.ndim == 3 else float(np.sum(m > 0.5))
        else:
            active_pixels = float(raw_pred.shape[-2] * raw_pred.shape[-1])
        clip_mode, clip_norm = _resolve_clip_contract(
            optimizer_contract,
            default_mode="off",
            default_norm=0.0,
            adaptive_ref_count=active_pixels,
            out_channels=int(raw_pred.shape[1]),
        )
        grad_norm_pre, _ = _raw_gradient_diagnostics(raw_grad)
        if clip_mode == "global":
            raw_grad = _clip_grad_global_norm(raw_grad, clip_norm)
        elif clip_mode == "per_sample":
            raw_grad = _clip_grad_per_sample_norm(raw_grad, clip_norm)
        grad_norm_post_clip, active_weight_ratio = _raw_gradient_diagnostics(raw_grad)
        clip_ratio = grad_norm_post_clip / max(grad_norm_pre, 1e-12)

        # Clip the field gradient before adding coefficient supervision. Both
        # terms use this batch's graph and a single optimizer step.
        auxiliary = None
        auxiliary_parts = {}
        if coefficients is not None:
            auxiliary, auxiliary_parts = model.coefficient_loss(
                coefficients, y_batch, supervised_mask=supervision["mask"], loss_cfg=loss_cfg,
            )
        aux_loss = float(auxiliary_parts.get("loss_aux_total", 0.0))
        if not np.isfinite(aux_loss) or aux_loss < 0.0:
            raise ValueError(f"model auxiliary loss must be finite and >= 0, got={aux_loss}")
        total_loss += aux_loss
        gradient = torch.as_tensor(raw_grad, dtype=fields.dtype, device=fields.device)
        fields.backward(gradient, retain_graph=auxiliary is not None)
        if auxiliary is not None:
            auxiliary.backward()

        refs = model._torch_step_reference()
        previous = [w.detach().clone() if w is not None else None for w in refs]
        torch_optimizer.step()
        back_diag = {}
        for key, w, before in zip(("step_rel_hidden_mean", "step_rel_output"), refs, previous):
            back_diag[key] = 0.0 if before is None else float(
                torch.linalg.norm(w.detach() - before) / max(float(torch.linalg.norm(before)), 1e-12)
            )

        seen = int(sl.size)
        total_seen += seen
        accum["total"] += float(total_loss) * seen
        accum["data"] += float(data_loss) * seen
        accum["aux"] += float(aux_loss) * seen
        for key, value in loss_parts.items():
            if str(key).startswith("loss_supervised_"):
                accum.setdefault(str(key), 0.0)
                accum[str(key)] += float(value) * seen
        for key, value in auxiliary_parts.items():
            if str(key).startswith("loss_aux_"):
                value_f = float(value)
                if not np.isfinite(value_f):
                    raise ValueError(f"model auxiliary diagnostic must be finite: {key}={value_f}")
                accum.setdefault(str(key), 0.0)
                accum[str(key)] += value_f * seen
        accum["physics"] += float(phys_loss) * seen
        accum["rho"] += float(rho_loss) * seen
        accum["poisson"] += float(terms.get("poisson", 0.0)) * seen
        accum["boundary"] += float(terms.get("boundary", 0.0)) * seen
        accum["boundary_operator"] += float(terms.get("boundary_operator", 0.0)) * seen
        accum["grad_l2_total"] += grad_norm_post_clip * seen
        accum["active_weight_ratio"] += active_weight_ratio * seen
        accum["step_rel_hidden_mean"] += float(back_diag.get("step_rel_hidden_mean", 0.0)) * seen
        accum["step_rel_output"] += float(back_diag.get("step_rel_output", 0.0)) * seen
        accum["step_rel_output_to_hidden"] += (
            float(back_diag.get("step_rel_output", 0.0))
            / max(float(back_diag.get("step_rel_hidden_mean", 0.0)), 1e-12)
        ) * seen
        accum["grad_norm_post_clip"] += float(grad_norm_post_clip) * seen
        accum["clip_ratio"] += float(clip_ratio) * seen

    denom = float(max(total_seen, 1))
    return {k: float(v / denom) for k, v in accum.items()}


class Trainer:
    """Mainline trainer for NumPy surrogate training and benchmark workflows."""

    def __init__(self, output_dir: str | Path):
        self.store = ArtifactStore(output_dir)

    def run_global(
        self,
        model: Any,
        cond_train: np.ndarray,
        y_train: np.ndarray,
        cond_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 20,
        lr: float = 1e-3,
        physics_cfg: dict[str, Any] | None = None,
        loss_cfg: dict[str, Any] | None = None,
        curriculum_cfg: dict[str, Any] | None = None,
        supervised_mask: np.ndarray | None = None,
        supervised_distance: np.ndarray | None = None,
        batch_size_cases: int = 0,
        shuffle_cases: bool = True,
        seed: int = 0,
        grad_scale_cfg: dict[str, Any] | None = None,
        layer_lr_multiplier: dict[str, float] | None = None,
        grad_clip_cfg: dict[str, Any] | None = None,
        output_head_refresh_cfg: dict[str, Any] | None = None,
        selection_cfg: dict[str, Any] | None = None,
        supervision_train: Any | None = None,
        supervision_val: Any | None = None,
        cfg_prefix: str = "models.global_mlp",
    ) -> TrainOutput:
        if epochs < 1:
            raise ValueError(f"{cfg_prefix}.epochs (or train.epochs) must resolve to at least one epoch")
        save_resolved_physics(
            store=self.store,
            physics_cfg=physics_cfg,
            boundary_operator_default_mode="proxy",
        )
        y_train_field = y_train.reshape(y_train.shape[0], model.out_channels, *model.grid_shape).astype(np.float32)
        y_val_field = y_val.reshape(y_val.shape[0], model.out_channels, *model.grid_shape).astype(np.float32)
        history: list[dict[str, float]] = []
        diagnostics_rows: list[dict[str, float]] = []
        rng = np.random.default_rng(int(seed))
        refresh_cfg = checked_config(output_head_refresh_cfg, path=f"{cfg_prefix}.output_head_refresh",
            allowed={"enabled", "every_n_epochs", "ridge"})
        refresh_enabled = bool(refresh_cfg.get("enabled", False))
        refresh_every = int(max(int(refresh_cfg.get("every_n_epochs", 5)), 1))
        refresh_ridge = float(max(float(refresh_cfg.get("ridge", 1e-4)), 0.0))
        y_vars = _model_output_keys(model)
        selection = ValidationSelection(
            model, y_vars, selection_cfg, cfg_prefix=cfg_prefix, loss_cfg=loss_cfg, physics_cfg=physics_cfg,
        )
        for epoch in range(epochs):
            epoch_physics_cfg = resolve_epoch_scaled_physics(
                physics_cfg,
                epoch=epoch,
                curriculum_cfg=curriculum_cfg,
            )
            resolved_terms = list(epoch_physics_cfg.get("resolved_terms", []))
            stats = train_one_epoch_global_physics(
                model,
                cond_train,
                y_train_field,
                lr=lr,
                physics_cfg=epoch_physics_cfg,
                resolved_terms=resolved_terms,
                loss_cfg=loss_cfg,
                supervised_mask=supervised_mask,
                supervised_distance=supervised_distance,
                batch_size_cases=batch_size_cases,
                shuffle_cases=shuffle_cases,
                rng=rng,
                grad_scale_cfg=grad_scale_cfg,
                layer_lr_multiplier=layer_lr_multiplier,
                grad_clip_cfg=grad_clip_cfg,
                epoch_idx=epoch,
                supervision_spatial_features=supervision_train,
            )
            head_refresh_applied = 0.0
            head_design_cond = 0.0
            if refresh_enabled and ((int(epoch) + 1) % refresh_every == 0):
                hidden = model.extract_hidden(cond_train)
                head_design_cond = float(model.fit_output_layer_ridge(hidden, y_train, ridge=refresh_ridge))
                head_refresh_applied = 1.0
            val_pred = _forward_model(model, cond_val, training=False)
            val_fields = val_pred.reshape(val_pred.shape[0], model.out_channels, *model.grid_shape)
            val_indices = np.arange(int(cond_val.shape[0]), dtype=np.int64)
            val_supervision = materialize_supervised_geometry(
                supervision_val,
                val_indices,
                mask=supervised_mask,
                distance_any=supervised_distance,
                boundary_distance_channels=objective_boundary_distance_channels(
                    loss_cfg=loss_cfg,
                    selection_cfg=selection_cfg,
                ),
            )
            val_data_loss, _, val_data_parts = compose_supervised_numpy(
                {name: val_fields[:, i] for i, name in enumerate(y_vars)},
                {name: y_val_field[:, i] for i, name in enumerate(y_vars)},
                y_order=y_vars,
                loss_cfg=loss_cfg,
                mask=val_supervision["mask"],
                distance_any=val_supervision["distance_any"],
                epoch_idx=epoch,
            )
            val_phys_loss = 0.0
            if active_physics_weights(epoch_physics_cfg):
                physics_val_fields, _ = _resolve_numpy_trainer_physics_fields(val_fields, y_vars, epoch_physics_cfg)
                val_phys_loss = float(
                    compose_numpy(
                        physics_val_fields,
                        physics_cfg=epoch_physics_cfg,
                        resolved_terms=resolved_terms,
                    )[0]
                )
            val_loss = val_data_loss + val_phys_loss
            scores = selection.record(
                model, epoch, val_loss, pred=val_fields, target=y_val_field, supervision=val_supervision,
            )
            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": stats["total"],
                    "train_data_loss": stats["data"],
                    "train_aux_loss": stats.get("aux", 0.0),
                    "train_phys_loss": stats["physics"],
                    "train_poisson_loss": stats["poisson"],
                    "train_boundary_loss": stats["boundary"],
                    "train_boundary_operator_loss": stats["boundary_operator"],
                    "train_physics_scale": float(epoch_physics_cfg.get("physics_ramp_scale", 1.0)),
                    "val_loss": float(val_loss),
                    "val_data_loss": float(val_data_loss),
                    "val_phys_loss": float(val_phys_loss),
                    **scores,
                    **{
                        str(key): float(value)
                        for key, value in stats.items()
                        if str(key).startswith("loss_supervised_")
                        or str(key).startswith("loss_aux_")

                    },
                }
            )
            diagnostics_rows.append(
                {
                    "epoch": float(epoch),
                    "grad_l2_total": float(stats.get("grad_l2_total", 0.0)),
                    "active_weight_ratio": float(stats.get("active_weight_ratio", 0.0)),
                    "step_rel_hidden_mean": float(stats.get("step_rel_hidden_mean", 0.0)),
                    "step_rel_output": float(stats.get("step_rel_output", 0.0)),
                    "step_rel_output_to_hidden": float(stats.get("step_rel_output_to_hidden", 0.0)),
                    "grad_scale_applied": float(stats.get("grad_scale_applied", 1.0)),
                    "grad_norm_pre_scale": float(stats.get("grad_norm_pre_scale", 0.0)),
                    "grad_norm_post_scale": float(stats.get("grad_norm_post_scale", 0.0)),
                    "grad_norm_post_clip": float(stats.get("grad_norm_post_clip", 0.0)),
                    "clip_ratio": float(stats.get("clip_ratio", 1.0)),
                    "effective_clip_flag": 0.0,
                    "stagnation_flag": 0.0,
                    "head_refresh_applied": float(head_refresh_applied),
                    "head_design_cond": float(head_design_cond),
                    "selection_evaluated": scores["selection_evaluated"],
                }
            )

        selection.finish(model, history, diagnostics_rows)
        header = list(history[0].keys()) if history else ["epoch", "train_loss", "val_loss"]
        rows = [[h[k] for k in header] for h in history]
        self.store.save_csv("scalars/metrics.csv", header, rows)
        save_physics_terms(store=self.store, history=history)
        save_numpy_optimization_diagnostics(store=self.store, rows=diagnostics_rows)
        return TrainOutput(history=history, model=model)

    def run_unet(
        self,
        model: UNetBaseline,
        cond_train: np.ndarray,
        y_train: np.ndarray,
        cond_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 20,
        lr: float = 1e-3,
        physics_cfg: dict[str, Any] | None = None,
        loss_cfg: dict[str, Any] | None = None,
        curriculum_cfg: dict[str, Any] | None = None,
        supervised_mask: np.ndarray | None = None,
        supervised_distance: np.ndarray | None = None,
        supervised_distance_signed: np.ndarray | None = None,
        supervised_bc_dir_mask: np.ndarray | None = None,
        supervised_wafer_mask: np.ndarray | None = None,
        spatial_train: Any | None = None,
        spatial_val: Any | None = None,
        optimizer_contract: dict[str, Any] | None = None,
        unet_optimizer_cfg: dict[str, Any] | None = None,
        batch_size_cases: int = 0,
        shuffle_cases: bool = True,
        seed: int = 0,
        selection_cfg: dict[str, Any] | None = None,
        supervision_train: Any | None = None,
        supervision_val: Any | None = None,
        supervised_point_weight: np.ndarray | None = None,
        target_affine: dict[str, dict[str, float]] | None = None,
    ) -> TrainOutput:
        if epochs < 1:
            raise ValueError("train.epochs and the model-specific epochs override must resolve to at least one epoch")
        save_resolved_physics(
            store=self.store,
            physics_cfg=physics_cfg,
            boundary_operator_default_mode="proxy",
        )
        history: list[dict[str, float]] = []
        diagnostics_rows: list[dict[str, float]] = []
        contract = dict(optimizer_contract or {})
        diag_cfg = dict(contract.get("diagnostics", {}))
        diagnostics_enabled = bool(diag_cfg.get("enabled", True))
        alert_cfg = dict(diag_cfg.get("alert", {}))
        alert_enabled = bool(alert_cfg.get("enabled", False))
        min_effective_clip_ratio = float(alert_cfg.get("min_effective_clip_ratio", 0.99))
        clip_effective_direction = str(alert_cfg.get("clip_effective_direction", "lt")).strip().lower()
        min_grad_l2_total = float(alert_cfg.get("min_grad_l2_total", 1.0e-5))
        fail_fast_cfg = dict(diag_cfg.get("fail_fast", {}))
        fail_fast_enabled = bool(fail_fast_cfg.get("enabled", False))
        min_step_ratio = float(fail_fast_cfg.get("min_step_ratio", 1.0e-4))
        patience_epochs = int(max(int(fail_fast_cfg.get("patience_epochs", 10)), 1))
        y_vars = _model_output_keys(model)
        cfg_prefix = f"models.{getattr(model, 'model_type', 'unet')}"
        selection = ValidationSelection(
            model, y_vars, selection_cfg, cfg_prefix=cfg_prefix, loss_cfg=loss_cfg,
            physics_cfg=physics_cfg, early_stopping=True,
        )
        early_cfg = selection.cfg.get("early_stopping") or {}
        early_stopping_enabled = bool(early_cfg.get("enabled", False))
        early_patience_epochs = max(int(early_cfg.get("patience_epochs", 20)), 1)
        unet_opt_effective = resolve_adamw_config(unet_optimizer_cfg, default_lr=float(lr), path=f"{cfg_prefix}.optimizer")
        torch_optimizer = model.torch.optim.AdamW(
            model.net.parameters(),
            lr=unet_opt_effective["lr"],
            betas=tuple(unet_opt_effective["betas"]),
            eps=unet_opt_effective["eps"],
            weight_decay=unet_opt_effective["weight_decay"],
        )
        stale = 0
        rng = np.random.default_rng(int(seed))
        train_start = time.perf_counter()
        for epoch in range(epochs):
            lr = set_optimizer_epoch_lr(
                torch_optimizer,
                base_lr=float(unet_opt_effective["lr"]),
                epoch=int(epoch),
                epochs=int(epochs),
                schedule=str(unet_opt_effective.get("schedule", "none")),
                warmup_epochs=int(unet_opt_effective.get("warmup_epochs", 0)),
            )
            epoch_physics_cfg = resolve_epoch_scaled_physics(
                physics_cfg,
                epoch=epoch,
                curriculum_cfg=curriculum_cfg,
            )
            resolved_terms = list(epoch_physics_cfg.get("resolved_terms", []))
            stats = train_one_epoch_unet(
                model,
                cond_train,
                y_train,
                lr=lr,
                physics_cfg=epoch_physics_cfg,
                resolved_terms=resolved_terms,
                loss_cfg=loss_cfg,
                supervised_mask=supervised_mask,
                supervised_distance=supervised_distance,
                supervised_distance_signed=supervised_distance_signed,
                supervised_bc_dir_mask=supervised_bc_dir_mask,
                supervised_wafer_mask=supervised_wafer_mask,
                spatial_features=spatial_train,
                optimizer_contract=contract,
                torch_optimizer=torch_optimizer,
                batch_size_cases=batch_size_cases,
                shuffle_cases=shuffle_cases,
                rng=rng,
                epoch_idx=epoch,
                supervision_spatial_features=supervision_train,
                supervised_point_weight=supervised_point_weight,
                target_affine=target_affine,
            )
            val_bsz = int(cond_val.shape[0]) if int(batch_size_cases) <= 0 else min(int(batch_size_cases), int(cond_val.shape[0]))
            val_all_indices = np.arange(int(cond_val.shape[0]), dtype=np.int64)
            val_supervision = materialize_supervised_geometry(
                spatial_val if supervision_val is None else supervision_val,
                val_all_indices,
                mask=supervised_mask,
                distance_any=supervised_distance,
                distance_signed=supervised_distance_signed,
                boundary_distance_channels=objective_boundary_distance_channels(
                    loss_cfg=loss_cfg,
                    selection_cfg=selection_cfg,
                ),
            )
            val_bc_dir_mask = slice_case_map(
                supervised_bc_dir_mask,
                val_all_indices,
                key="supervised_bc_dir_mask",
            )
            val_wafer_mask = slice_case_map(
                supervised_wafer_mask,
                val_all_indices,
                key="supervised_wafer_mask",
            )
            val_chunks: list[np.ndarray] = []
            val_aux_num = 0.0
            val_rho_num = 0.0
            physics_weights = active_physics_weights(epoch_physics_cfg)
            rho_weight = physics_weights.pop("rho", 0.0)
            rho_potential_index = (
                _resolve_numpy_trainer_potential_index(y_vars, physics_cfg=epoch_physics_cfg, loss_cfg=loss_cfg)
                if rho_weight > 0.0 else None
            )
            validation_supervised_cfg = dict(dict(loss_cfg or {}).get("supervised", {}) or {})
            validation_multitask_cfg = dict(dict(loss_cfg or {}).get("multitask", {}) or {})
            # Fixed, per-case means are additive over the existing case batches.
            # Other aggregation/uncertainty contracts keep the full-array path.
            tensor_validation = (
                _tensor_supervision_available(model, loss_cfg) and not physics_weights and rho_weight == 0.0
                and str(validation_supervised_cfg.get("normalization", "pixel_mean")).strip().lower() == "sample_mean"
                and str(validation_multitask_cfg.get("weighting", "fixed")).strip().lower() == "fixed"
            )
            val_data_num = 0.0
            val_data_part_num: dict[str, float] = {}
            val_aux_diagnostic_num: dict[str, float] = {}
            model.net.eval()
            for val_start in range(0, int(cond_val.shape[0]), max(1, val_bsz)):
                val_stop = min(val_start + max(1, val_bsz), int(cond_val.shape[0]))
                val_idx = np.arange(val_start, val_stop, dtype=np.int64)
                val_spatial = materialize_case_spatial_batch(spatial_val, val_idx)
                with model.torch.no_grad():
                    raw_val_tensor, coefficients = model.field_tensors(cond_val[val_idx], val_spatial)
                    val_pred_tensor = raw_val_tensor[:, : model.out_channels]
                    if tensor_validation:
                        chunk_loss, chunk_parts = compose_supervised_torch(
                            {name: val_pred_tensor[:, i : i + 1] for i, name in enumerate(y_vars)},
                            y_val[val_idx], y_order=y_vars, loss_cfg=loss_cfg,
                            mask=slice_case_map(val_supervision["mask"], val_idx, key="validation_mask"),
                            distance_any=slice_case_map(val_supervision["distance_any"], val_idx, key="validation_distance"),
                            point_weight=supervised_point_weight, target_affine=target_affine,
                        )
                if tensor_validation:
                    val_data_num += float(chunk_loss) * int(val_idx.size)
                    for key, value in chunk_parts.items():
                        val_data_part_num[key] = val_data_part_num.get(key, 0.0) + float(value) * int(val_idx.size)
                val_chunks.append(val_pred_tensor.cpu().numpy())
                if rho_potential_index is not None:
                    rho_err = _rho_auxiliary_error(raw_val_tensor.cpu().numpy(), y_val[val_idx], rho_potential_index)
                    val_rho_num += float(np.mean(rho_err**2)) * int(val_idx.size)
                if coefficients is not None:
                    _, aux_diag = model.coefficient_loss(
                        coefficients, y_val[val_idx], loss_cfg=loss_cfg,
                        supervised_mask=slice_case_map(val_supervision["mask"], val_idx, key="validation_supervised_mask"),
                    )
                    aux_total_b = float(aux_diag.get("loss_aux_total", 0.0))
                    if not np.isfinite(aux_total_b) or aux_total_b < 0.0:
                        raise ValueError(
                            "validation model auxiliary loss must be finite and >= 0, "
                            f"got={aux_total_b}"
                        )
                    chunk_cases = int(val_idx.size)
                    val_aux_num += aux_total_b * chunk_cases
                    for key, value in aux_diag.items():
                        if str(key).startswith("loss_aux_"):
                            value_f = float(value)
                            if not np.isfinite(value_f):
                                raise ValueError(
                                    f"validation model auxiliary diagnostic must be finite: {key}={value_f}"
                                )
                            val_aux_diagnostic_num[str(key)] = (
                                val_aux_diagnostic_num.get(str(key), 0.0) + value_f * chunk_cases
                            )
            val_pred = np.concatenate(val_chunks, axis=0).astype(np.float32, copy=False)
            # The concatenated result owns the validation predictions. Do not
            # keep their per-batch copies alive for the remainder of the epoch.
            val_chunks.clear()
            val_aux_loss = float(val_aux_num / float(max(int(cond_val.shape[0]), 1)))
            val_aux_diagnostics = {
                key: float(value / float(max(int(cond_val.shape[0]), 1)))
                for key, value in val_aux_diagnostic_num.items()
            }
            if tensor_validation:
                val_data_loss = val_data_num / float(cond_val.shape[0])
                val_data_parts = {key: value / float(cond_val.shape[0]) for key, value in val_data_part_num.items()}
            else:
                val_data_loss, val_data_grad, val_data_parts = compose_supervised_numpy(
                    {name: val_pred[:, i] for i, name in enumerate(y_vars)},
                    {name: y_val[:, i] for i, name in enumerate(y_vars)},
                    y_order=y_vars, loss_cfg=loss_cfg,
                    mask=val_supervision["mask"], distance_any=val_supervision["distance_any"],
                    distance_signed=val_supervision["distance_signed"], bc_dir_mask=val_bc_dir_mask,
                    wafer_mask=val_wafer_mask, epoch_idx=epoch,
                    point_weight=supervised_point_weight, target_affine=target_affine,
                )
                del val_data_grad
            val_phys_loss = 0.0
            if physics_weights:
                physics_val_fields, _ = _resolve_numpy_trainer_physics_fields(val_pred, y_vars, epoch_physics_cfg)
                val_phys_loss = float(
                    compose_numpy(
                        physics_val_fields,
                        physics_cfg=epoch_physics_cfg,
                        resolved_terms=resolved_terms,
                    )[0]
                )
                del physics_val_fields
            val_phys_loss += rho_weight * val_rho_num / float(max(int(cond_val.shape[0]), 1))
            val_total = float(val_data_loss + val_phys_loss + val_aux_loss)
            scores = selection.record(
                model, epoch, val_total, pred=val_pred, target=y_val, supervision=val_supervision,
            )
            stale_epochs = epoch - selection.best_epoch if selection.best_epoch >= 0 else 0

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": stats["total"],
                    "train_data_loss": stats["data"],
                    "train_aux_loss": stats.get("aux", 0.0),
                    "train_phys_loss": stats["physics"],
                    "train_rho_loss": stats["rho"],
                    "train_poisson_loss": stats["poisson"],
                    "train_boundary_loss": stats["boundary"],
                    "train_boundary_operator_loss": stats["boundary_operator"],
                    "train_physics_scale": float(epoch_physics_cfg.get("physics_ramp_scale", 1.0)),
                    "val_loss": val_total,
                    "val_data_loss": float(val_data_loss),
                    "val_aux_loss": float(val_aux_loss),
                    "val_phys_loss": float(val_phys_loss),
                    **scores,
                    "selection_stale_epochs": float(stale_epochs),
                    "early_stop_flag": 0.0,
                    "train_lr": float(lr),
                    **{
                        str(key): float(value)
                        for key, value in stats.items()
                        if str(key).startswith("loss_supervised_")
                        or str(key).startswith("loss_aux_")

                    },
                    **{
                        f"val_{key}": float(value)
                        for key, value in val_aux_diagnostics.items()
                    },
                    **{
                        f"val_{key}": float(value)
                        for key, value in val_data_parts.items()
                        if str(key).startswith("loss_supervised_")
                    },
                }
            )
            if diagnostics_enabled:
                diagnostics_rows.append(
                    {
                        "epoch": float(epoch),
                        "grad_l2_total": float(stats.get("grad_l2_total", 0.0)),
                        "active_weight_ratio": float(stats.get("active_weight_ratio", 0.0)),
                        "step_rel_hidden_mean": float(stats.get("step_rel_hidden_mean", 0.0)),
                        "step_rel_output": float(stats.get("step_rel_output", 0.0)),
                        "step_rel_output_to_hidden": float(stats.get("step_rel_output_to_hidden", 0.0)),
                        "grad_scale_applied": 1.0,
                        "grad_norm_pre_scale": 0.0,
                        "grad_norm_post_scale": 0.0,
                        "grad_norm_post_clip": float(stats.get("grad_norm_post_clip", 0.0)),
                        "clip_ratio": float(stats.get("clip_ratio", 1.0)),
                        "effective_clip_flag": float(
                            1.0
                            if (
                                alert_enabled
                                and str(contract.get("grad_clip", {}).get("mode", "off")).strip().lower() != "off"
                                and _is_effective_clip(
                                    clip_ratio=float(stats.get("clip_ratio", 1.0)),
                                    threshold=min_effective_clip_ratio,
                                    direction=clip_effective_direction,
                                )
                            )
                            else 0.0
                        ),
                        "stagnation_flag": float(
                            1.0
                            if (alert_enabled and float(stats.get("grad_l2_total", 0.0)) <= min_grad_l2_total)
                            else 0.0
                        ),
                        "head_refresh_applied": 0.0,
                        "head_design_cond": 0.0,
                        "selection_valid_flag": scores["selection_valid_flag"],
                        "selected_epoch_score": float("nan"),
                        "selection_evaluated": scores["selection_evaluated"],
                        "selected_epoch_flag": 0.0,
                        "selection_stale_epochs": float(stale_epochs),
                        "early_stop_flag": 0.0,
                        **{key: value for key, value in scores.items() if key.startswith("selection_score_")},
                    }
                )
            save_training_progress(
                store=self.store,
                history=history,
                diagnostics_rows=diagnostics_rows,
                total_epochs=int(epochs),
                elapsed_seconds=float(time.perf_counter() - train_start),
                best_epoch=selection.best_epoch if selection.best_epoch >= 0 else None,
                best_score=selection.best_score,
            )
            # These arrays are only needed for this epoch's validation. In
            # particular, static supervision can be expanded over every case;
            # release it before allocating the next training batch.
            del val_pred, val_supervision, val_bc_dir_mask, val_wafer_mask
            del val_spatial, raw_val_tensor, val_pred_tensor, coefficients
            if tensor_validation:
                del chunk_loss, chunk_parts
            if rho_potential_index is not None:
                del rho_err
            if fail_fast_enabled:
                if float(stats.get("grad_l2_total", 0.0)) <= min_step_ratio:
                    stale += 1
                else:
                    stale = 0
                if stale >= patience_epochs:
                    break
            if (
                early_stopping_enabled
                and epoch >= selection.warmup
                and stale_epochs >= early_patience_epochs
            ):
                history[-1]["early_stop_flag"] = 1.0
                if diagnostics_rows:
                    diagnostics_rows[-1]["early_stop_flag"] = 1.0
                break

        selection.finish(model, history, diagnostics_rows)
        for row in history:
            row["unet_optimizer_effective"] = unet_opt_effective["type"]

        header = list(history[0].keys()) if history else ["epoch", "train_loss", "val_loss"]
        rows = [[h[k] for k in header] for h in history]
        self.store.save_csv("scalars/metrics.csv", header, rows)
        save_physics_terms(store=self.store, history=history)
        if diagnostics_enabled:
            save_numpy_optimization_diagnostics(store=self.store, rows=diagnostics_rows)
        return TrainOutput(history=history, model=model)


__all__ = [
    "TrainOutput",
    "Trainer",
    "train_one_epoch_global",
    "train_one_epoch_unet",
]
