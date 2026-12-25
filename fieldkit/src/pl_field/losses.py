"""Pointwise penalties and field supervision on valid samples and spatial pairs."""

import torch
from torch.nn import functional as F

from .data import check_scales
from .grid import space_widths, widths


def validate_loss(loss, delta=1.0):
    if loss not in ("mse", "mae", "huber"):
        raise ValueError(f"unknown loss {loss}")
    if loss == "huber" and delta <= 0:
        raise ValueError("need positive delta")


def validate_teacher_loss(options, targets):
    validate_loss(options.get("loss", "mse"))
    if options.get("loss_measure", "physical") not in ("physical", "points"):
        raise ValueError("loss_measure must be physical or points")
    for key in ("loss_scales", "gradient_length"):
        check_scales(options.get(key, {}), targets, key)


def loss_scales(stats, spec, options):
    scales = stats.get("fit_scale", stats["scale"]).clone()
    for i, key in enumerate(spec["targets"]):
        if key in options.get("loss_scales", {}):
            scales[i] = options["loss_scales"][key]
    return scales[:, None]


def point_loss(residual, loss, *, delta=1.0):
    if loss == "mse":
        return residual.square()
    if loss == "mae":
        return residual.abs()
    if loss == "huber":
        return F.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=delta)
    raise ValueError(f"unknown loss {loss}")


def teacher_weights(spec, sample, options, device="cpu"):
    x, y = sample.x, sample.y
    dt = widths(sample.t)[:, None, None]
    wx, wy = space_widths(spec, x, y)
    points = options.get("loss_measure") == "points"
    area = x.new_ones(sample.shape[1:]) if points else wy[:, None] * wx
    slopes = []
    if lengths := options.get("gradient_length"):
        length = x.new_tensor([lengths.get(k, 0) for k in spec["targets"]])[:, None, None, None]
        # Integrate slopes between sample locations, not across the exterior
        # half cells. The transverse and temporal measures are unchanged.
        dx = torch.pi * x.square().diff() if spec.get("measure") == "axisymmetric" else x.diff()
        for dim, step, area_pair in (
            (-1, x.diff(), wy[:, None] * dx),
            (-2, y.diff()[:, None], y.diff()[:, None] * wx),
        ):
            weight = dt if points else dt * area_pair
            slopes.append((dim, (length / step).to(device), weight.to(device)))
    return (dt * area).to(device), slopes


def teacher_loss(pred, truth, quadrature, scales, options, inventory=()):
    """Mean over observed targets per case, then over cases."""
    weights, slopes = quadrature
    valid = torch.isfinite(truth)
    w = weights.flatten() * valid
    mass = w.sum(dim=-1)
    residual = (pred - torch.where(valid, truth, pred.detach())) / scales
    loss = options.get("loss", "mse")
    if inventory:
        # The decoder and the loss integrate over the same physical support.
        idx = list(inventory)
        measure = w[:, idx] / mass[:, idx, None]
        p = torch.where(valid[:, idx], pred[:, idx], 0.0)
        t = torch.where(valid[:, idx], truth[:, idx], 0.0)
        pm = (p * measure).sum(-1, keepdim=True)
        tm = (t * measure).sum(-1, keepdim=True)
        residual[:, idx] = p / pm - t / tm
    observed = mass > 0
    errors = (w * point_loss(residual, loss)).sum(dim=-1) / mass.masked_fill(~observed, 1)
    if inventory:
        errors[:, idx] += point_loss(2 * (pm - tm) / (pm + tm), loss)[..., 0]
    if slopes:
        r = residual.unflatten(-1, weights.shape)
        mask = valid.unflatten(-1, weights.shape)
        for dim, factor, weight in slopes:
            pair = mask.unfold(dim, 2, 1).all(-1)
            w = pair * weight
            mass = w.sum((-3, -2, -1))
            cost = point_loss(r.diff(dim=dim) * factor, loss)
            errors = errors + (w * cost).sum((-3, -2, -1)) / mass.masked_fill(mass == 0, 1)
    return (errors.sum(dim=1) / observed.sum(dim=1).clamp_min(1)).mean()


def target_fields(sample, truth, targets):
    return torch.stack([
        truth[k] if k in truth else sample.x.new_full(sample.shape, float("nan"))
        for k in targets
    ]).flatten(1)
