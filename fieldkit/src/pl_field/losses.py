"""Pointwise penalties and field supervision on valid samples and spatial pairs."""

import torch
from torch.nn import functional as F

from .data import check_scales
from .grid import space_widths, tensor_weights, time_widths, widths
from .observables import teacher_values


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
    """Use the same label units for response projection and field supervision."""
    # A trace is taken after physical decoding, so its labels keep their units.
    scales = stats["scale"] if "volume_grid" in options else stats.get("fit_scale", stats["scale"])
    scales = scales.clone()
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
    axes = tuple(sample.axes.values())
    dt = time_widths(sample)
    spans = space_widths(spec, *axes)
    points = options.get("loss_measure") == "points"
    area = dt.new_ones(sample.shape[1:]) if points else tensor_weights(*spans)
    slopes = []
    if lengths := options.get("gradient_length"):
        length = dt.new_tensor([lengths.get(k, 0) for k in spec["targets"]]).reshape(-1, *(1,) * len(sample.shape))
        # The edge measure replaces one nodal width. Keep transverse widths
        # and physical times, and do not extrapolate across exterior faces.
        for i, axis in enumerate(axes):
            dim = -1 - i
            step = axis.diff()
            if points:
                weight = dt.reshape(-1, *(1,) * area.ndim)
            else:
                radial = i == 0 and spec.get("measure") == "axisymmetric"
                face = torch.pi * axis.square().diff() if radial else step
                weight = tensor_weights(*spans[:i], face, *spans[i + 1:], dt)
            factor = length / step.reshape(-1, *(1,) * i)
            slopes.append((dim, factor.to(device), weight.to(device)))
    return tensor_weights(area, dt).to(device), slopes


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
            mass = w.flatten(2).sum(-1)
            cost = point_loss(r.diff(dim=dim) * factor, loss)
            errors = errors + (w * cost).flatten(2).sum(-1) / mass.masked_fill(mass == 0, 1)
    return (errors.sum(dim=1) / observed.sum(dim=1).clamp_min(1)).mean()


def target_fields(sample, truth, targets):
    return torch.stack([
        truth[k] if k in truth else sample.x.new_full(sample.shape, float("nan"))
        for k in targets
    ]).flatten(1)


def observation_loss(spec, sample, fields, truth, name, stats, options):
    """Compare the physical field and reference on the same spatial and temporal support."""
    pred, measure, _, times = teacher_values(spec, sample, fields, name)
    valid = torch.isfinite(truth)
    if not torch.isfinite(pred[valid]).all():
        raise ValueError(f"{sample.id}: incomplete prediction for {name}")
    field = spec["teachers"][name]["field"]
    scale = options.get("loss_scales", {}).get(field, stats["scale"][list(spec["targets"]).index(field)])
    residual = (pred[valid] - truth[valid]) / scale
    cost = point_loss(residual, options.get("loss", "mse"))
    if options.get("loss_measure") == "points":
        measure = torch.ones_like(measure)
    w = tensor_weights(measure, widths(times))[valid]
    return (cost * (w / w.sum())).sum()
