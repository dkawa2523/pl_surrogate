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
    if "loss_space" in options and options["loss_space"] not in ("physical", "transformed"):
        raise ValueError("loss_space must be physical or transformed")
    if options.get("loss_average", "case") not in ("case", "term"):
        raise ValueError("loss_average must be case or term")
    if options.get("loss_measure", "physical") not in ("physical", "points"):
        raise ValueError("loss_measure must be physical or points")
    for key in ("loss_scales", "gradient_length"):
        check_scales(options.get(key, {}), targets, key)


def loss_scales(stats, spec, options, *, projection=False):
    """Keep response projection in the original basis units when the loss changes."""
    space = None if projection else options.get("loss_space")
    physical = space == "physical" or (space is None and "volume_grid" in options)
    scales = stats["scale"] if physical else stats.get("fit_scale", stats["scale"])
    scales = scales.clone()
    for i, key in enumerate(spec["targets"]):
        if projection and (key in options.get("log_targets", ()) or key in options.get("asinh_targets", ())):
            continue  # A physical loss override is not a scale for transformed basis labels.
        if key in options.get("loss_scales", {}):
            scales[i] = options["loss_scales"][key]
    return scales[:, None]


def check_teacher_support(training, teachers, options):
    """Only finite training labels can activate teacher settings. Time pairs are not spatial slopes."""
    keys = {k for _, truth in training for k in truth}
    explicit = options.keys() & {"loss", "loss_measure", "loss_space"}
    if not keys and explicit:
        raise ValueError(f"{sorted(explicit)} requires training labels; set physics losses on their equations")
    fields = {teachers[k]["field"] if k in teachers else k for k in keys}
    for name in options.get("loss_scales", {}):
        if name not in fields:
            raise ValueError(f"loss_scales.{name} needs a training label for {name}")
    for name in options.get("gradient_length", {}):
        for _, truth in training:
            if name not in truth:
                continue
            valid = torch.isfinite(truth[name])
            if any(valid.unfold(d, 2, 1).all(-1).any() for d in range(1, valid.ndim)):
                break
        else:
            raise ValueError(f"gradient_length.{name} needs spatially adjacent training labels for {name}")


def point_loss(residual, loss, *, delta=1.0):
    if loss == "mse":
        return residual.square()
    if loss == "mae":
        return residual.abs()
    if loss == "huber":
        return F.huber_loss(residual, torch.zeros_like(residual), reduction="none", delta=delta)
    raise ValueError(f"unknown loss {loss}")


def teacher_weights(spec, sample, options, device="cpu", *, dt=None):
    axes = tuple(sample.axes.values())
    if dt is None:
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


def teacher_totals(pred, truth, quadrature, scales, options, inventory=()):
    """Accumulate point and spatial-pair penalties with their own valid measures."""
    weights, slopes = quadrature
    valid = torch.isfinite(truth)
    w = weights.flatten() * valid
    mass = w.sum(dim=-1)
    residual = (pred - torch.where(valid, truth, pred.detach())) / scales
    loss = options.get("loss", "mse")
    inventory_means = None
    if inventory:
        # The decoder and the loss integrate over the same physical support.
        idx = list(inventory)
        measure = w[:, idx] / mass[:, idx, None]
        p = torch.where(valid[:, idx], pred[:, idx], 0.0)
        t = torch.where(valid[:, idx], truth[:, idx], 0.0)
        pm = (p * measure).sum(-1, keepdim=True)
        tm = (t * measure).sum(-1, keepdim=True)
        residual[:, idx] = p / pm - t / tm
        inventory_means = idx, pm, tm
    costs = [(w * point_loss(residual, loss)).sum(dim=-1)]
    measures = [mass]
    if inventory_means is not None:
        idx, pm, tm = inventory_means
        balance = torch.zeros_like(mass)
        balance[:, idx] = point_loss(2 * (pm - tm) / (pm + tm), loss)[..., 0]
        costs.append(balance)
        measures.append(torch.ones_like(mass))
    if slopes:
        r = residual.unflatten(-1, weights.shape)
        mask = valid.unflatten(-1, weights.shape)
        for dim, factor, weight in slopes:
            pair = mask.unfold(dim, 2, 1).all(-1)
            w = pair * weight
            measures.append(w.flatten(2).sum(-1))
            cost = point_loss(r.diff(dim=dim) * factor, loss)
            costs.append((w * cost).flatten(2).sum(-1))
    return torch.stack((torch.stack(costs), torch.stack(measures)))


def teacher_loss(totals, factors):
    """Normalize once per trajectory. Missing intervals must not change teacher weights."""
    costs, mass = totals
    observed = mass[0] > 0
    errors = (costs / mass.masked_fill(mass == 0, 1)).sum(dim=0)
    if factors is not None:
        return (errors * factors).sum(dim=1).mean()
    return (errors.sum(dim=1) / observed.sum(dim=1).clamp_min(1)).mean()


def target_fields(sample, truth, targets):
    return torch.stack([
        truth[k] if k in truth else sample.x.new_full(sample.shape, float("nan"))
        for k in targets
    ]).flatten(1)


def observation_loss(spec, sample, fields, truth, name, stats, options):
    """Observe the physical field first, then compare in the chosen label space."""
    pred, measure, _, times = teacher_values(spec, sample, fields, name)
    valid = torch.isfinite(truth)
    if not torch.isfinite(pred[valid]).all():
        raise ValueError(f"{sample.id}: incomplete prediction for {name}")
    field = spec["teachers"][name]["field"]
    i = list(spec["targets"]).index(field)
    value = pred[valid]
    scale = stats["scale"][i]
    if options.get("loss_space") == "transformed":
        from .transforms import transform_target

        value = transform_target(value, field, scale, options)
        scale = stats["fit_scale"][i]
    residual = (value - truth[valid]) / options.get("loss_scales", {}).get(field, scale)
    cost = point_loss(residual, options.get("loss", "mse"))
    if options.get("loss_measure") == "points":
        measure = torch.ones_like(measure)
    w = tensor_weights(measure, widths(times))[valid]
    return (cost * (w / w.sum())).sum()
