"""Fit on training trajectories. All field consumers see restored physical units."""

import torch


def input_names(sample):
    return sample.names + (["t"] if sample.signature["timed"] else [])


def _channel(sample, key):
    return sample.t[:, None, None] if key == "t" else sample.raw[key]


def _scale(v):
    std = v.std(unbiased=False)
    return std if std > 1e-12 * v.abs().max() else v.abs().max().clamp_min(1.0)


def statistics(training, targets, scales, *, options=None, masks=None):
    """Fit one channel at a time, without concatenating full trajectories of all channels."""
    options = options or {}
    inventory = options.get("inventory", [])
    positive = set(inventory).union(options.get("positive", []))
    raw = set(options.get("unscaled", []))
    raw.update((masks or {}).get(k) for k in inventory)
    columns = []
    for k in input_names(training[0][0]):
        views = [_channel(s, k) for s, _ in training]
        if all(v.stride()[-2:] == (0, 0) for v in views):
            # Each frame would repeat the same scalar H*W times on this fixed grid.
            views = [v[:, 0, 0] for v in views]
        vals = torch.cat([v.flatten() for v in views])
        lo, hi = vals.amin(), vals.amax()
        if k in options.get("log_features", []):
            if lo <= 0:
                raise ValueError(f"log feature {k} must be positive")
            vals = vals.log()
        if k in raw:
            mean, std = vals.new_zeros(()), vals.new_ones(())
        elif k in options.get("spatial", []):
            # A fixed pattern common to every map supplies no inter-case variance.
            std = vals.reshape(len(training), -1).var(0, correction=0).mean().sqrt()
            mean = vals.mean()
            if not std > 0:
                raise ValueError(f"omit invariant map {k} from the selected features")
        else:
            mean, std = vals.mean(), _scale(vals)
        columns.append(torch.stack([mean, std, lo, hi]))
    result = dict(zip(["in_mean", "in_std", "low", "high"], torch.stack(columns, dim=1)))
    offsets, factors = [], []
    for key in targets:
        observed = [y[key][torch.isfinite(y[key])] for _, y in training if key in y]
        if not any(v.numel() for v in observed):
            if key not in scales:
                raise ValueError(f"{key}: unobserved, set physical_scales and train with physics")
            offsets.append(0.0)
            factors.append(scales[key])
        else:
            vals = torch.cat(observed)
            # A positive decoder works in scale units, avoiding cancellation near zero.
            offsets.append(0.0 if key in positive else vals.mean().item())
            factors.append(scales[key] if key in scales else _scale(vals).item())
    result["offset"] = torch.tensor(offsets, dtype=torch.float64)
    result["scale"] = torch.tensor(factors, dtype=torch.float64)
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite training transform; check units and input magnitudes")
    return result


def range_flags(sample, stats, logs=()):
    tol = stats["in_std"] * 1e-10
    bad = []
    for i, k in enumerate(input_names(sample)):
        z = _channel(sample, k)
        lo, hi = stats["low"][i], stats["high"][i]
        lower, upper = (lo * 1e-10, hi * 1e-10) if k in logs else (tol[i], tol[i])
        if z.amin() < lo - lower or z.amax() > hi + upper:
            bad.append(k)
    return bad


def standardized_channel(sample, stats, index, key, *, vector=False, logs=()):
    v = _channel(sample, key)
    if vector:
        v = v[:, :1, :1]
    if key in logs:
        if (v <= 0).any():
            raise ValueError(f"{sample.id}: log feature {key} must be positive")
        v = v.log()
    return (v - stats["in_mean"][index]) / stats["in_std"][index]


def standardized(sample, stats, *, vector=False, logs=()):
    shape = (len(sample.t), 1, 1) if vector else sample.shape
    values = []
    for i, k in enumerate(input_names(sample)):
        v = standardized_channel(sample, stats, i, k, vector=vector, logs=logs)
        values.append(v.expand(shape))
    return torch.stack(values, dim=1)


def transform_training(pairs, options, targets, stats):
    """Only transform training labels. Validation and physics retain physical units."""
    scale = stats["scale"].clone()
    converted = [(s, dict(y)) for s, y in pairs]
    for i, key in enumerate(targets):
        log = key in options.get("log_targets", ())
        if not log and key not in options.get("asinh_targets", ()):
            continue
        observed = []
        for s, y in converted:
            if key not in y:
                continue
            if log and (y[key] <= 0).any():
                raise ValueError(f"{s.id}: log target {key} must be positive")
            y[key] = y[key].log() if log else torch.asinh(y[key] / scale[i])
            observed.append(y[key][torch.isfinite(y[key])])
        if not any(v.numel() for v in observed):
            raise ValueError(f"{key}: a target transform needs observed training values")
        values = torch.cat(observed)
        stats["offset"][i] = values.mean()
        scale[i] = _scale(values)
    stats["fit_scale"] = scale
    return converted


def normalize_fields(fields, stats):
    scale = stats.get("fit_scale", stats["scale"])
    return (fields - stats["offset"][:, None, None]) / scale[:, None, None]


def fit_fields(pred, stats):
    scale = stats.get("fit_scale", stats["scale"])
    return pred * scale[:, None, None] + stats["offset"][:, None, None]


def physical_fields(restored, targets, stats, options):
    if not torch.isfinite(restored).all():
        raise FloatingPointError("nonfinite physical prediction")
    result = dict(zip(targets, restored.unbind(1), strict=True))
    for i, key in enumerate(targets):
        if key in options.get("log_targets", ()):
            result[key] = result[key].exp()
            if (result[key] <= 0).any():
                raise FloatingPointError(f"{key}: exponential underflow")
        elif key in options.get("asinh_targets", ()):
            result[key] = result[key].sinh() * stats["scale"][i]
        else:
            continue
        if not torch.isfinite(result[key]).all():
            raise FloatingPointError(f"{key}: nonfinite inverse transform")
    return result


def support_mask(sample, spec):
    if sample.signature["timed"]:
        raise ValueError("fixed support requires steady cases")
    masks = spec.get("masks", {})
    return torch.stack([
        sample.raw[masks[k]][0].bool() if k in masks else torch.ones(sample.shape[1:], dtype=torch.bool)
        for k in spec["targets"]
    ])


def fixed_support(options, data, spec):
    sample = data["train"][0][0]
    support = support_mask(sample, spec)
    options["spatial"] = [k for k in sample.names if k not in sample.signature["conditions"]]
    for part, examples in data.items():
        for sample, truth in examples:
            if not torch.equal(support_mask(sample, spec), support):
                raise ValueError(f"{sample.id}: requires fixed target masks")
            if part == "train":
                for k, active in zip(spec["targets"], support):
                    if k not in truth or not active.any() or not torch.isfinite(truth[k][0, active]).all():
                        raise ValueError(f"{sample.id}: requires complete {k} inside its mask")
                    if options["kind"] == "rbf" and k in options.get("log_targets", []) and (truth[k][0, active] <= 0).any():
                        raise ValueError(f"{sample.id}: log target {k} must be positive")
    return support
