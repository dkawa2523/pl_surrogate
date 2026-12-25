"""Fit on training trajectories. All field consumers see restored physical units."""

import torch


def input_names(sample):
    return sample.names + (["t"] if sample.signature["timed"] else [])


def _channel(sample, key):
    return sample.t[:, None, None] if key == "t" else sample.raw[key]


def _feature(value, key, options, case=None):
    if key in options.get("log_features", ()):
        if (value <= 0).any():
            prefix = f"{case}: " if case else ""
            raise ValueError(f"{prefix}log feature {key} must be positive")
        return value.log()
    return value


def validate_transforms(options, targets, validation):
    logs = options.get("log_features", [])
    if not isinstance(logs, list) or not all(k in options["features"] for k in logs):
        raise ValueError("log_features must list selected features")
    for s, _ in validation:
        for k in logs:
            _feature(s.raw[k], k, options, s.id)
    transformed = set()
    for key in ("log_targets", "asinh_targets"):
        names = options.get(key, [])
        if not isinstance(names, list) or not all(isinstance(k, str) and k in targets for k in names):
            raise ValueError(f"{key} must list known targets")
        if transformed.intersection(names):
            raise ValueError("choose one transform per target")
        transformed.update(names)
    if transformed.intersection(options.get("loss_scales", {})):
        raise ValueError("transformed targets use fitted scales, omit their loss_scales")
    return transformed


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
        vals = _feature(vals, k, options)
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


def range_flags(sample, stats):
    """Compare physical values with their training endpoints, including a strict zero."""
    bad = []
    for i, k in enumerate(input_names(sample)):
        z = _channel(sample, k)
        lo, hi = stats["low"][i], stats["high"][i]
        if z.amin() < lo - lo.abs() * 1e-10 or z.amax() > hi + hi.abs() * 1e-10:
            bad.append(k)
    return bad


def standardized_channel(sample, stats, options, index, key, *, vector=False):
    v = _channel(sample, key)
    if vector:
        v = v[:, :1, :1]
    v = _feature(v, key, options, sample.id)
    return (v - stats["in_mean"][index]) / stats["in_std"][index]


def standardized(sample, stats, options, *, vector=False):
    shape = (len(sample.t), 1, 1) if vector else sample.shape
    values = []
    for i, k in enumerate(input_names(sample)):
        v = standardized_channel(sample, stats, options, i, k, vector=vector)
        values.append(v.expand(shape))
    return torch.stack(values, dim=1)


def transform_training(pairs, options, targets, stats):
    """Only transform training labels. Validation and physics retain physical units."""
    if not (options.get("log_targets") or options.get("asinh_targets")):
        return pairs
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
        if log:
            # Changing units adds a constant to log(y). The centre absorbs
            # that shift, so neither the cutoff nor fallback depends on it.
            std = values.std(unbiased=False)
            scale[i] = std if std > 1e-12 else 1.0
        else:
            scale[i] = _scale(values)
    stats["fit_scale"] = scale
    return converted


def fit_reference(options, targets, shape, training, stats):
    """Learn the reference only on training frames. Keep it in double precision."""
    center = options["center_field"]
    reference = torch.zeros(shape, dtype=torch.float64)
    buffers = {"reference": reference}
    if isinstance(center, list):
        response = torch.ones_like(reference)
        trend = reference.new_zeros(len(targets), len(center))
        buffers.update(response=response, trend=trend)
    if training is None:
        return buffers
    scale = stats.setdefault("fit_scale", stats["scale"].clone())
    if isinstance(center, list):
        indices = [options["features"].index(key) for key in center]
        controls = [torch.cat([
            standardized_channel(s, stats, options, j, key, vector=True)
            for j, key in zip(indices, center)
        ], 1).flatten(1) for s, _ in training]
    for i, name in enumerate(targets):
        rows = [y[name] for _, y in training if name in y]
        if not rows:
            raise ValueError(f"{name}: center_field needs observations")
        values = torch.cat(rows)
        mean = values.nanmean(0)
        if mean.isnan().all():
            raise ValueError(f"{name}: center_field needs observations")
        deviation = (values - mean).square().nanmean().sqrt()
        if deviation > 1e-12 * scale[i]:
            scale[i] = deviation
        reference[i] = torch.where(mean.isnan(), 0, (mean - stats["offset"][i]) / scale[i])
        if isinstance(center, list):
            # Fit a scalar response to each frame's projection onto
            # the spatial variation pattern. Keep the loss in the
            # original channel scale; no division by small local SDs.
            delta = (values - mean) / scale[i]
            sd = delta.square().nanmean(0).sqrt()
            response[i] = torch.where(sd > 1e-12, sd, 1.)
            mass = (torch.isfinite(delta) * response[i].square()).sum((1, 2))
            valid = mass > 0
            amp = (delta * response[i]).nansum((1, 2))[valid] / mass[valid]
            inputs = torch.cat([x for x, (_, y) in zip(controls, training) if name in y])
            # Ignore directions the network input precision cannot resolve.
            dtype = torch.float32 if options.get("precision") == "float32" else values.dtype
            trend[i] = torch.linalg.pinv(inputs[valid], rtol=torch.finfo(dtype).eps**.5) @ amp
    return buffers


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
