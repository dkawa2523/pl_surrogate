"""Fit on training trajectories. All field consumers see restored physical units."""

import torch

from .grid import space_weights, space_widths, tensor_weights, time_widths, widths
from .observables import teacher_measure


def input_names(sample):
    if not sample.signature["timed"]:
        return sample.names
    return sample.names + (["t", "elapsed"] if sample.signature.get("elapsed") else ["t"])


def _channel(sample, key):
    if key == "t" or (key == "elapsed" and sample.signature.get("elapsed")):
        seconds = sample.t if key == "t" else sample.t - sample.origin_time
        return seconds.reshape(-1, *(1,) * len(sample.axes))
    return sample.raw[key]


def _compact(v):
    """Keep only one copy along broadcast dimensions until a model needs a full array."""
    return v[tuple(slice(None) if stride else slice(1) for stride in v.stride())]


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
            _feature(_compact(s.raw[k]), k, options, s.id)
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


def _physical_sampling(training, spec):
    # Preserve sample averaging only for the original fixed 2D workflows.
    return (len(training[0][0].axes) != 2 or "map_grids" in spec or "surface" in spec
            or any("points" in rule or "times" in rule or "v" in rule["section"]
                   for rule in spec.get("teachers", {}).values())
            or any(s.query_grid is not None or s.origin_time is not None or s.signature.get("map_times")
                   for s, _ in training))


def _moments(rows, *, log=False):
    """Fit pooled samples or a mixture of equal-mass trajectory distributions."""
    samples, cases = [], []
    for values, weight in rows:
        if weight is None:
            samples.append(values.flatten())
        else:
            w = weight / weight.sum()
            mean = (values * w).sum()
            variance = ((values - mean).square() * w).sum()
            cases.append(torch.stack((mean, variance, values.abs().max())))
    if cases:
        centres, variances, peaks = torch.stack(cases).unbind(1)
        mean = centres.mean()
        std = (variances + (centres - mean).square()).mean().sqrt()
        peak = peaks.max()
    elif samples:
        v = torch.cat(samples)
        mean, std, peak = v.mean(), v.std(unbiased=False), v.abs().max()
    else:
        return None
    if log:
        # A change of units merely shifts the log centre.
        return mean, std if std > 1e-12 else std.new_ones(())
    # A nonzero constant still has physical units, including below one.
    return mean, std if std > 1e-12 * peak else torch.where(peak > 0, peak, 1.)


def _labels(key, teachers):
    return [key, *(name for name, rule in teachers.items() if rule["field"] == key)]


def _target_rows(training, spec, key, *, log=False, asinh_scale=None, convert=False):
    """Collect only observed labels. Non-grid observations stay in physical units for the loss."""
    teachers = spec.get("teachers", {})
    labels = _labels(key, teachers)
    weighted = _physical_sampling(training, spec)
    for sample, truth in training:
        values, weights = [], []
        for label in labels:
            if label not in truth:
                continue
            v = truth[label]
            if log or asinh_scale is not None:
                if log and (v <= 0).any():
                    raise ValueError(f"{sample.id}: log target {key} must be positive")
                v = v.log() if log else torch.asinh(v / asinh_scale)
                if convert and label == key:
                    truth[key] = v
            valid = torch.isfinite(v)
            if not valid.any():
                continue
            if not weighted:
                yield v[valid], None
                continue
            if label == key:
                w = tensor_weights(space_weights(spec, *sample.axes.values()), time_widths(sample))
            else:
                w = teacher_measure(sample, teachers[label])
            values.append(v[valid])
            weights.append(w[valid])
        if len(values) == 1:
            yield values[0], weights[0]
        elif values:
            # Different probes may have incomparable measures (e.g. a line and a plane).
            yield torch.cat(values), torch.cat([w / w.sum() for w in weights])


def target_statistics(training, spec):
    """Physical centres and scales shared by all candidates, before any transform."""
    scales = spec.get("physical_scales", {})
    result = {}
    for key in spec["targets"]:
        fitted = _moments(_target_rows(training, spec, key))
        if fitted is not None:
            mean, std = fitted
            result[key] = mean.item(), scales.get(key, std.item())
        elif key in scales:
            result[key] = 0., scales[key]
        else:
            raise ValueError(f"{key}: unobserved, set physical_scales and train with physics")
    return result


def _input_weights(sample, spec, key, shape):
    # Omitted axes represent an invariant quantity and contribute unit mass.
    if key in sample.map_axes:
        source = sample.map_axes[key]
        if "points" in source:
            weight = source.get("weights")
            axes = (weight if weight is not None else sample.t.new_ones(len(source["points"])),)
        else:
            axes = space_widths({}, *source.values())
    else:
        axes = space_widths(spec, *sample.axes.values())
    factors = (*axes, widths(sample.t))
    return tensor_weights(*(w if n > 1 else w.new_ones(1)
                            for n, w in zip(reversed(shape), factors, strict=True)))


def statistics(training, physical, *, options, spec):
    """Fit one channel at a time using the training partition only."""
    inventory = options.get("inventory", [])
    positive = set(inventory).union(options.get("positive", []))
    raw = set(options.get("unscaled", []))
    raw.update(spec.get("masks", {}).get(k) for k in inventory)
    weighted = _physical_sampling(training, spec)
    columns = []
    for k in input_names(training[0][0]):
        views = [_channel(s, k) for s, _ in training]
        if weighted:
            views = [_compact(v) for v in views]
        elif all(not any(v.stride()[1:]) for v in views):
            # Repetition over the original fixed grid does not change the scalar mean.
            views = [v.flatten(1)[:, 0] for v in views]
        lo = torch.stack([v.amin() for v in views]).amin()
        hi = torch.stack([v.amax() for v in views]).amax()
        if k in raw:
            mean, std = lo.new_zeros(()), lo.new_ones(())
        elif k in options.get("spatial", []):
            # A fixed pattern common to every map supplies no inter-case variance.
            vals = torch.cat([_feature(v, k, options).flatten() for v in views])
            std = vals.reshape(len(training), -1).var(0, correction=0).mean().sqrt()
            mean = vals.mean()
            if not std > 0:
                raise ValueError(f"omit invariant map {k} from the selected features")
        else:
            rows = ((_feature(v, k, options), _input_weights(s, spec, k, v.shape) if weighted else None)
                    for v, (s, _) in zip(views, training))
            mean, std = _moments(rows, log=k in options.get("log_features", ()))
        columns.append(torch.stack([mean, std, lo, hi]))
    result = dict(zip(["in_mean", "in_std", "low", "high"], torch.stack(columns, dim=1)))
    result["offset"] = torch.tensor([0. if k in positive else mean
                                     for k, (mean, _) in physical.items()], dtype=torch.float64)
    result["scale"] = torch.tensor([scale for _, scale in physical.values()], dtype=torch.float64)
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite training transform; check units and input magnitudes")
    return result


def range_flags(sample, stats):
    """Compare physical values with their training endpoints, including a strict zero."""
    bad = []
    for i, k in enumerate(input_names(sample)):
        z = _compact(_channel(sample, k))
        lo, hi = stats["low"][i], stats["high"][i]
        if z.amin() < lo - lo.abs() * 1e-10 or z.amax() > hi + hi.abs() * 1e-10:
            bad.append(k)
    return bad


def standardized_channel(sample, stats, options, index, key, *, vector=False, shape=None):
    v = _channel(sample, key)
    if vector:
        v = v[(slice(None), *(slice(1) for _ in sample.axes))]
    a = _feature(_compact(v), key, options, sample.id)
    return ((a - stats["in_mean"][index]) / stats["in_std"][index]).expand(shape or v.shape)


def standardized(sample, stats, options, *, vector=False):
    shape = (len(sample.t), *(1,) * len(sample.axes)) if vector else sample.shape
    return torch.stack([
        standardized_channel(sample, stats, options, i, k, vector=vector, shape=shape)
        for i, k in enumerate(input_names(sample))
    ], dim=1)


def transform_training(pairs, options, targets, stats, spec, *, physical=False):
    """Fit the decoder scale. A physical observation of the decoded field keeps its labels."""
    if not (options.get("log_targets") or options.get("asinh_targets")):
        return pairs
    scale = stats["scale"].clone()
    converted = pairs if physical else [(s, dict(y)) for s, y in pairs]
    for i, key in enumerate(targets):
        log = key in options.get("log_targets", ())
        if not log and key not in options.get("asinh_targets", ()):
            continue
        rows = _target_rows(converted, spec, key, log=log, asinh_scale=None if log else scale[i],
                            convert=not physical)
        fitted = _moments(rows, log=log)
        if fitted is None:
            raise ValueError(f"{key}: a target transform needs observed training values")
        stats["offset"][i], scale[i] = fitted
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
        values = torch.cat(rows)
        mean = values.nanmean(0)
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


def _affine(fields, stats):
    shape = (-1, *(1,) * (fields.ndim - 2))
    return stats["offset"].reshape(shape), stats.get("fit_scale", stats["scale"]).reshape(shape)


def normalize_fields(fields, stats):
    offset, scale = _affine(fields, stats)
    return (fields - offset) / scale


def fit_fields(pred, stats):
    offset, scale = _affine(pred, stats)
    return pred * scale + offset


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
                    if k in options.get("log_targets", []) and (truth[k][0, active] <= 0).any():
                        raise ValueError(f"{sample.id}: log target {k} must be positive")
    return support
