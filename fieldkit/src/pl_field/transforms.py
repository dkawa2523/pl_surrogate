"""Fit on training trajectories. All field consumers see restored physical units."""

from typing import TYPE_CHECKING

import torch

from .data import CaseBuffer, compact_view, map_channels
from .grid import masked_values, point_weights, space_weights, space_widths, tensor_weights, time_widths, widths
from .observables import teacher_measure

if TYPE_CHECKING:
    from jaxtyping import Float

    # A row is one time frame or an independent sample. The field axis is always second.
    FieldBatch = Float[torch.Tensor, "frames fields *space"]
    Field = Float[torch.Tensor, "frames *space"]
else:
    FieldBatch = Field = torch.Tensor


def input_names(sample):
    if not sample.signature["timed"]:
        return sample.names
    return sample.names + (["t", "elapsed"] if sample.signature.get("elapsed") else ["t"])


def input_channel(sample, key, options=None):
    """Physical values on the predictor clock, before scaling or projection."""
    if key == "t" or (key == "elapsed" and sample.signature.get("elapsed")):
        seconds = sample.t if key == "t" else sample.t - sample.origin_time
        return seconds.reshape(-1, *(1,) * len(sample.axes))
    values = sample.raw[key]
    # For an initial state and interval inputs, there is no interval past the final time.
    if options and "initial_features" in options and key not in options["initial_features"]:
        return values[:-1]
    return values


def feature_values(value, key, options, case=None):
    """Apply the selected feature transform before affine normalization."""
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
            feature_values(compact_view(input_channel(s, k, options)), k, options, s.id)
    transformed = set()
    for key in ("log_targets", "asinh_targets"):
        names = options.get(key, [])
        if not isinstance(names, list) or not all(isinstance(k, str) and k in targets for k in names):
            raise ValueError(f"{key} must list known targets")
        if transformed.intersection(names):
            raise ValueError("choose one transform per target")
        transformed.update(names)
    if "loss_space" in options and not transformed:
        raise ValueError("loss_space requires log_targets or asinh_targets")
    if options.get("loss_space") != "physical" and transformed.intersection(options.get("loss_scales", {})):
        raise ValueError("transformed targets use fitted scales, omit their loss_scales")
    return transformed


def validate_residual(options, spec, signature, layouts):
    sources = options["residual_from"]
    if not isinstance(sources, dict) or not sources or not sources.keys() <= spec["targets"].keys():
        raise ValueError("residual_from must map target names to input maps")
    for target, source in sources.items():
        if (not isinstance(source, str) or source not in options["features"]
                or source not in signature["maps"] or source in layouts):
            raise ValueError(f"residual_from.{target} requires a selected input map on the output grid")
        unit = spec["targets"][target]
        if unit is None or spec.get("units", {}).get(source) != unit:
            raise ValueError(f"residual_from.{target}: declare the same unit for {source} and {target}")


def _moments(rows, *, log=False):
    """Each trajectory contributes one distribution on its measured support."""
    cases = []
    for values, weight in rows:
        w = weight / weight.sum()
        mean = (values * w).sum()
        variance = (values - mean).square_().mul_(w).sum()
        del w
        cases.append(torch.stack((mean, variance, values.abs().max())))
    if not cases:
        return None
    centres, variances, peaks = torch.stack(cases).unbind(1)
    mean = centres.mean()
    std = (variances + (centres - mean).square()).mean().sqrt()
    # A change of units only translates log values, so use an absolute cutoff there.
    reference = std.new_ones(()) if log else peaks.max()
    if std <= 1e-12 * reference:
        std = std.new_zeros(())
    return mean, std, reference


def _transform_scale(std, peak):
    """A constant channel still needs a positive divisor for the numerical transform."""
    return std if std > 0 else torch.where(peak > 0, peak, 1.)


def _labels(key, teachers):
    return [key, *(name for name, rule in teachers.items() if rule["field"] == key)]


def _grid_measure(sample, spec):
    return tensor_weights(space_weights(spec, *sample.axes.values()), time_widths(sample))


def transform_target(value, key, scale, options):
    """Map an observed value, after any spatial and temporal interpolation."""
    if key in options.get("log_targets", ()):
        return value.log()
    if key in options.get("asinh_targets", ()):
        return torch.asinh(value / scale)
    return value


def _target_rows(training, spec, key, *, options=None, scale=None, convert=False):
    """Collect label statistics and retain transformed values only where needed."""
    teachers = spec.get("teachers", {})
    base = (options or {}).get("residual_from", {}).get(key)
    # Profiles observe the restored field. Only grid labels define the correction.
    labels = [key] if base else _labels(key, teachers)
    for sample, truth in training:
        values, weights = [], []
        for label in labels:
            if label not in truth:
                continue
            v = truth[label]
            if options is not None:
                if key in options.get("log_targets", ()) and (v <= 0).any():
                    raise ValueError(f"{sample.id}: log target {key} must be positive")
                if base:
                    v = v - sample.raw[base]
                    if torch.isinf(v).any():
                        raise ValueError(f"{sample.id}: nonfinite correction for {key}")
                else:
                    v = transform_target(v, key, scale, options)
                if convert and (label == key or options.get("loss_space") == "transformed"):
                    truth[label] = v
            valid = torch.isfinite(v)
            if not valid.any():
                continue
            if label == key:
                w = _grid_measure(sample, spec)
            else:
                w = teacher_measure(sample, teachers[label])
            values.append(masked_values(v, valid))
            weights.append(masked_values(w, valid))
        if len(values) == 1:
            yield values[0], weights[0]
        elif values:
            # Different probes may have incomparable measures (e.g. a line and a plane).
            yield torch.cat(values), torch.cat([w / w.sum() for w in weights])


def target_statistics(training, spec):
    """Keep observed spread separate from the divisor used to transform a field."""
    scales = spec.get("physical_scales", {})
    transforms, observed = {}, {}
    for key in spec["targets"]:
        fitted = _moments(_target_rows(training, spec, key))
        if fitted is not None:
            mean, std, peak = fitted
            divisor = _transform_scale(std, peak)
            transforms[key] = mean.item(), scales.get(key, divisor.item())
            observed[key] = std.item(), peak.item()
        elif key in scales:
            transforms[key] = 0., scales[key]
        else:
            raise ValueError(f"{key}: unobserved, set physical_scales and train with physics")
    return transforms, observed


def source_widths(spec, key, source):
    """Axis weights for a resolved source. Fixed layouts also work without cases."""
    if "points" in source:
        return (point_weights(source),)
    group = next(g for g in spec["map_grids"].values() if key in map_channels(g, spec.get("drives", {})))
    return space_widths(group, *source.values())


def input_measure(sample, spec, key):
    if key in sample.map_axes:
        return source_widths(spec, key, sample.map_axes[key])
    return space_widths(spec, *sample.axes.values())


def _input_rows(training, spec, key, options):
    # Both local grids and named point measures can vary between cases.
    first = training[0][0]
    fixed = (input_measure(first, spec, key)
             if key in first.map_axes and key not in first.signature.get("point_dimensions", {}) else None)
    for sample, _ in training:
        values = input_channel(sample, key, options)
        if not len(values):
            continue
        v = compact_view(values)
        space = fixed or input_measure(sample, spec, key)
        # Omitted axes represent an invariant quantity and contribute unit mass.
        dt = sample.t.diff() if len(values) == len(sample.t) - 1 else widths(sample.t)
        factors = (*space, dt)
        weight = tensor_weights(*(w if n > 1 else w.new_ones(1)
                                  for n, w in zip(reversed(v.shape), factors, strict=True)))
        yield feature_values(v, key, options), weight


def _site_moments(values):
    """Remove each site's baseline before measuring variation across fixed-support cases."""
    origin = values[0].clone()
    values.sub_(origin)
    return origin + values.mean(0), values.var(0, correction=0)


def statistics(training, physical, *, options, spec, raw, zero_origin, scalar_sites):
    """Fit one channel at a time using the training partition only."""
    first = training[0][0]
    spatial = options.get("spatial", ())
    centers = []
    columns = []
    for k in input_names(first):
        # Input clocks have already been interpolated to the computation times.
        values = (compact_view(input_channel(s, k, options)) for s, _ in training)
        bounds = [(v.amin(), v.amax()) for v in values if v.numel()]
        lo = torch.stack([a for a, _ in bounds]).amin()
        hi = torch.stack([b for _, b in bounds]).amax()
        if k in raw:
            mean, std = lo.new_zeros(()), lo.new_ones(())
        elif k in spatial:
            if k in first.signature.get("point_dimensions", {}):
                raise ValueError(f"{k}: fixed-site statistics require a shared layout")
            # A fixed pattern common to every map supplies no inter-case variance.
            mass = None
            if options.get("weighted"):
                mass = tensor_weights(*input_measure(first, spec, k)).flatten()
                mass = mass / mass.sum()
            shape = input_channel(first, k).shape
            vals = torch.stack([feature_values(compact_view(input_channel(s, k)), k, options).expand(shape).flatten()
                                for s, _ in training])
            if options.get("center_maps"):
                center, variance = _site_moments(vals)
                centers.append(center)
                mean = lo.new_zeros(())
            else:
                mean = vals.mean() if mass is None else vals.mean(0) @ mass
                variance = vals.var(0, correction=0)
            std = (variance.mean() if mass is None else variance @ mass).sqrt()
            if not std > 0:
                raise ValueError(f"omit invariant map {k} from the selected features")
        elif k in scalar_sites:
            values = feature_values(torch.stack([a for a, _ in bounds]), k, options)
            peak = lo.new_ones(()) if k in options.get("log_features", ()) else values.abs().max()
            mean, variance = _site_moments(values)
            if k == options.get("affine_input") and not variance > 0:
                raise ValueError("affine_input must vary across training cases")
            std = _transform_scale(variance.sqrt(), peak)
        else:
            rows = _input_rows(training, spec, k, options)
            fitted = _moments(rows, log=k in options.get("log_features", ()))
            if fitted is None:
                raise ValueError(f"{k}: no training input values")
            mean, std, peak = fitted
            std = _transform_scale(std, peak)
        columns.append(torch.stack([mean, std, lo, hi]))
    result = dict(zip(["in_mean", "in_std", "low", "high"], torch.stack(columns, dim=1)))
    for key in options.get("point_frames", {}):
        rows = [s.map_axes[key] for s, _ in training]
        low = torch.stack([r["points"].amin(0) for r in rows]).amin(0)
        high = torch.stack([r["points"].amax(0) for r in rows]).amax(0)
        result[f"points/{key}"] = torch.stack([low, high])
        if "weight_unit" in rows[0]:
            totals = torch.stack([r["weights"].sum() for r in rows])
            result[f"weights/{key}"] = torch.stack([totals.min(), totals.max()])
    if centers:
        result["map_center"] = torch.cat(centers)
    result["offset"] = torch.tensor([0. if k in zero_origin else mean
                                     for k, (mean, _) in physical.items()], dtype=torch.float64)
    result["scale"] = torch.tensor([scale for _, scale in physical.values()], dtype=torch.float64)
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite training transform; check units and input magnitudes")
    return result


def restore_mapping(stats, saved, options):
    """Keep the new training ranges. Only the transformations used by the predictor move."""
    if ("fit_scale" in saved) != ("fit_scale" in stats):
        raise ValueError("initialize_from: inconsistent saved output transform")
    # A model buffer can share storage with the output scale before its state is restored.
    labels = {k: stats[k].clone() for k in ("scale", "fit_scale") if k in stats}
    for key in ("in_mean", "in_std", "offset", *labels):
        raw = saved.get(key)
        if not isinstance(raw, list) or any(type(v) not in (int, float) for v in raw):
            raise ValueError(f"initialize_from: invalid saved {key}")
        value = torch.tensor(raw, dtype=torch.float64)
        if (value.shape != stats[key].shape or not torch.isfinite(value).all()
                or (key in ("in_std", "scale", "fit_scale") and (value <= 0).any())):
            raise ValueError(f"initialize_from: invalid saved {key}")
        stats[key] = value
    for name in options.get("unscaled", ()):
        i = options["features"].index(name)
        if stats["in_mean"][i] != 0 or stats["in_std"][i] != 1:
            raise ValueError(f"initialize_from: saved transform conflicts with unscaled feature {name}")
    return labels


def range_flags(sample, stats, *, history=False, options=None, spec=None):
    """Compare physical values with their training endpoints, including a strict zero."""
    def outside(z, limits):
        lo, hi = limits
        return (z.amin(0) < lo - lo.abs() * 1e-10).any() or (z.amax(0) > hi + hi.abs() * 1e-10).any()

    bad = []
    for i, k in enumerate(input_names(sample)):
        values = input_channel(sample, k, options)
        if not len(values):
            continue
        z = compact_view(values if history else values[sample.requested])
        if outside(z.reshape(-1), (stats["low"][i], stats["high"][i])):
            bad.append(k)
    for key in (options or {}).get("point_frames", {}):
        if spec is None:
            raise ValueError("point range checks require map grid definitions")
        group = next(g for g in spec["map_grids"].values() if key in g.get("maps", ()))
        layout = sample.map_axes[key]
        if outside(layout["points"], stats[f"points/{key}"]):
            bad.append(group["points"])
        if "weight_unit" in layout and outside(layout["weights"].sum().reshape(1), stats[f"weights/{key}"]):
            bad.append(group["weights"])
    return bad


def standardized_channel(sample, stats, options, index, key, *, vector=False):
    v = input_channel(sample, key, options)
    if vector:
        v = v[(slice(None), *(slice(1) for _ in sample.axes))]
    return standardize(v, stats, options, index, key, sample.id)


def standardize(v, stats, options, index, key, case, *, center=None):
    a = feature_values(compact_view(v), key, options, case)
    if center is None:
        center = stats["in_mean"][index]
    return ((a - center) / stats["in_std"][index]).expand(v.shape)


def transform_training(pairs, options, targets, stats, spec, *, fit_basis):
    """Fit the decoder once. Separate supervision from labels used to construct a basis."""
    residual = options.get("residual_from", {})
    if not (options.get("log_targets") or options.get("asinh_targets") or residual):
        return pairs, pairs
    scale = stats["scale"].clone()
    # A volume decoder samples a physical trace. Its original basis labels stay physical.
    trace = "volume_grid" in options
    space = options.get("loss_space")
    transformed = space == "transformed" or (space is None and not trace)
    convert = transformed or (fit_basis and not trace)
    buffer = CaseBuffer()
    converted = [(s, buffer.overlay(y)) for s, y in pairs] if convert else pairs
    for i, key in enumerate(targets):
        log = key in options.get("log_targets", ())
        if not log and key not in options.get("asinh_targets", ()) and key not in residual:
            continue
        rows = _target_rows(converted, spec, key, options=options, scale=scale[i], convert=convert)
        fitted = _moments(rows, log=log)
        if fitted is None:
            if key in residual:
                raise ValueError(f"residual_from.{key} needs observed training values on the output grid")
            raise ValueError(f"{key}: a target transform needs observed training values")
        mean, std, peak = fitted
        stats["offset"][i], scale[i] = mean, _transform_scale(std, peak)
    stats["fit_scale"] = scale
    return (converted if transformed else pairs), (pairs if trace else converted)


def fit_reference(options, spec, shape, training, stats):
    """Learn the reference only on training frames. Keep it in double precision."""
    targets = spec["targets"]
    center = options["center_field"]
    reference = torch.zeros(shape, dtype=torch.float64)
    buffers = {"reference": reference}
    controls = None
    if isinstance(center, list):
        buffers["response"] = torch.ones_like(reference)
        buffers["trend"] = reference.new_zeros(len(targets), len(center))
        if training is not None:
            indices = [options["features"].index(key) for key in center]
            controls = [torch.cat([
                standardized_channel(s, stats, options, j, key, vector=True)
                for j, key in zip(indices, center)
            ], 1).flatten(1) for s, _ in training]
    if training is None:
        return buffers
    scale = stats.setdefault("fit_scale", stats["scale"].clone())
    for i, name in enumerate(targets):
        rows = [(s, y[name]) for s, y in training if name in y]
        values = torch.cat([v for _, v in rows])
        # Context frames and missing labels have no mass.
        weight = torch.isfinite(values).to(values)
        for (s, _), w in zip(rows, weight.split([len(v) for _, v in rows])):
            w.mul_(_grid_measure(s, spec))
            total = w.sum()
            if total > 0:
                w.div_(total)
        count = weight.sum(0)
        mean = (values * weight).nansum(0) / count
        deviation = (((values - mean).square() * weight).nansum() / weight.sum()).sqrt()
        if deviation > 1e-12 * scale[i]:
            scale[i] = deviation
        reference[i] = torch.where(mean.isnan(), 0, (mean - stats["offset"][i]) / scale[i])
        if controls is not None:
            # Fit a scalar response to each frame's projection onto
            # the spatial variation pattern. Keep the loss in the
            # original channel scale; no division by small local SDs.
            delta = (values - mean) / scale[i]
            sd = ((delta.square() * weight).nansum(0) / count).sqrt()
            buffers["response"][i] = torch.where(sd > 1e-12, sd, 1.)
            response = buffers["response"][i]
            spatial = tuple(range(1, delta.ndim))
            mass = (weight * response.square()).sum(spatial)
            valid = mass > 0
            amp = (delta * response * weight).nansum(spatial)[valid] / mass[valid]
            inputs = torch.cat([x for x, (_, y) in zip(controls, training) if name in y])[valid]
            # Weighted least squares over observed positions and requested times.
            root = mass[valid].sqrt()
            inputs, amp = inputs * root[:, None], amp * root
            # Ignore directions the network input precision cannot resolve.
            dtype = torch.float32 if options.get("precision") == "float32" else values.dtype
            buffers["trend"][i] = torch.linalg.pinv(inputs, rtol=torch.finfo(dtype).eps**.5) @ amp
    return buffers


def _affine(fields, stats):
    shape = (-1, *(1,) * (fields.ndim - 2))
    return stats["offset"].reshape(shape), stats.get("fit_scale", stats["scale"]).reshape(shape)


def normalize_fields(fields: FieldBatch, stats) -> FieldBatch:
    offset, scale = _affine(fields, stats)
    return (fields - offset) / scale


def fit_fields(pred: FieldBatch, stats) -> FieldBatch:
    offset, scale = _affine(pred, stats)
    return pred * scale + offset


def physical_fields(restored: FieldBatch, targets, stats, options, *, raw=None) -> dict[str, Field]:
    if not torch.isfinite(restored).all():
        raise FloatingPointError("nonfinite physical prediction")
    result = dict(zip(targets, restored.unbind(1), strict=True))
    for i, key in enumerate(targets):
        if key in options.get("residual_from", {}):
            if raw is None:
                raise ValueError(f"residual_from.{key} requires the original input map")
            result[key] = result[key] + raw[options["residual_from"][key]].to(result[key])
        elif key in options.get("log_targets", ()):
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


def grid_predictions(native: torch.Tensor, targets, stats, options, fields=None, *, label_scale=None) -> FieldBatch:
    """Match the loss labels to native outputs, or to a physically sampled trace."""
    space = options.get("loss_space")
    if "volume_grid" in options:
        if space == "transformed":
            if fields is None:
                raise ValueError("transformed volume labels require a physical trace")
            scale = stats["scale"] if label_scale is None else label_scale
            return torch.stack([transform_target(fields[k], k, scale[i], options)
                                for i, k in enumerate(targets)], dim=1)
    elif space == "physical":
        if fields is None:  # Static batches skip the usual evaluation of physical fields.
            fields = physical_fields(native, targets, stats, options)
        return torch.stack([fields[k] for k in targets], dim=1)
    elif label_scale is not None and options.get("asinh_targets"):
        # Only asinh depends on the scale in which the new labels were encoded.
        if fields is None:
            fields = physical_fields(native, targets, stats, options)
        return torch.stack([transform_target(fields[k], k, label_scale[i], options)
                            if k in options["asinh_targets"] else native[:, i]
                            for i, k in enumerate(targets)], dim=1)
    return native


def support_mask(sample, spec):
    if sample.signature["timed"]:
        raise ValueError("fixed support requires steady cases")
    return torch.stack([
        sample.domains[k][0] if k in sample.domains else torch.ones(sample.shape[1:], dtype=torch.bool)
        for k in spec["targets"]
    ])


def support_weights(area, support):
    """Normalize the active measure separately for each field in a joint basis."""
    return torch.cat([area[m] / area[m].sum() for m in support]) / len(support)


def fixed_support(options, data, spec):
    sample = data["train"][0][0]
    support = support_mask(sample, spec)
    options["spatial"] = [k for k in options["features"] if k not in sample.signature["conditions"]]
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
