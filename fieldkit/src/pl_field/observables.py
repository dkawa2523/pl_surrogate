"""Physical observations of stored or external fields, independent of decision limits."""

import math

import torch

from .data import (
    binary_mask, check_keys, check_mask_unit, field_sample, point_layout, require_names, spec_from, truth_fields, vector,
)
from .grid import (
    bracket, gradient, interpolate, line_samples, section_grid, snap_node, space_weights, tensor_weights, widths,
)
from .units import measure_unit

OBSERVATION_KEYS = {
    "field",
    "unit",
    "spatial",
    "time",
    "interval",
    "mask",
    "section",
    "points",
    "weights",
    "times",
    "derivative",
}
_SAMPLE_REDUCTIONS = {"profile", "max", "max_abs", "min"}


def _nodal_line(spec, rule):
    section = rule.get("section")
    return (isinstance(section, dict) and "v" not in section
            and rule.get("spatial") not in _SAMPLE_REDUCTIONS
            and "x_edges" not in spec["grid"] and spec.get("measure") != "axisymmetric")


def with_quadrature(spec, rule, *, legacy=False):
    """Keep saved selection and design rules tied to the integration they used."""
    if not _nodal_line(spec, rule) or "quadrature" in rule["section"]:
        return rule
    return dict(rule, section=dict(rule["section"], quadrature="sampled" if legacy else "continuous"))


def field_names(rule):
    """Target fields required at the same position and time for one observation."""
    field = rule.get("field")
    if isinstance(field, str):
        return [field]
    check_keys(field, {"product"}, "field")
    names = field.get("product")
    if not isinstance(names, list) or len(names) < 2 or not all(isinstance(k, str) for k in names):
        raise ValueError("field product requires at least two target names")
    return names


def _definition(spec, rule):
    names = field_names(rule)
    if "mask" in rule:
        check_mask_unit(spec, rule["mask"])
    units = []
    for name in names:
        if name not in spec["targets"]:
            raise ValueError(f"unknown field {name}")
        units.append(spec["targets"][name])
    spatial = rule.get("spatial")
    if spatial not in {
        "mean",
        "rms",
        "min",
        "max",
        "max_abs",
        "std",
        "cv",
        "integral",
        "profile",
    }:
        raise ValueError("unknown spatial reduction")
    mode = rule.get("time", "all")
    if mode not in {"all", "final", "max", "min", "mean", "integral"}:
        raise ValueError("unknown time reduction")
    axes = [k for k in "xyz" if k in spec["grid"]]
    dimension = len(axes)
    local = []
    if "weights" in rule and "points" not in rule:
        raise ValueError("weights require explicit points")
    if "points" in rule:
        if "section" in rule or "x_edges" in spec["grid"]:
            raise ValueError("points require a nodal grid and no additional section")
        if spatial == "integral":
            raise ValueError("point weights alone cannot specify a physical integral")
        if spatial != "profile" and "weights" not in rule:
            raise ValueError("point aggregates require explicit weights")
    if "section" in rule:
        section = rule["section"]
        if isinstance(section, dict) and "axis" in section:
            check_keys(section, {"axis", "at", "span", "normal", "quadrature"}, "section")
            if (section["axis"] not in axes or type(section.get("at")) not in (int, float)
                    or not math.isfinite(section["at"]) or dimension != 2):
                raise ValueError("axis/at requires a 2D grid and numeric at [m]")
            dimension -= 1
        else:
            check_keys(section, {"origin", "basis", "u", "v", "unit", "normal", "quadrature"}, "section")
            local = [k for k in "uv" if k in section]
            dimension = len(local)
            if ("u" not in local or dimension > len(axes)
                    or spec.get("measure") == "axisymmetric" or "x_edges" in spec["grid"]):
                raise ValueError("line/plane requires compatible Cartesian nodal axes")
            if section.get("unit", "m") != "m":
                raise ValueError("section coordinates require length unit m")
        if "quadrature" in section and (not _nodal_line(spec, rule)
                or section["quadrature"] not in ("continuous", "sampled")):
            raise ValueError("quadrature requires continuous or sampled on a Cartesian nodal line aggregate")
        if "normal" in section and (type(section["normal"]) not in (int, float)
                or section["normal"] not in (-1, 1) or spatial != "integral"
                or dimension != len(axes) - 1):
            raise ValueError("normal must be +1 or -1 for a codimension-one section integral")
    if spatial == "profile" and (("section" not in rule and "points" not in rule and dimension != 1)
                                 or mode not in ("all", "final")):
        raise ValueError("profile requires points, a section or a 1D field and time=all or final")
    if "derivative" in rule and rule["derivative"] not in [
        sign + "d" + k for sign in ("", "-") for k in axes + local
    ]:
        raise ValueError("derivative requires a source axis or a section tangent")

    if spatial == "cv":
        unit = "1"
    elif None in units:
        unit = None
    else:
        unit = units[0] if len(units) == 1 else "*".join(f"({u})" for u in units)
        if "derivative" in rule:
            unit = f"({unit})/m"
        if spatial == "integral":
            d = dimension + (spec.get("measure") == "axisymmetric")
            unit = f"({unit})*{measure_unit(d)}"
    if mode == "integral" and unit is not None:
        unit = f"({unit})*s"
    if "unit" in rule and rule["unit"] != unit:
        if unit is None:
            raise ValueError(f"{rule['field']}: declare source units in targets before checking unit")
        raise ValueError(f"{rule['field']}: expected {unit}, got {rule['unit']}")
    return names, unit


def observation_unit(spec, rule):
    return _definition(spec, rule)[1]


def _named_rules(rules, *, selection=False):
    if not isinstance(rules, dict):
        raise ValueError("observations must map names to rules")
    keys = OBSERVATION_KEYS | {"max_abs"} if selection else OBSERVATION_KEYS
    for name, rule in rules.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("observation name cannot be empty")
        check_keys(rule, keys, f"observation {name}")
        yield name, rule


def observation_masks(rules, *, selection=False):
    return {r["mask"] for _, r in _named_rules(rules, selection=selection) if "mask" in r}


def check_observations(spec, rules, *, selection=False):
    """Only scalar observations have a pointwise error or an acceptance limit."""
    for name, rule in _named_rules(rules, selection=selection):
        observation_unit(spec, rule)
        if rule["spatial"] == "profile":
            raise ValueError("observation errors need named scalar observations")
        if selection:
            limit = rule.get("max_abs")
            if type(limit) not in (int, float) or not 0 <= limit < math.inf:
                raise ValueError(f"{name}: specify a finite nonnegative max_abs")


def _locations(rule, axes):
    """Resolve an affine section or an ordered list of observation points in metres."""
    if "points" not in rule:
        section = rule["section"]
        if "axis" in section:
            fixed = section["axis"]
            along = axes["y" if fixed == "x" else "x"]
            span = along[[0, -1]]
            if "span" in section:
                span = vector(section["span"], "span", 2).to(along)
                if len(span) != 2:
                    raise ValueError("span needs two endpoints")
            origin = [section["at"] if k == fixed else 0 for k in axes]
            basis = [[int(k != fixed) for k in axes]]
            return section_grid(origin, basis, [span], axes)
        local = [vector(section[k], k, 2).to(axes["x"].device) for k in "uv" if k in section]
        return section_grid(section.get("origin"), section.get("basis"), local, axes)
    layout = point_layout(rule, device=axes["x"].device)
    p = layout["points"]
    if p.shape[1] != len(axes):
        raise ValueError("points require one coordinate per source axis, in x,y,z order")
    w = layout["weights"] if "weights" in layout else p.new_ones(len(p))
    return p, w, ()


def _times(sample, rule):
    t = sample.t[sample.requested]
    if "times" not in rule:
        return t
    if not sample.signature["timed"]:
        raise ValueError("observation times require a timed field")
    q = vector(rule["times"], "observation times").to(t)
    if q[0] < t[0] or q[-1] > t[-1]:
        raise ValueError("observation times outside requested field times")
    return q


def _time_support(sample, rule):
    """Resolve the observation clock and its source frames relative to the requested trajectory."""
    clock = _times(sample, rule)
    left, right = rule.get("interval", [clock[0], clock[-1]])
    if not clock[0] <= left <= right <= clock[-1]:
        raise ValueError("interval outside trajectory")
    frames = torch.where((clock >= left) & (clock <= right))[0]
    if not len(frames):
        raise ValueError("no samples within interval")
    if rule.get("time") == "final":
        frames = frames[-1:]
    if rule.get("time") == "integral" and (
            len(frames) < 2 or clock[frames[0]] != left or clock[frames[-1]] != right):
        raise ValueError("time integral requires at least two samples and sampled endpoints")
    times = clock[frames]
    if "times" not in rule:
        return times, frames, None
    lo, hi, fraction = bracket(sample.t[sample.requested], times)
    # Several observations may share a source frame. Sample each one only once.
    support, pairs = torch.unique(torch.stack((lo, hi)), return_inverse=True)
    return times, support, (pairs[0], pairs[1], fraction)


def observation_frames(sample, rule):
    """Indices in the requested trajectory supporting this observation before reduction."""
    _, support, _ = _time_support(sample, rule)
    return set(support.tolist())


def check_teachers(spec):
    """Resolve the common scoring quantities before building any candidate."""
    units = dict(spec["targets"])
    for name, rule in _named_rules(spec.get("teachers", {})):
        require_names([name], "teacher")
        if name in spec["targets"]:
            raise ValueError(f"teacher {name}: use a name distinct from the field")
        check_keys(rule, {"field", "unit", "spatial", "section", "time", "points", "weights", "times"},
                   f"teacher {name}")
        if (not isinstance(rule.get("field"), str) or rule.get("spatial") != "profile"
                or rule.get("time", "all") != "all"
                or not ("points" in rule or isinstance(rule.get("section"), dict) and "u" in rule["section"])):
            raise ValueError(f"teacher {name}: specify a field profile on points or an affine section")
        units[name] = observation_unit(spec, rule)
        units.pop(rule["field"], None)
        axes = {k: vector(spec["grid"][k], k, 2) for k in "xyz" if k in spec["grid"]}
        positions, _, _ = _locations(rule, axes)
        for axis, q in zip(axes.values(), positions.unbind(-1)):
            bracket(axis, q)
    return units


def profile_labels(spec, s, truth, names):
    """Replace each submitted source field with its requested profiles, preferring direct measurements."""
    if not names:
        return truth
    labels = dict(truth)
    for name in names:
        field = spec["teachers"][name]["field"]
        if field in truth:
            if name not in truth:
                labels[name] = teacher_values(spec, s, truth, name)[0]
            labels.pop(field, None)
    return labels


def teacher_labels(spec, s, truth, *, assessment):
    """Train on what was supplied. Score each declared profile once, in physical units."""
    teachers = spec.get("teachers", {})
    for name, rule in teachers.items():
        if name not in truth:
            continue
        field = rule["field"]
        if field in truth:
            raise ValueError(f"{s.id}: do not count {name} and its source field twice")
        _times(s, rule)
        if field in s.domains:
            domain = s.domains[field]
            probe, *_ = teacher_values(spec, s, {field: domain.double()}, name)
            if not torch.isfinite(probe[torch.isfinite(truth[name])]).all():
                raise ValueError(f"{s.id}: {name} outside physical domain")
    if not assessment:
        return truth
    labels = profile_labels(spec, s, truth, teachers)
    for name in teachers:
        if name not in labels or not torch.isfinite(labels[name]).any():
            raise ValueError(f"{s.id}: missing reference for {name}")
    return labels


def teacher_measure(sample, rule):
    """Fit statistics at measured locations and times without predicting a field."""
    _, weights, _ = _locations(rule, sample.axes)
    return tensor_weights(weights, widths(_times(sample, rule)))


def teacher_values(spec, sample, fields, name):
    """The physical observation and its own quadrature, coordinates and clock."""
    rule = spec["teachers"][name]
    values, _, weights, position, times = _sampled(spec, sample, fields, rule, [rule["field"]])
    return values, weights, position, times


def observe_fields(spec, sample, fields, rules):
    """Measure named scalars and profiles on a physical field, regardless of its origin."""
    results = {}
    for name, rule in _named_rules(rules):
        try:
            results[name] = observe(spec, sample, fields, rule)
        except ValueError as exc:
            raise ValueError(f"{sample.id}: observation {name}: {exc}") from exc
    return results


def _slice(z, selected, sample, section, spec, how):
    """Axis cut with clipped nodal, cell or annular weights."""
    vertical = section["axis"] == "x"
    across, along = (sample.x, sample.y) if vertical else (sample.y, sample.x)
    dim = 2 if vertical else 1
    at = across.new_tensor(section["at"])
    at = snap_node(across, at, at.abs())
    i, j, frac = bracket(across, at)
    part = z.select(dim, j)
    mask = torch.ones_like(part, dtype=torch.bool) if selected is None else selected.select(dim, j)
    if i != j:
        part = torch.lerp(z.select(dim, i), part, frac.to(z))
        if selected is not None:
            mask = mask & selected.select(dim, i)
    faces = spec["grid"].get("y_edges" if vertical else "x_edges")
    bounds = along if faces is None else faces
    lo, hi = section.get("span", (bounds[0], bounds[-1]))
    if not bounds[0] <= lo < hi <= bounds[-1]:
        raise ValueError("span outside grid or empty")
    if how in _SAMPLE_REDUCTIONS:
        return part, mask & (along >= lo) & (along <= hi), torch.ones_like(along), along
    radial = spec.get("measure") == "axisymmetric"
    w = widths(along, faces, radial=radial and not vertical, span=section.get("span"))
    if radial and vertical:
        w = w * (2 * torch.pi * at)
    if not w.sum() > 0:
        raise ValueError("zero section measure")
    return part * section.get("normal", 1), mask & (w > 0), w, along


def _spatial(spec, s, fields, rule, names, frames):
    """Differentiate in the source space or along the sampled section, never both."""
    fields = {k: fields[k][frames] for k in names}
    valid = torch.ones_like(fields[names[0]], dtype=torch.bool)
    for k in names:
        if k in s.domains:
            valid &= s.domains[k][frames]
    z = fields[names[0]]
    if len(names) > 1:
        # Avoid NaN * 0 in the backward pass, including missing product factors.
        known = valid.clone()
        for k in names:
            known &= torch.isfinite(fields[k])
        z = z[known]
        for k in names[1:]:
            z = z * fields[k][known]
            if not torch.isfinite(z).all():
                raise ValueError("nonfinite field product")
        z = z.new_full(valid.shape, torch.nan).masked_scatter(known, z)
    derivative = rule.get("derivative", "")
    key = derivative[-1:]
    if key in s.axes:
        z = gradient(z.masked_fill(~valid, torch.nan), s.axes[key], -1 - list(s.axes).index(key))
    if derivative.startswith("-"):
        z = -z
    if rule.get("mask") in s.map_axes:
        raise ValueError("observation masks must use the observed field grid")
    mask = binary_mask(s.raw, rule["mask"], spec, s.realized)[frames] if "mask" in rule else None
    section = rule.get("section")
    if "points" in rule or section:
        # Only the explicit selection narrows the requested section. A required
        # neighbour outside the physical domain leaves a gap in either syntax.
        if s.domains:
            z = z.masked_fill(~valid, torch.nan)
        continuous = section and section.get("quadrature") == "continuous"
        if section and "axis" in section and not continuous:
            return _slice(z, mask, s, section, spec, rule["spatial"])
        position, weights, arc = _locations(rule, s.axes)
        if continuous:
            z, selected, weights = line_samples(z, s.axes, position[[0, -1]], mask, tangent=key == "u")
        else:
            z, selected = interpolate(z, s.axes, position, mask)
            if key in ("u", "v"):
                i = "uv".index(key)
                z = gradient(z, arc[i], -1 - i)
        use = torch.ones_like(z, dtype=torch.bool) if selected is None else selected
        return z * (section or {}).get("normal", 1), use, weights, position
    if mask is not None:
        valid &= mask
    weights = space_weights(spec, *s.axes.values())
    return z, valid, weights, s.x if len(s.axes) == 1 else None


def _sampled(spec, sample, fields, rule, names):
    """Interpolate before reduction. Computational initial frames are not measurements."""
    t, support, interpolation = _time_support(sample, rule)
    frames = sample.requested
    if len(support) < len(sample.t[frames]):
        frames = support + (frames.start or 0)
    z, valid, area, pos = _spatial(spec, sample, fields, rule, names, frames)
    if interpolation is not None:
        i, j, fraction = interpolation
        if not torch.equal(valid[i], valid[j]):
            raise ValueError("cannot interpolate across a change in observation support")
        frac = fraction.reshape(-1, *(1,) * area.ndim).to(z)
        z, valid = torch.lerp(z[i], z[j], frac), valid[i]
    return z, valid, area, pos, t


def _reduce(z, w, mode):
    if mode in ("max", "min", "max_abs"):
        v = z.abs() if mode == "max_abs" else z
        i = v.argmin() if mode == "min" else v.argmax()
        return v[i], i
    if mode == "integral":
        return (w * z).sum(), None
    w = w / w.sum()
    if mode == "rms":
        return torch.linalg.vector_norm(w.sqrt() * z), None
    if mode in ("std", "cv"):
        # Remove the common offset before summing so a constant has zero spread.
        centered = z.to(w) - z[0]
        spread = torch.linalg.vector_norm(w.sqrt() * (centered - (w * centered).sum()))
        if mode == "std":
            return spread, None
        mean = (w * z).sum()
        if mean.abs() <= z.abs().max() * 1e-12:
            return None, None
        return spread / mean.abs(), None
    return (w * z).sum(), None


def _calculate(spec, s, fields, rule):
    """Keep the graph through spatial and temporal aggregation."""
    names, unit = _definition(spec, rule)
    rule = with_quadrature(spec, rule)
    for name in names:
        if name not in fields:
            raise ValueError(f"missing field {name}")
    mode = rule.get("time", "all")
    how = rule["spatial"]
    z, valid, weights, position, times = _sampled(spec, s, fields, rule, names)
    section = rule.get("section")
    embedded = "points" in rule or section and "axis" not in section and section.get("quadrature") != "continuous"
    measured = "points" not in rule and (embedded or how not in _SAMPLE_REDUCTIONS)
    masked = "mask" in rule or (not section and not embedded and any(k in s.domains for k in names))
    result = dict(unit=unit)
    if section and "quadrature" in section:
        result["quadrature"] = section["quadrature"]
    if embedded:
        result["shape"] = list(weights.shape)
        if "weights" in rule:
            result["weights"] = weights
        if how == "profile":
            result.update(position=position, position_unit="m")
    values, missing = [], []
    spatial_bound = "upper" if how == "min" else "lower"
    for i, time in enumerate(times):
        loc = {"time": time}
        use = valid[i]
        ok = use & torch.isfinite(z[i])
        loc.update(count=ok.sum(), expected=use.sum())
        present = bool(ok.any())
        complete = present and torch.equal(ok, use)
        if (measured or "points" in rule) and (masked or not complete):
            quantity = "weight" if "points" in rule else "measure"
            loc["selected_" + quantity] = weights[use].sum()
            if not complete:
                loc["covered_" + quantity] = weights[ok].sum()
        if not complete:
            missing.append(loc["time"])
        if how == "profile":
            if embedded:
                loc["value"] = z[i].masked_fill(~use, torch.nan)
            else:
                loc.update(position=position[use], value=z[i][use])
            values.append(loc)
            continue
        if not present or not complete and how not in _SAMPLE_REDUCTIONS:
            # Preserve the partial quadrature for inspection only. Never mix
            # it into the series used by decision limits or time reductions.
            if how == "integral" and mode in ("all", "final") and present:
                loc["partial_integral"], _ = _reduce(z[i][ok], weights[ok], how)
            result.setdefault("partial", []).append(loc)
            continue
        value, index = _reduce(z[i][ok], weights[ok], how)
        if value is None:  # undefined CV at this frame only
            missing.append(loc["time"])
            continue
        if not torch.isfinite(value):
            raise ValueError("nonfinite spatial statistic")
        if index is not None:
            pos = ok.nonzero()[index]
            if embedded:
                loc.update(zip(s.axes, position[tuple(pos)]))
            elif section:
                across = section["axis"]
                loc[across] = section["at"]
                loc["y" if across == "x" else "x"] = position[pos[0]]
            else:
                loc.update((k, axis[j]) for (k, axis), j in zip(s.axes.items(), pos.flip(0)))
        if not complete:
            loc["bound"] = spatial_bound
        values.append(dict(loc, value=value))

    if measured and (section or masked or missing):
        dimension = weights.ndim + (spec.get("measure") == "axisymmetric")
        result.update(measure_total=weights.sum(), measure_unit=measure_unit(dimension))
    if mode in ("max", "min"):
        reduce = max if mode == "max" else min
        # One sample can bound a maximum from below (minimum from above).
        # The opposite bound needs evidence at every requested time.
        points, values = values, []
        partial_bound = "lower" if mode == "max" else "upper"
        for bound in ("lower", "upper"):
            eligible = [p for p in points if p.get("bound", bound) == bound]
            if eligible and (bound == partial_bound or len(eligible) == len(times)):
                winner = reduce(eligible, key=lambda p: p["value"])
                values.append(dict(winner, bound=bound) if missing else winner)
                if not missing:
                    break
    if mode in ("mean", "integral"):
        if len(values) != len(times):
            values = []
        else:
            w = widths(times)
            v = torch.stack([p["value"] for p in values])
            value = (w * v).sum()
            if mode == "mean":
                value = value / w.sum()
            if not torch.isfinite(value):
                raise ValueError("nonfinite temporal statistic")
            point = {"value": value, "sample_span": [times[0], times[-1]]}
            if missing:  # positive quadrature weights preserve spatial extrema bounds
                point["bound"] = spatial_bound
            values = [point]
    result.update(values=values, complete=not missing, incomplete_times=missing)
    return result


def _report(value):
    """Convert to JSON only at the reporting boundary. Gaps keep their location."""
    if isinstance(value, torch.Tensor):
        return _report(value.detach().tolist())
    if isinstance(value, dict):
        return {key: _report(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_report(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def observe(spec, s, fields, rule):
    """Scalar series, profiles and one-sided bounds. No thresholds or model access."""
    return _report(_calculate(spec, s, fields, rule))


def observe_tensor(fields, rule, *, grid, targets, times=None, maps=None, masks=None, measure="cartesian"):
    """Observe physical tensors without detaching. The first output axis indexes frames.

    A spatial field may omit its leading time dimension when steady. Coordinates
    and masks are fixed. Incomplete observations cannot be used as training targets.
    """
    check_keys(rule, OBSERVATION_KEYS, "observation")
    spec = spec_from(dict(grid=grid, targets=targets, measure=measure, masks=masks or {}))
    # This API accepts maps only as explicit masks. binary_mask verifies the values.
    spec["units"] = dict.fromkeys(maps or {}, "1")
    names = field_names(rule)
    values = {}
    for k in names:
        value = fields.get(k)
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError(f"{k}: expected a floating field tensor")
        values[k] = value
    device = values[names[0]].device
    if any(v.device != device for v in values.values()):
        raise ValueError("field tensors must share a device")
    row = {"id": "tensor"}
    if times is not None:
        row["times"] = times
    sample = field_sample(spec, row, maps or {}, timed=times is not None,
                          device=device, external_fields=values)
    result = _calculate(spec, sample, truth_fields(sample, spec, values), rule)
    if not result["complete"]:
        raise ValueError("incomplete observation cannot be used as a tensor")
    points = result["values"]
    if "position" in points[0] and any(
        not torch.equal(p["position"], points[0]["position"]) for p in points[1:]
    ):
        raise ValueError("profile positions vary with time, use measure for individual frames")
    output = torch.stack([p["value"] for p in points])
    if not torch.isfinite(output).all():
        raise ValueError("observation tensor requires full coverage")
    return output
