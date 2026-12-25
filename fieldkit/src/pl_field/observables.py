"""Physical observations of stored or external fields, independent of decision limits."""

import math

import torch

from .data import check_keys
from .grid import gradient, space_weights, widths

OBSERVATION_KEYS = {
    "field",
    "spatial",
    "time",
    "interval",
    "mask",
    "section",
    "derivative",
}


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
    targets = spec["targets"]
    for name in names:
        if name not in targets:
            raise ValueError(f"unknown field {name}")
    unit = targets[names[0]] if len(names) == 1 else "*".join(f"({targets[k]})" for k in names)
    spatial = rule["spatial"]
    if spatial not in {
        "mean",
        "rms",
        "min",
        "max",
        "max_abs",
        "cv",
        "integral",
        "profile",
    }:
        raise ValueError("unknown spatial reduction")
    mode = rule.get("time", "all")
    if mode not in {"all", "final", "max", "min", "mean", "integral"}:
        raise ValueError("unknown time reduction")
    if spatial == "profile" and ("section" not in rule or mode not in ("all", "final")):
        raise ValueError("profile requires a section and time=all or final")
    if "derivative" in rule:
        if rule["derivative"] not in ("dx", "dy", "-dx", "-dy"):
            raise ValueError("choose dx, dy, -dx or -dy")
        unit = f"({unit})/m"
    if "section" in rule:
        section = rule["section"]
        check_keys(section, {"axis", "at", "span", "normal"}, "section")
        if section.get("axis") not in ("x", "y") or type(section.get("at")) not in (
            int,
            float,
        ):
            raise ValueError("section requires axis=x/y and numeric at [m]")
        if "normal" in section and (section["normal"] not in (-1, 1) or spatial != "integral"):
            raise ValueError("normal must be +1 or -1 for a section integral")
    if spatial == "cv":
        unit = "1"
    if spatial == "integral":
        d = 2 + (spec.get("measure") == "axisymmetric") - ("section" in rule)
        unit = f"({unit})*m" + (str(d) if d > 1 else "")
    if mode == "integral":
        unit = f"({unit})*s"
    return names, unit


def observation_unit(spec, rule):
    return _definition(spec, rule)[1]


def _slice(z, valid, sample, section, spec, how):
    """Interpolate across a cut, using both sides only if the cut is off-node."""
    vertical = section["axis"] == "x"
    across, along = (sample.x, sample.y) if vertical else (sample.y, sample.x)
    dim = 2 if vertical else 1
    at = section["at"]
    if not across[0] <= at <= across[-1]:
        raise ValueError("section outside grid")
    j = int(torch.searchsorted(across, across.new_tensor(at)))
    part = z.select(dim, j)
    mask = valid.select(dim, j)
    if across[j] != at:
        frac = (at - across[j - 1]) / (across[j] - across[j - 1])
        part = torch.lerp(z.select(dim, j - 1), part, frac)
        mask = mask & valid.select(dim, j - 1)
    faces = spec["grid"].get("y_edges" if vertical else "x_edges")
    bounds = along if faces is None else faces
    lo, hi = section.get("span", (bounds[0], bounds[-1]))
    if not bounds[0] <= lo < hi <= bounds[-1]:
        raise ValueError("span outside grid or empty")
    if how in ("profile", "max", "max_abs", "min"):
        return part, mask & (along >= lo) & (along <= hi), torch.ones_like(along), along
    radial = spec.get("measure") == "axisymmetric"
    w = widths(along, faces, radial=radial and not vertical, span=section.get("span"))
    if radial and vertical:
        w = w * (2 * torch.pi * at)
    if not w.sum() > 0:
        raise ValueError("zero section measure")
    return part * section.get("normal", 1), mask & (w > 0), w, along


def _reduce(z, w, mode):
    if mode in ("max", "min", "max_abs"):
        v = z.abs() if mode == "max_abs" else z
        i = v.argmin() if mode == "min" else v.argmax()
        return float(v[i]), int(i)
    if mode == "integral":
        return float((w * z).sum()), None
    w = w / w.sum()
    mean = (w * z).sum()
    if mode == "rms":
        mean = (w * z.square()).sum().sqrt()
    elif mode == "cv":
        if mean.abs() <= z.abs().max() * 1e-12:
            return None, None
        mean = (w * (z - mean).square()).sum().sqrt() / mean.abs()
    return float(mean), None


def observe(spec, s, fields, rule):
    """Scalar series, profiles and one-sided bounds. No thresholds or model access."""
    names, unit = _definition(spec, rule)
    mode = rule.get("time", "all")
    how = rule["spatial"]
    for name in names:
        if name not in fields:
            raise ValueError(f"missing field {name}")
    z = fields[names[0]]

    def support(k):
        if k not in s.raw:
            raise ValueError(f"mask not available: {k}")
        mask = s.raw[k]
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError(f"not a binary mask: {k}")
        return mask.bool()

    valid = torch.ones_like(z, dtype=torch.bool)
    masks = spec.get("masks", {})
    for name in names:
        if name in masks:
            valid &= support(masks[name])
    # Multiply on the original grid before differentiation or interpolation.
    # A missing factor stays missing even when another factor is zero.
    for name in names[1:]:
        z = z * fields[name]
        if (valid & torch.isinf(z)).any():
            raise ValueError("nonfinite field product")
    if "derivative" in rule:
        diff = rule["derivative"]
        dim, axis = (2, s.x) if diff.endswith("x") else (1, s.y)
        z = gradient(z.masked_fill(~valid, float("nan")), axis, dim)
        if diff.startswith("-"):
            z = -z
    if "mask" in rule:
        valid = valid & support(rule["mask"])
    section = rule.get("section")
    if section:
        z, valid, weights, along = _slice(z, valid, s, section, spec, how)
    else:
        weights = space_weights(spec, s.x, s.y)
    left, right = rule.get("interval", [s.t[0], s.t[-1]])
    if not s.t[0] <= left <= right <= s.t[-1]:
        raise ValueError("interval outside trajectory")
    frames = torch.where((s.t >= left) & (s.t <= right))[0]
    if not len(frames):
        raise ValueError("no samples within interval")
    if mode == "final":
        frames = frames[-1:]
    times = s.t[frames]
    if mode == "integral" and (len(times) < 2 or times[0] != left or times[-1] != right):
        raise ValueError("time integral requires at least two samples and sampled endpoints")
    values, missing = [], []
    spatial_bound = "upper" if how == "min" else "lower"
    for i in frames:
        loc = {"time": float(s.t[i])}
        use = valid[i]
        ok = use & torch.isfinite(z[i])
        loc.update(count=int(ok.sum()), expected=int(use.sum()))
        complete = bool(ok.any()) and torch.equal(ok, use)
        if not complete:
            missing.append(loc["time"])
        if how == "profile":
            values.append(
                {
                    **loc,
                    "position": along[use].tolist(),
                    "value": [float(v) if torch.isfinite(v) else None for v in z[i][use]],
                }
            )
            continue
        if not ok.any() or not complete and how not in ("max", "max_abs", "min"):
            continue
        value, index = _reduce(z[i][ok], weights[ok], how)
        if value is None:  # undefined CV at this frame only
            missing.append(loc["time"])
            continue
        if not math.isfinite(value):
            raise ValueError("nonfinite spatial statistic")
        if index is not None:
            pos = ok.nonzero()[index]
            if section:
                across = section["axis"]
                loc[across] = section["at"]
                loc["y" if across == "x" else "x"] = float(along[pos[0]])
            else:
                loc.update(x=float(s.x[pos[1]]), y=float(s.y[pos[0]]))
        if not complete:
            loc["bound"] = spatial_bound
        values.append(dict(loc, value=value))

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
            v = times.new_tensor([p["value"] for p in values])
            value = (w * v).sum()
            if mode == "mean":
                value = value / w.sum()
            if not torch.isfinite(value):
                raise ValueError("nonfinite temporal statistic")
            point = {"value": float(value), "sample_span": [float(times[0]), float(times[-1])]}
            if missing:  # positive quadrature weights preserve spatial extrema bounds
                point["bound"] = spatial_bound
            values = [point]
    return dict(unit=unit, values=values, complete=not missing, incomplete_times=missing)
