"""Physical design criteria. All times and loads are checked before ranking."""

import math

import torch

from .data import check_keys, space_weights, widths


def validate_criteria(spec, plan):
    criteria = plan["objectives"]
    if not criteria:
        raise ValueError("specify design objectives")
    for kind in ["objectives", "constraints"]:
        for rule in plan.get(kind, []):
            keys = {"field", "unit", "spatial", "time", "interval", "mask"}
            if kind == "constraints":
                check_keys(rule, keys | {"upper", "lower"}, kind)
                if ("upper" in rule) == ("lower" in rule):
                    raise ValueError("each constraint needs one upper or lower bound")
                bound = rule.get("upper", rule.get("lower"))
                if type(bound) not in (int, float):
                    raise ValueError("numeric bound required")
            else:
                check_keys(rule, keys | {"goal", "target", "scale", "weight"}, kind)
                if rule.get("goal") not in {"min", "max", "target"}:
                    raise ValueError("objective goal: min/max/target")
                if (rule["goal"] == "target") != ("target" in rule):
                    raise ValueError("set target only for goal=target")
                if rule.get("weight", 1) < 0 or rule.get("scale", 1) <= 0:
                    raise ValueError("need positive scale and nonnegative weights")
                if len(criteria) > 1 and "scale" not in rule:
                    raise ValueError("each objective needs a scale when combining objectives")
            if rule.get("spatial") not in {"mean", "max", "min", "max_abs", "rms", "cv"}:
                raise ValueError("specify spatial mean/max/min/max_abs/rms/cv")
            name = rule["field"]
            if name not in spec["targets"]:
                raise ValueError(f"unknown field {name}")
            unit = "1" if rule["spatial"] == "cv" else spec["targets"][name]
            if rule["unit"] != unit:
                raise ValueError(f"{name}: expected {unit}, got {rule['unit']}")
            if rule.get("time", "all") not in {"all", "final", "mean", "max", "min"}:
                raise ValueError("time: all/final/mean/max/min")
    if not sum(r.get("weight", 1) for r in criteria) > 0:
        raise ValueError("objective weights cannot all be zero")


def _series(spec, s, fields, rule, incomplete):
    name = rule["field"]
    data = fields[name]
    mask = torch.ones_like(data, dtype=torch.bool)
    for k in (spec.get("masks", {}).get(name), rule.get("mask")):
        if k is not None:
            a = s.raw[k]
            if not ((a == 0) | (a == 1)).all():
                raise ValueError(f"not a binary mask: {k}")
            mask &= a.bool()
    region = torch.ones_like(s.t, dtype=torch.bool)
    if "interval" in rule:
        left, right = rule["interval"]
        if left < s.t[0] or right > s.t[-1] or left > right:
            raise ValueError("interval outside trajectory")
        region = (s.t >= left) & (s.t <= right)
    if not region.any():
        raise ValueError("no samples within interval")
    if rule.get("time") == "final":
        last = torch.where(region)[0][-1]
        region[:last] = False
    area = space_weights(spec, s.x, s.y)
    values = []
    locations = []
    mode = rule["spatial"]
    for frame in torch.where(region)[0]:
        m = mask[frame]
        z = data[frame][m]
        if not len(z) or not torch.isfinite(z).all():
            reason = f"{name}: incomplete spatial support at {float(s.t[frame])} s"
            if rule.get("time", "all") != "all":
                raise ValueError(reason)
            incomplete.append(reason)
            if not len(z) or not (
                (mode in ("max", "max_abs") and "upper" in rule)
                or (mode == "min" and "lower" in rule)
            ):
                continue
            m = m & torch.isfinite(data[frame])
            z = data[frame][m]
            if not len(z):
                continue
        w = area[m] / area[m].sum()
        avg = (w * z).sum()
        loc = {"time": float(s.t[frame])}
        if mode in ("max", "min", "max_abs"):
            if mode == "max_abs":
                z = z.abs()
            i = z.argmin() if mode == "min" else z.argmax()
            iy, ix = torch.nonzero(m)[i]
            loc.update(x=float(s.x[ix]), y=float(s.y[iy]))
            value = z[i]
        elif mode == "rms":
            value = (z.square() * w).sum().sqrt()
        elif mode == "cv":
            if avg.abs() <= z.abs().max() * 1e-12:
                raise ValueError("coefficient of variation has near-zero denominator")
            value = (((z - avg).square() * w).sum()).sqrt() / avg.abs()
        else:
            value = avg
        values.append(value)
        locations.append(loc)
    if not values:
        raise ValueError(f"{name}: no complete samples")
    vals = torch.stack(values)
    mode = rule.get("time", "all")
    if mode == "mean":
        w = widths(s.t[region])
        return [
            (
                (vals * w).sum().item() / w.sum().item(),
                {"sample_span": [locations[0]["time"], locations[-1]["time"]]},
            )
        ]
    if mode != "all":
        i = -1 if mode == "final" else int(vals.argmax() if mode == "max" else vals.argmin())
        return [(float(vals[i]), locations[i])]
    return list(zip(vals.tolist(), locations))


def _objective_loss(rule, v):
    if rule["goal"] == "target":
        return abs(v - rule["target"])
    return -v if rule["goal"] == "max" else v


def assess(plan, spec, loads):
    """loads are pairs of a physical input sample and predicted or reference fields."""
    reasons = {}
    margins = {}
    worst = {}
    objectives = []
    for kind in ("constraints", "objectives"):
        for index, rule in enumerate(plan.get(kind, [])):
            key = f"{kind}.{index}"
            samples = []
            for s, fields in loads:
                try:
                    incomplete = []
                    series = _series(spec, s, fields, rule, incomplete)
                    if incomplete:
                        reasons[f"{key}/{s.id}"] = " | ".join(incomplete)
                    if not all(math.isfinite(v) for v, _ in series):
                        raise ValueError("nonfinite statistic")
                    samples.extend((v, dict(loc, case=s.id)) for v, loc in series)
                except (ValueError, KeyError) as exc:
                    reasons[f"{key}/{s.id}"] = str(exc)
            if not samples:
                continue
            if kind == "constraints":
                high = "upper" in rule
                v, where = (max if high else min)(samples, key=lambda pair: pair[0])
                margins[key] = rule["upper"] - v if high else v - rule["lower"]
            else:
                v, where = max(samples, key=lambda pair: _objective_loss(rule, pair[0]))
                objectives.append(_objective_loss(rule, v) / rule.get("scale", 1.0))
            worst[key] = dict(where, value=v, unit=rule["unit"])
    violation = any(m < 0 for m in margins.values())
    if reasons:
        return dict(
            status="infeasible" if violation else "unassessed",
            score=None,
            objectives=[],
            margins=margins,
            worst=worst,
            reasons=reasons,
        )
    score = sum(v * r.get("weight", 1.0) for v, r in zip(objectives, plan["objectives"]))
    return dict(
        status="infeasible" if violation else "feasible",
        score=score,
        objectives=objectives,
        margins=margins,
        worst=worst,
    )


def tied(x, y):
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)


def ranking(candidates):
    valid = [r for r in candidates if r["status"] == "feasible"]

    def dominates(a, b):
        pairs = list(zip(a["objectives"], b["objectives"]))
        return all(x <= y or tied(x, y) for x, y in pairs) and any(
            x < y and not tied(x, y) for x, y in pairs
        )

    front = [r["id"] for r in valid if not any(dominates(s, r) for s in valid)]
    if not valid:
        return None, front
    low = min(r["score"] for r in valid)
    return next(r["id"] for r in valid if tied(r["score"], low)), front
