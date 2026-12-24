"""Physical design criteria. All times and loads are checked before ranking."""

import math

from .data import check_keys
from .observables import OBSERVATION_KEYS, observation_unit, observe


def validate_criteria(spec, plan):
    criteria = plan["objectives"]
    if not criteria:
        raise ValueError("specify design objectives")
    for kind in ["objectives", "constraints"]:
        for rule in plan.get(kind, []):
            keys = OBSERVATION_KEYS | {"unit"}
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
                if "target" in rule and type(rule["target"]) not in (int, float):
                    raise ValueError("numeric target required")
                if rule.get("weight", 1) < 0 or rule.get("scale", 1) <= 0:
                    raise ValueError("need positive scale and nonnegative weights")
                if len(criteria) > 1 and "scale" not in rule:
                    raise ValueError("each objective needs a scale when combining objectives")
            if rule.get("spatial") == "profile":
                raise ValueError("a design criterion must be scalar")
            name = rule["field"]
            if name not in spec["targets"]:
                raise ValueError(f"unknown field {name}")
            unit = observation_unit(spec, rule)
            if rule["unit"] != unit:
                raise ValueError(f"{name}: expected {unit}, got {rule['unit']}")
    if not sum(r.get("weight", 1) for r in criteria) > 0:
        raise ValueError("objective weights cannot all be zero")


def _objective_loss(rule, v):
    if rule["goal"] == "target":
        return abs(v - rule["target"])
    return -v if rule["goal"] == "max" else v


def _worst(rule, samples):
    if "goal" in rule:
        return max(samples, key=lambda pair: _objective_loss(rule, pair[0]))
    return (max if "upper" in rule else min)(samples, key=lambda pair: pair[0])


def assess(plan, spec, loads):
    """loads are pairs of a physical input sample and predicted or reference fields."""
    reasons = {}
    margins = {}
    worst = {}
    objectives = []
    load_values = {s.id: {} for s, _ in loads}
    for kind in ("constraints", "objectives"):
        for index, rule in enumerate(plan.get(kind, [])):
            key = f"{kind}.{index}"
            samples = []
            for s, fields in loads:
                try:
                    observation = observe(spec, s, fields, rule)
                    if not observation["complete"]:
                        reasons[f"{key}/{s.id}"] = (
                            f"incomplete at times {observation['incomplete_times']}"
                        )
                    usable = []
                    for point in observation["values"]:
                        v = point["value"]
                        if not math.isfinite(v):
                            raise ValueError("nonfinite statistic")
                        bound = point.get("bound")
                        if bound and not (
                            bound == "lower"
                            and "upper" in rule
                            or bound == "upper"
                            and "lower" in rule
                        ):
                            continue
                        usable.append((v, dict(point, case=s.id)))
                    if usable:
                        v, loc = _worst(rule, usable)
                        load_values[s.id][key] = dict(loc, unit=rule["unit"])
                        if kind == "constraints":
                            mark = "margin" if observation["complete"] else "margin_upper_bound"
                            load_values[s.id][key][mark] = (
                                rule["upper"] - v if "upper" in rule else v - rule["lower"]
                            )
                        samples.append((v, loc))
                except (ValueError, KeyError) as exc:
                    reasons[f"{key}/{s.id}"] = str(exc)
            if not samples:
                continue
            v, where = _worst(rule, samples)
            if kind == "constraints":
                margin = rule["upper"] - v if "upper" in rule else v - rule["lower"]
                if any(k.startswith(key + "/") for k in reasons):
                    where["margin_upper_bound"] = margin
                if margin < 0 or "margin_upper_bound" not in where:
                    margins[key] = margin
            else:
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
            loads=load_values,
        )
    score = sum(v * r.get("weight", 1.0) for v, r in zip(objectives, plan["objectives"]))
    return dict(
        status="infeasible" if violation else "feasible",
        score=score,
        loads=load_values,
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
