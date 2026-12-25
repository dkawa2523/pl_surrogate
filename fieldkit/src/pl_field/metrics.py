"""Spatial and temporal quadrature. Invalid predictions never reduce error."""

import math
from collections import defaultdict

import torch

from .data import check_keys
from .grid import space_weights, widths
from .observables import OBSERVATION_KEYS, field_names, observation_unit, observe


def check_observations(spec, rules, *, selection=False):
    """Only scalar observations have a pointwise error or an acceptance limit."""
    if not isinstance(rules, dict):
        raise ValueError("observations must map names to rules")
    keys = OBSERVATION_KEYS | {"unit", "max_abs"} if selection else OBSERVATION_KEYS
    for name, rule in rules.items():
        check_keys(rule, keys, f"observation {name}")
        unit = observation_unit(spec, rule)
        if not name.strip() or rule["spatial"] == "profile":
            raise ValueError("observation errors need named scalar observations")
        if selection:
            limit = rule.get("max_abs")
            if rule.get("unit") != unit or type(limit) not in (int, float) or not 0 <= limit < math.inf:
                raise ValueError(f"{name}: specify unit {unit} and nonnegative max_abs")


def reference_observations(spec, sample, truth, rules):
    """Measure each validation reference once, before fitting any candidate."""
    references = {}
    for name, rule in rules.items():
        if all(k in truth for k in field_names(rule)):
            try:
                references[name] = observe(spec, sample, truth, rule)
            except ValueError as exc:
                raise ValueError(f"{sample.id}: observation {name}: {exc}") from exc
    return references


def observation_errors(spec, sample, fields, references, rules):
    """Measure both fields on the same support before comparing, never reduce a partial pair."""
    result = {}
    for name, rule in rules.items():
        pred = observe(spec, sample, fields, rule)
        error = None
        ref = references.get(name)
        if pred["complete"] and ref is not None and ref["complete"]:
            error = max(abs(p["value"] - r["value"])
                        for p, r in zip(pred["values"], ref["values"], strict=True))
            if not math.isfinite(error):
                raise ValueError(f"{sample.id}: nonfinite error for {name}")
        result[name] = {"unit": pred["unit"], "max_abs": error}
    return result


def _by_name(reports):
    by_name = defaultdict(list)
    for report in reports:
        for name, entry in report.items():
            by_name[name].append(entry)
    return by_name.items()


def summarize_observations(reports):
    result = {}
    for name, entries in _by_name(reports):
        values = [e["max_abs"] for e in entries if e["max_abs"] is not None]
        result[name] = dict(unit=entries[0]["unit"], max_abs=max(values, default=None),
                            incomplete=len(entries) - len(values))
    return result


def errors(spec, sample, fields, truth):
    area = space_weights(spec, sample.x, sample.y)
    weights = widths(sample.t)[:, None, None] * area
    report = {}
    for name, ref in truth.items():
        valid = torch.isfinite(ref)
        if not valid.any():
            continue
        delta = fields[name] - ref
        diff = delta[valid]
        if not torch.isfinite(diff).all():
            raise ValueError(f"{name}: nonfinite error")
        w = weights[valid]
        w = w / w.sum()
        idx = torch.nonzero(valid)[diff.abs().argmax()]
        frames = []
        for i, time in enumerate(sample.t):
            m = valid[i]
            if m.any():
                mse = (area[m] * delta[i, m].square()).sum() / area[m].sum()
                frames.append(
                    {"time": float(time), "rmse": math.sqrt(mse.item()), "count": int(m.sum())}
                )
        report[name] = dict(
            unit=spec["targets"][name],
            count=len(diff),
            rmse=math.sqrt((diff.square() * w).sum().item()),
            mae=(diff.abs() * w).sum().item(),
            bias=(diff * w).sum().item(),
            max_abs=diff.abs().max().item(),
            worst_tyx=[float(axis[j]) for axis, j in zip((sample.t, sample.y, sample.x), idx)],
            frames=frames,
        )
    return report


def summarize(reports):
    result = {}
    for k, vs in _by_name(reports):
        result[k] = dict(
            unit=vs[0]["unit"],
            cases=len(vs),
            count=sum(v["count"] for v in vs),
            rmse=math.sqrt(sum(v["rmse"] ** 2 for v in vs) / len(vs)),
            mae=sum(v["mae"] for v in vs) / len(vs),
            max_abs=max(v["max_abs"] for v in vs),
        )
    return result
