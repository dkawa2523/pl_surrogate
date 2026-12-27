"""Spatial and temporal quadrature. Invalid predictions never reduce error."""

import math
from collections import defaultdict

import torch

from .grid import space_weights, tensor_weights, time_widths, widths
from .observables import field_names, observe, teacher_values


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


def compare_case(spec, sample, fields, truth, rules, *, references=None):
    """Compare an already matched pair. Validation can reuse precomputed observations."""
    report = {"errors": errors(spec, sample, fields, truth)}
    if not any(row["count"] for row in report["errors"].values()):
        raise ValueError(f"{sample.id}: no observations")
    if not rules:
        return report
    if references is None:
        references = reference_observations(spec, sample, truth, rules)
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
    report["observation_errors"] = result
    return report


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


def errors(spec, sample, fields, truth, *, regions=None):
    """Score available values and keep each requested domain as the coverage denominator."""
    dt = time_widths(sample)
    field_area = None
    report = {}
    domains = sample.domains if regions is None else regions
    for name in (truth if regions is None else regions):
        ref = truth[name]
        valid = torch.isfinite(ref)
        domain = domains.get(name)
        if domain is not None:
            valid &= domain
        if name in spec.get("teachers", {}):
            pred, area, position, times = teacher_values(spec, sample, fields, name)
            unit = spec["teachers"][name]["unit"]
            weights = tensor_weights(area, widths(times))
        else:
            if field_area is None:
                field_area = space_weights(spec, *sample.axes.values())
                field_weights = tensor_weights(field_area, dt)
            pred, area, weights, position = fields[name], field_area, field_weights, None
            unit, times = spec["targets"][name], sample.t
        if pred.shape != ref.shape:
            raise ValueError(f"{sample.id}: {name} requires reference shape {tuple(pred.shape)}")
        total = weights[domain] if domain is not None else weights
        w = weights[valid]
        mass = w.sum()
        report[name] = dict(unit=unit, count=w.numel(), expected=total.numel(),
                            coverage=float(mass / total.sum()) if total.numel() else None)
        if not w.numel():
            continue
        delta = pred - ref
        diff = delta[valid]
        if not torch.isfinite(diff).all():
            raise ValueError(f"{name}: nonfinite error")
        w = w / mass
        idx = torch.nonzero(valid)[diff.abs().argmax()]
        frames = []
        for i, time in enumerate(times):
            m = valid[i]
            if m.any():
                mse = (area[m] * delta[i, m].square()).sum() / area[m].sum()
                frames.append(
                    {"time": float(time), "rmse": math.sqrt(mse.item()), "count": int(m.sum())}
                )
        if position is None:
            spatial = [axis[j] for axis, j in zip(reversed(sample.axes.values()), idx[1:], strict=True)]
        else:
            spatial = list(reversed(position[tuple(idx[1:])].unbind()))
        worst = [times[idx[0]], *spatial]
        location = "worst_t" + "".join(reversed(sample.axes))
        report[name].update(
            rmse=math.sqrt((diff.square() * w).sum().item()),
            mae=(diff.abs() * w).sum().item(),
            bias=(diff * w).sum().item(),
            max_abs=diff.abs().max().item(),
            **{location: [float(v) for v in worst]},
            frames=frames,
        )
    return report


def summarize(reports):
    """Average errors over comparable cases, coverage over all requested cases."""
    reports = list(reports)
    result = {}
    for k, vs in _by_name(reports):
        requested = [v for v in vs if v["expected"]]
        valid = [v for v in vs if v["count"]]
        result[k] = dict(
            unit=vs[0]["unit"],
            total_cases=len(reports),
            requested_cases=len(requested),
            missing_cases=len(requested) - len(valid),
            cases=len(valid),
            count=sum(v["count"] for v in valid),
            expected=sum(v["expected"] for v in requested),
            coverage=sum(v["coverage"] for v in requested) / len(requested) if requested else None,
            rmse=math.sqrt(sum(v["rmse"] ** 2 for v in valid) / len(valid)) if valid else None,
            mae=sum(v["mae"] for v in valid) / len(valid) if valid else None,
            max_abs=max((v["max_abs"] for v in valid), default=None),
        )
    return result
