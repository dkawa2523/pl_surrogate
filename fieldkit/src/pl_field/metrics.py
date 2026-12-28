"""Spatial and temporal quadrature. Invalid predictions never reduce error."""

import math
from collections import Counter, defaultdict

import torch

from .data import binary_mask, selection_mask, truth_fields
from .grid import space_weights, tensor_weights, time_widths, widths
from .observables import check_teachers, field_names, observe, teacher_values


def supervised_labels(spec, sample, values, masks, *, canonical=False):
    """Keep declared assessment masks out of the labels when cases rotate between splits."""
    extra = {v["truth"] for v in masks.values() if isinstance(v, dict)}
    labels = {k: v for k, v in values.items() if k not in extra} if extra else values
    return truth_fields(sample, spec, labels, canonical=canonical)


def assessment_labels(spec, sample, values, masks, *, canonical=False):
    """Missing masks never mean full domain."""
    truth = supervised_labels(spec, sample, values, masks, canonical=canonical)
    regions = {}
    for k, source in masks.items():
        if isinstance(source, dict):
            name = source["truth"]
            mask = selection_mask(sample, spec, values, name) if name in values else None
        else:
            name = source
            if name in sample.map_axes:
                raise ValueError(f"{sample.id}: selection mask {name} must be on the target grid")
            mask = binary_mask(sample.raw, name, spec, sample.realized) if name in sample.raw else None
        regions[k] = mask & sample.domains[k] if mask is not None and k in sample.domains else mask
    return truth, regions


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


def compare_case(spec, sample, fields, truth, rules, *, references=None, regions=None):
    """Compare an already matched pair. Validation can reuse precomputed observations."""
    report = {"errors": errors(spec, sample, fields, truth)}
    if not any(row["count"] for row in report["errors"].values()):
        raise ValueError(f"{sample.id}: no observations")
    if regions:
        active = {k: mask for k, mask in regions.items() if mask is not None and k in truth}
        chosen = {k: v for k, v in report["errors"].items() if k not in regions}
        chosen.update(errors(spec, sample, fields, truth, regions=active))
        report["selection_errors"] = chosen
        missing = [k for k in regions if k not in chosen or not chosen[k]["count"]]
        if missing:
            report["selection_unavailable"] = missing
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


def comparison_metrics(cases, quantities=None, *, groups=None):
    """Use the same domains and denominators for validation and held-out cases."""
    result = {"metrics": summarize((v["errors"] for v in cases), quantities, groups=groups)}
    if any("selection_errors" in v for v in cases):
        result["selection_metrics"] = summarize((v["selection_errors"] for v in cases), quantities, groups=groups)
    if any("observation_errors" in v for v in cases):
        result["observation_errors"] = summarize_observations(v["observation_errors"] for v in cases)
    return result


def reference_metrics(spec, reports, provenance):
    """Use the same case reports for all matched and independently confirmed references."""
    independent = [k for k in reports if provenance[k]["status"] == "independent"]
    quantities = check_teachers(spec)
    result = comparison_metrics(reports.values(), quantities)
    verified = comparison_metrics([reports[k] for k in independent], quantities)
    result.update({"independent_" + k: verified.get(k, {}) for k in result})
    result.update(matched_cases=len(reports), independent_cases=len(independent),
                  units_checked=all(p["units_checked"] for p in provenance.values()),
                  independent_input_history=dict(Counter(provenance[k]["input_history"] for k in independent)),
                  new_input_metrics=summarize((reports[k]["errors"] for k in independent
                                               if provenance[k]["input_history"] == "new"), quantities))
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


def _mean(values, groups):
    if groups is None:
        return sum(values) / len(values)
    counts = Counter(groups)
    return sum(v / counts[g] for v, g in zip(values, groups, strict=True)) / len(counts)


def summarize(reports, quantities=None, *, groups=None):
    """Keep absent quantities distinct from supplied but entirely missing data."""
    reports = list(reports)
    result = {}
    grouped = dict(_by_name(reports))
    if reports and quantities:
        for key in quantities:
            grouped.setdefault(key, [])
    for k, vs in grouped.items():
        requested = [v for v in vs if v["expected"]]
        valid = [v for v in vs if v["count"]]
        if groups is None:
            requested_groups = valid_groups = None
        else:
            present = [g for g, r in zip(groups, reports, strict=True) if k in r]
            requested_groups = [g for g, v in zip(present, vs) if v["expected"]]
            valid_groups = [g for g, v in zip(present, vs) if v["count"]]
        result[k] = dict(
            unit=vs[0]["unit"] if vs else quantities[k],
            total_cases=len(reports),
            omitted_cases=len(reports) - len(vs),
            requested_cases=len(requested),
            missing_cases=len(requested) - len(valid),
            cases=len(valid),
            count=sum(v["count"] for v in valid),
            expected=sum(v["expected"] for v in requested),
            coverage=_mean([v["coverage"] for v in requested], requested_groups) if requested else None,
            rmse=math.sqrt(_mean([v["rmse"] ** 2 for v in valid], valid_groups)) if valid else None,
            mae=_mean([v["mae"] for v in valid], valid_groups) if valid else None,
            max_abs=max((v["max_abs"] for v in valid), default=None),
        )
    return result
