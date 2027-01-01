"""Spatial and temporal quadrature. Invalid predictions never reduce error."""

import math
from collections import Counter, defaultdict

import torch

from .data import binary_mask, selection_mask, truth_fields
from .grid import absolute_peak, masked_values, space_weights, tensor_weights, time_widths, widths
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
    """Measure the submitted fields before replacing them with sampled profiles."""
    references = {}
    for name, rule in rules.items():
        if all(k in truth for k in field_names(rule)):
            try:
                references[name] = observe(spec, sample, truth, rule)
            except ValueError as exc:
                raise ValueError(f"{sample.id}: observation {name}: {exc}") from exc
    return references


def compare_case(spec, sample, fields, truth, rules, *, references, regions):
    """Compare an already matched pair. Validation can reuse precomputed observations."""
    full, masked = field_errors(spec, sample, fields, truth, regions=regions)
    if not any(row["count"] for row in full.values()):
        raise ValueError(f"{sample.id}: no observations")
    report: dict[str, dict | list] = {"errors": full}
    if regions:
        chosen = {k: v for k, v in full.items() if k not in regions}
        chosen.update((k, masked[k]) for k in regions if k in masked)
        report["selection_errors"] = chosen
        missing = [k for k in regions if k not in chosen or not chosen[k]["count"]]
        if missing:
            report["selection_unavailable"] = missing
    if not rules:
        return report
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


def _by_name(cases, field):
    by_name = defaultdict(dict)
    for case, report in cases.items():
        for name, entry in report[field].items():
            by_name[name][case] = entry
    return by_name


def summarize_observations(cases):
    result = {}
    for name, entries in _by_name(cases, "observation_errors").items():
        values = [e["max_abs"] for e in entries.values() if e["max_abs"] is not None]
        result[name] = dict(unit=next(iter(entries.values()))["unit"], max_abs=max(values, default=None),
                            incomplete=len(entries) - len(values))
    return result


def comparison_metrics(cases, quantities=None, *, groups=None, selection_ids=None):
    """Keep the full report. Apply selection support before computing group weights."""
    result = {"metrics": summarize(cases, quantities, groups=groups)}
    masked = any("selection_errors" in v for v in cases.values())
    if masked or selection_ids is not None:
        selected = cases if selection_ids is None else {k: cases[k] for k in selection_ids}
        result["selection_metrics"] = summarize(selected, quantities, groups=groups,
                                                field="selection_errors" if masked else "errors")
    if any("observation_errors" in v for v in cases.values()):
        result["observation_errors"] = summarize_observations(cases)
    return result


def new_input_metrics(cases, quantities, groups, *, masked):
    """Weight just the unseen cases. Re-scoring uses independent references only."""
    result = {"new_input_metrics": summarize(cases, quantities, groups=groups)}
    if masked:
        result["new_input_selection_metrics"] = summarize(cases, quantities, groups=groups, field="selection_errors")
    return result


def reference_metrics(spec, reports, provenance, *, groups=None):
    """Use the same case reports for all matched and independently confirmed references."""
    independent = {k: r for k, r in reports.items() if provenance[k]["status"] == "independent"}
    quantities = check_teachers(spec)
    new = {k: r for k, r in independent.items() if provenance[k]["input_history"] == "new"}
    all_metrics = comparison_metrics(reports, quantities, groups=groups)
    verified = comparison_metrics(independent, quantities, groups=groups)
    return {
        **all_metrics,
        **{"independent_" + k: verified.get(k, {}) for k in all_metrics},
        **new_input_metrics(new, quantities, groups, masked="selection_metrics" in all_metrics),
        "average": "group" if groups else "case",
        "matched_cases": len(reports),
        "independent_cases": len(independent),
        "units_checked": all(p["units_checked"] for p in provenance.values()),
        "independent_input_history": dict(Counter(provenance[k]["input_history"] for k in independent)),
        **({"groups": groups} if groups else {}),
    }


def field_errors(spec, sample, fields, truth, *, regions=None):
    """Sample each quantity once. Full and selected domains have their own coverage and peaks."""
    field_quadrature = None
    full, masked = {}, {}
    for name, ref in truth.items():
        if name in spec.get("teachers", {}):
            pred, area, position, times = teacher_values(spec, sample, fields, name)
            unit = spec["teachers"][name]["unit"]
            weights = tensor_weights(area, widths(times))
        else:
            if field_quadrature is None:
                area = space_weights(spec, *sample.axes.values())
                field_quadrature = area, tensor_weights(area, time_widths(sample))
            area, weights = field_quadrature
            pred, position = fields[name], None
            unit, times = spec["targets"][name], sample.t
        if pred.shape != ref.shape:
            raise ValueError(f"{sample.id}: {name} requires reference shape {tuple(pred.shape)}")

        supports = [(full, sample.domains.get(name))]
        if regions and regions.get(name) is not None:
            supports.append((masked, regions[name]))
        observed = torch.isfinite(ref)
        delta = None
        for scores, domain in supports:
            valid = observed if domain is None else observed & domain
            total = masked_values(weights, domain) if domain is not None else weights
            w = masked_values(weights, valid)
            mass = w.sum()
            scores[name] = dict(unit=unit, count=w.numel(), expected=total.numel(),
                                coverage=float(mass / total.sum()) if total.numel() else None)
            if not w.numel():
                continue
            if delta is None:
                delta = pred - ref
            w = w / mass
            scores[name].update(_error_values(sample, name, delta, valid, w, area, times, position))
    return full, masked


def _error_values(sample, name, delta, valid, w, area, times, position):
    """Summarize a nonempty domain, preserving the actual space and clock of the observation."""
    diff = masked_values(delta, valid)
    if not torch.isfinite(diff).all():
        raise ValueError(f"{name}: nonfinite error")
    peak, idx = absolute_peak(diff, valid)
    frames = []
    for i, time in enumerate(times):
        m = valid[i]
        if m.any():
            frame_weights = masked_values(area, m)
            mse = (frame_weights * masked_values(delta[i], m).square()).sum() / frame_weights.sum()
            frames.append(
                {"time": float(time), "rmse": math.sqrt(mse.item()), "count": frame_weights.numel()}
            )
    if position is None:
        spatial = [axis[j] for axis, j in zip(reversed(sample.axes.values()), idx[1:], strict=True)]
    else:
        spatial = list(reversed(position[tuple(idx[1:])].unbind()))
    worst = [times[idx[0]], *spatial]
    location = "worst_t" + "".join(reversed(sample.axes))
    return dict(
        rmse=math.sqrt((diff.square() * w).sum().item()),
        mae=(diff.abs() * w).sum().item(),
        bias=(diff * w).sum().item(),
        max_abs=peak,
        **{location: [float(v) for v in worst]},
        frames=frames,
    )


def averaging_groups(rows, average):
    """Splitting by group need not imply equal group weights."""
    if average == "case":
        return None
    if average != "group":
        raise ValueError("average must be case or group")
    result = {}
    for row in rows:
        if not isinstance(row.get("group"), str) or not row["group"].strip():
            raise ValueError(f"{row['id']}: group averaging requires group on every assessed case")
        result[row["id"]] = row["group"]
    return result


def _mean(entries, groups, value):
    if groups is None:
        return sum(value(v) for v in entries.values()) / len(entries)
    counts = Counter(groups[k] for k in entries)
    return sum(value(v) / counts[groups[k]] for k, v in entries.items()) / len(counts)


def summarize(cases, quantities=None, *, groups=None, field="errors"):
    """Keep absent quantities distinct from supplied but entirely missing data."""
    result = {}
    grouped = _by_name(cases, field)
    if quantities is None:
        quantities = {}
    if cases:
        for key in quantities:
            grouped.setdefault(key, {})
    for k, vs in grouped.items():
        requested = {i: v for i, v in vs.items() if v["expected"]}
        valid = {i: v for i, v in vs.items() if v["count"]}
        result[k] = dict(
            unit=next(iter(vs.values()))["unit"] if vs else quantities[k],
            total_cases=len(cases),
            omitted_cases=len(cases) - len(vs),
            requested_cases=len(requested),
            missing_cases=len(requested) - len(valid),
            cases=len(valid),
            count=sum(v["count"] for v in valid.values()),
            expected=sum(v["expected"] for v in requested.values()),
            coverage=_mean(requested, groups, lambda v: v["coverage"]) if requested else None,
            rmse=math.sqrt(_mean(valid, groups, lambda v: v["rmse"] ** 2)) if valid else None,
            mae=_mean(valid, groups, lambda v: v["mae"]) if valid else None,
            max_abs=max((v["max_abs"] for v in valid.values()), default=None),
        )
    return result
