"""Postprocess saved predictions or independently sampled fields."""

from pathlib import Path

import numpy as np
import torch

from .data import (
    FilePath,
    arrays,
    check_keys,
    field_sample,
    load,
    physics_terms,
    save,
    spec_from,
    staged_output,
    truth_fields,
)
from .design import saved_design
from .grid import edges
from .metrics import averaging_groups, compare_case, reference_metrics, reference_observations
from .observables import check_observations, observation_fields, observe_fields, profile_labels, with_quadrature
from .results import load_prediction_index, model_source, paired_case, reference_rows, stored_case
from .physics import evaluate_sample
from .table import read_task


def _external_case(folder, row, spec):
    check_keys(row, {"id", "times", "origin_time", "grid", "fields", "maps"}, "external sample")
    maps = arrays(row.get("maps", {}), folder)
    if set(maps) != set(spec.get("units", {})):
        raise ValueError("declare every external map in inputs or units")
    fields = arrays(row["fields"], folder)
    sample = field_sample(spec, row, maps, timed="times" in row, external_fields=fields)
    return sample, truth_fields(sample, spec, fields)


def measure(results: FilePath, source: FilePath, out: FilePath):
    """Use either index.json plus fields or an external fields.json, without model weights."""
    folder = Path(results)
    request = load(source)
    check_keys(request, {"observations", "physics", "criteria"}, "measurement")
    rules = request.get("observations", {})
    if not isinstance(rules, dict) or not (
        rules or request.get("physics") or "criteria" in request
    ):
        raise ValueError("specify observations, physics or criteria")
    external = (folder / "fields.json").is_file()
    if external and (folder / "index.json").exists():
        raise ValueError("choose external or saved fields only")
    if external:
        if "criteria" in request:
            raise ValueError("new criteria require saved search results")
        idx = load(folder / "fields.json")
        check_keys(idx, {"grid", "surface", "targets", "measure", "masks", "inputs", "units", "cases"}, "external field")
        spec = spec_from(idx)
        cropped = set()
    else:
        idx = load_prediction_index(folder)
        spec = idx["spec"]
        cropped = {e["id"] for e in idx["cases"] if "physics_times" in e and e["physics_times"] != e["times"]}
    terms = physics_terms(spec, request["physics"]) if request.get("physics") else []
    cases, grids, times, physics = {}, {}, {}, {}
    result = {"stage": "measurement", "origin": idx.get("stage", "external"), "request": request, "cases": cases}
    if not external:
        result.update(model_source(idx))

    def record(s, fields):
        if not isinstance(s.id, str) or not s.id or s.id in cases:
            raise ValueError("missing or duplicate case id")
        if s.query_grid is not None:
            grids[s.id] = s.query_grid
        if s.signature["timed"]:
            times[s.id] = s.t.tolist()
        cases[s.id] = observe_fields(spec, s, fields, rules)
        if terms:
            _, report = evaluate_sample(terms, fields, s, spec, external=external, cropped=s.id in cropped)
            physics[s.id] = report

    if "criteria" in request:
        def measure_loads(_criteria, _item, loads):
            for s, fields in loads:
                record(s, fields)

        request["criteria"], result["design"] = saved_design(folder, idx, request, measure_loads)
    elif external:
        for item in idx["cases"]:
            record(*_external_case(folder, item, spec))
    else:
        keep = None if terms else observation_fields(rules)
        for item in idx["cases"]:
            record(*stored_case(folder, item, spec, keep=keep))
    if not cases:
        raise ValueError("no field cases")
    if grids:
        result["case_grids"] = grids
    if times:
        result["times"] = times
    if physics:
        result["physics"] = physics
    result.update(
        targets=spec["targets"],
        measure=spec.get("measure", "cartesian"),
        grid=spec["grid"],
    )
    if "surface" in spec:
        result["surface"] = spec["surface"]
    with staged_output(out) as destination:
        save(destination / "summary.json", result)
    return result


def score(folder: FilePath, source: FilePath, out: FilePath):
    """Match later labels against predicted trajectories, not against row order."""
    root = Path(source).parent
    index = load_prediction_index(folder)
    obj = read_task(source)
    check_keys(obj, {"cases", "targets", "teachers", "observations", "provenance", "surface", "average"}, "reference")
    spec = index["spec"]
    teachers = obj.get("teachers", [])
    if "teachers" in obj and (
        not isinstance(teachers, list) or not teachers
        or not all(isinstance(k, str) and k in spec.get("teachers", {}) for k in teachers)
        or len(set(teachers)) != len(teachers)
    ):
        raise ValueError(f"select unique saved teachers from {sorted(spec.get('teachers', {}))}")
    rules = obj.get("observations", {})
    check_observations(spec, rules)
    rules = {name: with_quadrature(spec, rule) for name, rule in rules.items()}
    reports = {}
    masks = index.get("selection_masks", {})
    provenance = {}
    pairs = reference_rows(index, obj, root)
    groups = averaging_groups(obj["cases"], obj.get("average", "case"))

    def score_pair(pair):
        s, fields, truth, origin, active = paired_case(folder, spec, root, pair, masks=masks)
        labels = profile_labels(spec, s, truth, teachers)
        if teachers:
            origin["sampled_teachers"] = sorted(labels.keys() - truth.keys())
        provenance[s.id] = origin
        refs = reference_observations(spec, s, truth, rules)
        reports[s.id] = compare_case(spec, s, fields, labels, rules, references=refs, regions=active)

    for pair in pairs.values():
        score_pair(pair)
    result = {
        "stage": "paired",
        **model_source(index),
        **reference_metrics(spec, reports, provenance, groups=groups),
        **({"surface_checked": "surface" in obj} if "surface" in spec else {}),
        "cases": {k: v["errors"] for k, v in reports.items()},
        "provenance": provenance,
        "unmatched": sorted({e["id"] for e in index["cases"]} - set(reports)),
    }
    if teachers:
        result["teachers"] = teachers
    if masks:
        result.update(selection_masks=masks,
                      selection_cases={k: v["selection_errors"] for k, v in reports.items()},
                      selection_unavailable={k: v["selection_unavailable"] for k, v in reports.items()
                                             if "selection_unavailable" in v})
    if rules:
        result.update(observations=rules,
                      observation_cases={k: v["observation_errors"] for k, v in reports.items()})
    with staged_output(out) as destination:
        save(destination / "summary.json", result)
    return result


def plot(folder, field, case_id, frame, out, *, axis=None, at=None):
    """Render a saved frame or an axis-aligned physical cut without running a model."""
    import matplotlib
    from .grid import bracket, snap_node

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = load_prediction_index(folder)
    spec = index["spec"]
    case = next((e for e in index["cases"] if e["id"] == case_id), None)
    if not case or field not in spec["targets"] or type(frame) is not int or not 0 <= frame < len(case["times"]):
        raise ValueError("select an existing case, field and zero-based frame")
    sample, fields = stored_case(folder, case, spec, keep={field})
    values = fields[field][frame]
    if field in sample.domains:
        values = values.masked_fill(~sample.domains[field][frame], torch.nan)
    grid = case.get("grid", spec["grid"])
    axes = list(sample.axes)
    label = f"{field} [{spec['targets'][field] or 'unit unspecified'}]"
    time = "steady" if case.get("timed") is False else f"t={case['times'][frame]} s"
    title = f"{case_id}, {time}"
    if "volume_grid" in index:
        title += f", sampled from 3D grid '{index['volume_grid']}'"
    if len(axes) == 3:
        if axis not in axes or (type(at) is not int and type(at) is not float) or not np.isfinite(at):
            raise ValueError("3D plot requires --axis x/y/z and --at in metres")
        dim = -1 - axes.index(axis)
        axes.remove(axis)
        coord = sample.axes[axis]
        faces = grid.get(f"{axis}_edges")
        title += f", {axis}={at} m"
        if faces is None:
            q = coord.new_tensor(at)
            i, j, frac = bracket(coord, snap_node(coord, q, q.abs()))
            values = torch.lerp(values.select(dim, int(i)), values.select(dim, int(j)), frac.to(values))
        else:
            if not faces[0] <= at <= faces[-1]:
                raise ValueError("section outside cell faces")
            i = np.searchsorted(faces[1:-1], at, side="right")
            values = values.select(dim, int(i))
            title += f" (cell {faces[i]} to {faces[i+1]} m)"
    elif axis is not None or at is not None:
        raise ValueError("axis and at apply only to a 3D field")

    fig, ax = plt.subplots(layout="constrained")
    try:
        if len(axes) == 1:
            if "x_edges" in grid:
                ax.stairs(values.numpy(), grid["x_edges"], baseline=None)
            else:
                ax.plot(sample.x.numpy(), values.numpy(), marker=".")
            ax.set_ylabel(label)
        else:
            bounds = [edges(sample.axes[k], grid.get(f"{k}_edges")).numpy() for k in axes]
            im = ax.pcolormesh(*bounds, values.numpy(), shading="flat")
            fig.colorbar(im, ax=ax, label=label)
            if surface := spec.get("surface"):
                axes = ["u", "v"]
                origin, u, v = ["(" + ", ".join(f"{x:g}" for x in a) + ")"
                                for a in (surface["origin"], *surface["basis"])]
                fig.supxlabel(f"Surface origin in world coordinates (x, y, z) [m] = {origin}\n"
                              f"u direction {u}      v direction {v}", fontsize=9)
            ax.set(ylabel=f"{axes[1]} [m]", aspect="equal")
        ax.set(xlabel=f"{axes[0]} [m]", title=title)
        with Path(out).open("xb") as fp:
            fig.savefig(fp, format="png")
    finally:
        plt.close(fig)
