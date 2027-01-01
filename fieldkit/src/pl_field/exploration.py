"""Generate, realize and predict physical changes at the specified operating loads."""

from copy import copy
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import SpooledTemporaryFile

import numpy as np

from .criteria import assess, validate_criteria
from .data import (
    FilePath,
    arrays, check_keys, file_digest, geometry_controls, map_values, resolve_maps,
    save, saved_inputs, staged_output, write_npz,
)
from .design import (
    assess_prediction, changes_from_base, decision_frames, design_criteria, design_status,
    design_summary, input_decisions, load_id,
)
from .inference import Predictor, evaluation_inputs, prediction_spec
from .input_evidence import compact_frames, differences, encode_inputs, store_frames
from .results import json_digest, save_fields, save_prediction_index
from .table import read_task, rows


def _replace(row, path, value):
    # Only user-designated physical parameters can change.
    keys = path.split(".")
    if keys[0] not in {"geometry", "signals", "conditions"} or len(keys) < 2:
        raise ValueError(f"invalid design path: {path}")
    if keys[0] == "signals" and (len(keys) < 3 or keys[2] not in {"time", "value"}):
        raise ValueError("only command time and value may vary")
    if keys[0] == "geometry" and keys[1] not in {
        "parts",
        "links",
        "background",
        "terminals",
    }:
        raise ValueError("choose parts, links, background or terminals")
    parent = row
    for i, key in enumerate(keys):
        index = int(key) if isinstance(parent, list) and key.isdigit() else key
        if isinstance(parent, list) and not isinstance(index, int):
            raise ValueError(f"expected numeric index in {path}")
        old = parent[index]
        # Copy only the edited path. All other branches, including large input maps, are read-only.
        parent[index] = value if i == len(keys) - 1 else copy(old)
        parent = parent[index]


def _gap_rules(case):
    return {
        tuple(sorted((link["a"], link["b"]))): (
            link.get("min_gap"),
            link.get("max_gap"),
            link.get("contact", False),
        )
        for link in case.get("geometry", {}).get("links", [])
        if "min_gap" in link or "max_gap" in link or link.get("contact")
    }


def _compare_changes(load, base, change, trial, actual, baseline, assemblies):
    """Keep frame differences, never the fields of counterfactual designs."""
    relative = differences(actual, baseline)

    def without(keys):
        control = _trial(base, {k: v for k, v in change.items() if k not in keys}, assemblies)
        if control == trial:
            return {}
        if control == base:
            return relative
        return differences(actual, {r["id"]: load(r) for r in control})

    controls, unavailable = {}, {}
    for key in change if relative else ():
        try:
            controls[key] = without({key})
        except (KeyError, ValueError, FloatingPointError, TypeError, IndexError) as exc:
            unavailable[key] = str(exc)
    result = dict(inputs=actual, base=relative, controls=controls)
    if unavailable:
        result["individual_unavailable"] = unavailable
        if len(unavailable) > 1:
            try:
                result["joint"] = without(unavailable)
            except (KeyError, ValueError, FloatingPointError, TypeError, IndexError) as exc:
                result["joint_unavailable"] = str(exc)
    return result


def _trial(base, change, assemblies):
    trial = [dict(row) for row in base]
    for r in trial:
        if "assembly" in change:
            assembly = assemblies[change["assembly"]]
            if "geometry" in assembly:
                r["geometry"] = assembly["geometry"]
            if "maps" in assembly:
                r["maps"] = assembly["maps"][r["id"]]
        for path, v in change.items():
            if path != "assembly":
                _replace(r, path, v)
    return trial


def _proposals(plan):
    space = dict(plan.get("variables", {}))
    if "assemblies" in plan:
        space["assembly"] = list(plan["assemblies"])
    paths = list(space)
    for k in paths:
        if any(p.startswith(k + ".") for p in paths):
            raise ValueError(f"conflicting design variables: {k}")
        values = space[k]
        if isinstance(values, list) and values:
            continue
        check_keys(values, {"min", "max"}, k)
        if not values["max"] > values["min"] or "budget" not in plan:
            raise ValueError("continuous range requires min < max and a trial budget")
    if "budget" in plan:
        budget = plan["budget"]
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        if plan.get("sampling") == "sobol":
            from scipy.stats import qmc

            if not paths:
                raise ValueError("sobol requires variables")
            seq = qmc.Sobol(len(paths), seed=plan.get("seed", 0))
            for point in seq.random_base2((budget - 1).bit_length())[:budget]:
                yield {
                    k: v[int(x * len(v))]
                    if isinstance(v, list)
                    else float(v["min"] + x * (v["max"] - v["min"]))
                    for x, (k, v) in zip(point, space.items())
                }
            return
        rng = np.random.default_rng(plan.get("seed", 0))
        for _ in range(budget):
            yield {
                k: v[rng.integers(len(v))]
                if isinstance(v, list)
                else float(rng.uniform(v["min"], v["max"]))
                for k, v in space.items()
            }
    else:
        for values in product(*space.values()):
            yield dict(zip(paths, values))


def _prepare_variants(plan, base, signature):
    """A map must stay fixed by declaration or travel with its assembly."""
    variants = plan.get("assemblies", {})
    paths = plan.get("variables", {})
    if "assemblies" in plan and (not isinstance(variants, dict) or not variants):
        raise ValueError("assemblies must name one or more complete assemblies")
    if type(plan.get("fixed_maps", False)) is not bool:
        raise ValueError("fixed_maps must be boolean")
    if variants and any(path.startswith("geometry.") for path in paths):
        raise ValueError("choose complete assemblies or geometry variables")
    fixed = plan.get("fixed_maps", False)
    per_assembly = any("maps" in a for a in variants.values())
    if per_assembly and not all("maps" in a for a in variants.values()):
        raise ValueError("supply maps with every assembly")
    if paths and per_assembly and not fixed:
        raise ValueError("assembly maps must also follow commands and conditions, "
                         "resupply them per plan or declare fixed_maps=true across those variables")
    if any("maps" in r for r in base) and (paths or variants) and not (fixed or per_assembly):
        raise ValueError("declare fixed_maps=true for invariant maps or supply maps with every assembly")
    points_only = per_assembly and signature.get("point_dimensions") and not any(r.get("geometry") for r in base)
    for key, assembly in variants.items():
        check_keys(assembly, {"geometry", "maps"}, key)
        geometry = assembly.get("geometry", {} if points_only else None)
        if not key or not isinstance(geometry, dict):
            raise ValueError("each named assembly needs geometry or a complete point input")
        if "maps" in assembly:
            if not isinstance(assembly["maps"], dict) or set(assembly["maps"]) != {r["id"] for r in base}:
                raise ValueError("provide one map per load")
        for r in base:
            for k in ("min_gap", "bounds"):
                if geometry.get(k) != r.get("geometry", {}).get(k):
                    raise ValueError(f"assembly cannot change {k}")
    return variants


def _bundle_maps(base, assemblies, root, folder, spec, layouts, signature):
    """Keep reusable arrays once, relative to both the plan and its exported requests."""
    copies = {}

    def copy(ref, case=None, *, points_only=False):
        if case is None and isinstance(ref, str) and ref in copies:
            return copies[ref]
        maps = arrays(ref, root)
        # Base maps already passed sample(). Check every assembly, even if the budget skips it.
        if case is not None:
            axes, times, shared = layouts[case["id"]]
            local, values, sites = resolve_maps(spec, shared, maps, signature=signature)
            if points_only and not sites:
                raise ValueError("assemblies without geometry require point arrays for every load")
            check_keys(case.get("map_times", {}), values, "map_times")
            for name, value in values.items():
                map_values(spec, case, name, value, axes, times, local, check_only=True)
        if isinstance(ref, str):
            if ref in copies:
                return copies[ref]
            if any(a.dtype.kind not in "biuf" for a in maps.values()):
                raise ValueError(f"invalid design maps: {ref}")
            data = (root / ref).read_bytes()
        else:
            # Leave small hand-written examples self-contained.
            values = {k: np.asarray(v) for k, v in sorted(maps.items())}
            if sum(a.nbytes for a in values.values()) < 4096:
                return ref
            archive = BytesIO()
            write_npz(archive, values, compressed=True)
            data = archive.getvalue()
        filename = "maps/" + sha256(data).hexdigest() + ".npz"
        dest = folder / filename
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(data)
        if isinstance(ref, str):
            copies[ref] = filename
        return filename

    for r in base:
        ref = r.get("maps")
        if ref is not None:
            r["maps"] = copy(ref)
        for a in assemblies.values():
            if "maps" in a:
                a["maps"][r["id"]] = copy(a["maps"][r["id"]], r, points_only="geometry" not in a)


def search(run: FilePath, source: FilePath, out: FilePath, *, model: str | None = None):
    # Large map comparisons need only one frame group in memory at a time.
    with staged_output(out) as folder, SpooledTemporaryFile(max_size=8 * 1024**2) as store:
        return _search(run, source, folder, model, store)


def _search(run, source, folder, model, store):
    p = Predictor(run, model)
    plan = read_task(source)
    root = Path(source).resolve().parent
    check_keys(
        plan,
        {
            "variables",
            "budget",
            "cases",
            "constraints",
            "objectives",
            "seed",
            "allow_outside",
            "sampling",
            "assemblies",
            "fixed_maps",
            "save_inputs",
            "physics",
        },
        "design",
    )
    if type(plan.get("allow_outside", False)) is not bool:
        raise ValueError("allow_outside must be boolean")
    physics = plan.get("physics")
    if "physics" in plan and physics != []:
        raise ValueError("omit physics to use the saved checks or set physics=[] to skip them")
    p.spec = prediction_spec(p.spec, plan)
    validate_criteria(p.spec, plan)
    plan.update(design_criteria(p.spec, plan))
    if "sampling" in plan and (plan["sampling"] not in ("random", "sobol") or "budget" not in plan):
        raise ValueError("sampling needs random/sobol and a budget")
    base = list(rows(plan))
    assemblies = _prepare_variants(plan, base, p.signature)
    extra_masks = {
        r["mask"] for k in ("objectives", "constraints") for r in plan.get(k, []) if "mask" in r
    }
    extras = evaluation_inputs(p.spec, extra_masks, physics=physics)
    original_inputs, original_loads, frames = {}, {}, {}
    labels = {}
    groups = {}
    geometries = {r["id"]: {} for r in base}

    def variants(row, sample):
        for local, control in geometry_controls(p.spec, sample, row, geometries[row["id"]]):
            (_, alternate), _ = p.design_load(control, predict=False, physics=physics)
            yield local, alternate

    def load(row, sample=None):
        predict = sample is not None
        if not predict:
            sample = p.sample(row, root, share=True, history=False, extra_inputs=())
        (physical, effective), result = p.design_load(sample, predict=predict, physics=physics)
        sources = p.design_sources(row, sample) if len(effective) > 1 else None
        key = encode_inputs(labels, physical, effective, sources, variants(row, sample))
        return key if result is None else (key, result)

    layouts = {}
    for r in base:
        if any(ch.get("kind") == "observed" for ch in r.get("signals", {}).values()):
            raise ValueError("design cannot require future observations")
        sample = p.sample(r, root, share=True, history=False, extra_inputs=extras)
        saved_inputs(p.spec, sample.raw)
        # Fail before search if model or criterion is not applicable to this task.
        original_inputs[r["id"]], (fields, _) = load(r, sample)
        frames[r["id"]] = decision_frames(sample, plan)
        if assemblies:
            layouts[r["id"]] = sample.axes, sample.t, sample.map_axes
        sample = sample.at_outputs()
        if extra_masks - sample.raw.keys():
            raise ValueError("unknown criterion mask")
        result = assess(plan, p.spec, [(sample, fields)])
        if not result.get("reasons"):
            original_loads.update(result["loads"])
        for path in plan.get("variables", {}):
            _replace(dict(r), path, 0)
        del sample, fields
    _bundle_maps(base, assemblies, root, folder, p.spec, layouts, p.signature)
    root = folder
    requests, entries, items = [], [], []
    comparisons = {}

    def predict_candidate(i, change):
        label = f"d{i:06}"
        item = {"id": label, "changes": change}
        items.append(item)
        trial = _trial(base, change, assemblies)
        cases = [dict(r, id=load_id(label, r)) for r in trial]
        try:
            samples = [p.sample(r, root, share=True, extra_inputs=extras) for r in cases]
            for sample in samples:
                saved_inputs(p.spec, sample.raw)
            if any(_gap_rules(r) != _gap_rules(b) for r, b in zip(trial, base)):
                raise ValueError("design cannot change the specified pair clearance limits or required contact")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            item.update(status="invalid_input", reason=str(exc))
            return
        try:
            keys, predictions = zip(*(load(r, s) for r, s in zip(trial, samples, strict=True)))
            samples = [s.at_outputs() for s in samples]
            comparison = _compare_changes(load, base, change, trial, dict(zip(original_inputs, keys, strict=True)),
                                          original_inputs, assemblies)
            item.update(
                outside=sorted(set().union(*(m["outside"] for _, m in predictions))),
                confirmation="pending",
            )
            assess_prediction(
                item, plan, p.spec, [(s, f) for s, (f, _) in zip(samples, predictions)]
            )
        except (ValueError, FloatingPointError, KeyError) as exc:
            item.update(status="unassessed", reason=str(exc))
            return
        comparisons[label] = comparison
        store_frames(groups, store, comparison["inputs"])
        item["cases"] = [s.id for s in samples]
        for r, s, (f, meta) in zip(cases, samples, predictions, strict=True):
            # A removed role can make a criterion unavailable. Keep the other evidence.
            masks = extra_masks & s.raw.keys()
            entries.append(save_fields(folder, len(entries), f, meta, s, p.spec, r, masks))
            requests.append(r)

    for i, change in enumerate(_proposals(plan)):
        predict_candidate(i, change)
    timed = any(len(r.get("times", [])) > 1 for r in base)
    compact_frames(groups, store)
    evidence = input_decisions(comparisons, frames)
    for item in items:
        if item["id"] in evidence:
            item.update(evidence[item["id"]])
            item["status"] = design_status(item, plan, p.source)
    changes_from_base(items, original_loads)
    index = dict(stage="design", **p.source, features=p.signature["features"], spec=p.spec,
                 cases=entries, split_digest=json_digest(p.info.get("identity")))
    if physics == []:
        index["physics_skipped"] = True
    result = design_summary(items, index["stage"], index)
    if timed:
        index["frame_inputs"] = comparisons
        result["frame_inputs_digest"] = json_digest(comparisons)
    save(folder / "plan.json", plan)
    result["plan_digest"] = index["plan_digest"] = file_digest(folder / "plan.json")
    export = {"cases": requests}
    if "surface" in p.spec:
        export["surface"] = p.spec["surface"]
    save(folder / "requests.json", export)
    save(folder / "summary.json", result)
    index["summary_digest"] = json_digest(result)
    save_prediction_index(folder, index)
    return result
