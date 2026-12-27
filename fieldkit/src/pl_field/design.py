"""Change actual assemblies and commands, not features or predicted fields."""

import json
from collections import Counter
from copy import copy
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from .criteria import assess, ranking, validate_criteria
from .data import (
    arrays, check_keys, file_digest, load, map_values, output_dir, partitions, physical_id,
    rows, save, spec_from, split_identity,
)
from .inference import (
    Predictor, model_source, paired_case, prediction_spec, reference_metrics, reference_rows,
    save_fields, stored_case,
)
from .metrics import errors
from .signals import known_waveforms
from .table import read_task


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


def _compare_changes(p, base, change, trial, actual, baseline, root, assemblies):
    """Compare each change against a feasible control, and linked changes as a group."""
    physical, effective = actual
    physical_change = physical != baseline[0]
    model_change = effective != baseline[1]

    def without(keys):
        control = _trial(base, {k: v for k, v in change.items() if k not in keys}, assemblies)
        if control == trial:
            return None  # The proposal already uses the base setting.
        if control == base:
            return model_change
        (ids, key), _ = p.design_loads((p.sample(r, root, share=True) for r in control), predict=False)
        return None if ids == physical else key != effective

    inactive, unavailable = [], {}
    for key in change if physical_change else ():
        try:
            if without({key}) is False:
                inactive.append(key)
        except (KeyError, ValueError, FloatingPointError, TypeError, IndexError) as exc:
            unavailable[key] = str(exc)
    result = dict(inactive=inactive, identifiable=not inactive,
                  physical_input_changed=physical_change, model_input_changed=model_change)
    if unavailable:
        result["individual_unavailable"] = unavailable
        joint = None
        if len(unavailable) > 1:
            try:
                joint = without(unavailable)
            except (KeyError, ValueError, FloatingPointError, TypeError, IndexError) as exc:
                result["joint_unavailable"] = str(exc)
        result["joint_input_changed"] = joint
        result["identifiable"] = not inactive and joint is True
    # Individually visible changes can cancel even if the base was never drawn.
    if physical_change and not model_change:
        result.update(same_input_as_base=True, identifiable=False)
    return result


def _trial(base, change, assemblies):
    trial = [dict(row) for row in base]
    for r in trial:
        if "assembly" in change:
            assembly = assemblies[change["assembly"]]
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


def _summary(items, stage, source):
    best, front = ranking(items)
    return {
        "stage": stage,
        **model_source(source),
        "best": best,
        "front": front,
        "candidates": items,
        "counts": dict(Counter(i["status"] for i in items)),
    }


def _prepare_variants(plan, base):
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
    for key, assembly in variants.items():
        check_keys(assembly, {"geometry", "maps"}, key)
        if not key or not isinstance(assembly.get("geometry"), dict):
            raise ValueError("each assembly needs a name and geometry")
        if "maps" in assembly:
            if set(assembly["maps"]) != {r["id"] for r in base}:
                raise ValueError("provide one map per load")
        for r in base:
            for k in ("min_gap", "bounds"):
                if assembly["geometry"].get(k) != r.get("geometry", {}).get(k):
                    raise ValueError(f"assembly cannot change {k}")
    return variants


def _bundle_maps(base, assemblies, root, folder, spec, layouts):
    """Keep a single relative copy per distinct input file across candidate requests."""
    copies = {}

    def copy(ref, case=None):
        maps = arrays(ref, root)
        # Base maps already passed sample(). Check every assembly, even if the budget skips it.
        if case is not None:
            check_keys(case.get("map_times", {}), maps, "map_times")
            for name, value in maps.items():
                map_values(spec, case, name, value, *layouts[case["id"]])
        if not isinstance(ref, str):
            return ref
        if ref not in copies:
            if any(a.dtype.kind not in "biuf" for a in maps.values()):
                raise ValueError(f"invalid design maps: {ref}")
            data = (root / ref).read_bytes()
            filename = "maps/" + sha256(data).hexdigest() + ".npz"
            dest = folder / filename
            if not dest.exists():
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(data)
            copies[ref] = filename
        return copies[ref]

    for r in base:
        ref = r.get("maps")
        if isinstance(ref, str):
            r["maps"] = copies.get(ref) or copy(ref)
        for a in assemblies.values():
            if "maps" in a:
                a["maps"][r["id"]] = copy(a["maps"][r["id"]], r)


def _status(item, plan):
    if item["feasibility"] == "feasible":
        if not item["identifiable"]:
            return "indistinguishable"
        if item["outside"] and not plan.get("allow_outside"):
            return "outside"
    return item["feasibility"]


def _assess_prediction(item, plan, spec, loads):
    item.update(assess(plan, spec, loads))
    item["feasibility"] = item["status"]
    item["status"] = _status(item, plan)


def _changes_from_base(items, baseline=None, predictions=None):
    """Compare the same scalar observation across designs, never an incomplete bound."""
    def usable(item):
        return ("loads" in item and not item.get("reasons") and
                (predictions is None or item.get("confirmation") == "complete"))

    if baseline is None:
        # Re-scoring or independent confirmation requires the actual base among the saved cases.
        base = next((i for i in items if i.get("physical_input_changed") is False and usable(i)), None)
        if base is None:
            return
        baseline = {k.split("/", 1)[1]: v for k, v in base["loads"].items()}
    for item in items:
        if not usable(item):
            continue
        for case, points in item["loads"].items():
            original = baseline.get(case.split("/", 1)[1], {})
            for name, point in points.items():
                if name not in original:
                    continue
                point["delta"] = point["value"] - original[name]["value"]
                if predictions is not None:
                    predicted = predictions[item["id"]]["loads"][case].get(name, {})
                    if "delta" in predicted:
                        point["predicted_delta"] = predicted["delta"]
                        point["delta_error"] = predicted["delta"] - point["delta"]


def _load_id(design, row):
    return design + "/" + row["id"]


def saved_design(folder, index, request, record=None):
    """Return the criteria and predictions used together for comparison."""
    if index["stage"] != "design":
        raise ValueError("new criteria require saved search results")
    summary = load(folder / "summary.json")
    for key, value in model_source(index).items():
        if key in summary and summary[key] != value:
            raise ValueError(f"design summary and index disagree on {key}")
    digest = index.get("plan_digest")
    if digest != summary.get("plan_digest") or (digest and file_digest(folder / "plan.json") != digest):
        raise ValueError("design plan, summary and index disagree; pass new criteria separately")
    original = load(folder / "plan.json")
    entries = {e["id"]: e for e in index["cases"]}
    expected = set()
    for candidate in summary["candidates"]:
        if "cases" not in candidate:
            continue  # input or prediction failed before any field was saved
        ids = candidate["cases"]
        loads = {_load_id(candidate["id"], row) for row in original["cases"]}
        if not loads or len(ids) != len(loads) or set(ids) != loads or expected & loads:
            raise ValueError(f"{candidate['id']}: inconsistent design loads")
        if ("criteria" not in request and "feasibility" in candidate
                and candidate["status"] != _status(candidate, original)):
            raise ValueError(f"{candidate['id']}: inconsistent saved design status")
        expected.update(loads)
    if expected != entries.keys() or len(entries) != len(index["cases"]):
        raise ValueError("design loads do not match the saved field index")
    if "criteria" not in request:
        # A partial confirmation needs only the predictions paired to later labels.
        criteria = {k: original[k] for k in ("objectives", "constraints") if k in original}
        return criteria, summary
    criteria = request["criteria"]
    check_keys(criteria, {"objectives", "constraints"}, "criteria")
    spec = index["spec"]
    validate_criteria(spec, criteria)
    plan = {**criteria, "allow_outside": original.get("allow_outside", False)}
    items = []
    for old in summary["candidates"]:
        if "cases" not in old:
            items.append(old)
            continue
        item = {
            k: old[k]
            for k in (
                "id",
                "cases",
                "changes",
                "outside",
                "inactive",
                "individual_unavailable",
                "joint_input_changed",
                "joint_unavailable",
                "identifiable",
                "same_input_as",
                "same_input_as_base",
                "physical_input_changed",
                "model_input_changed",
                "confirmation",
            )
            if k in old
        }
        if "identifiable" not in item:
            raise ValueError("reassessment requires 0.2 design metadata")
        loads = [stored_case(folder, entries[k], spec) for k in item["cases"]]
        if record is not None:
            for s, fields in loads:
                record(spec, s, fields)
        _assess_prediction(item, plan, spec, loads)
        items.append(item)
    _changes_from_base(items)
    return criteria, _summary(items, "design", index)


def _split_digest(identity):
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def training_usage(index, requests, source, *, root="."):
    """Match a design index to train/validation inputs. Omit unverified cases."""
    task = read_task(source)
    training_root = Path(source).resolve().parent
    split = partitions(task, training_root)
    spec = spec_from(task)
    if any(spec.get(k) != index["spec"].get(k) for k in spec.keys() | index["spec"].keys()
           if k != "save_inputs"):
        return {}
    # Old searches rely on the supplied history. New ones can also detect a wrong file.
    digest = index.get("split_digest")
    verified = not digest or digest == _split_digest(split_identity(task, training_root))
    signals = split["train"][0].get("signals", {}).keys()

    def key(row, folder):
        # Recompute both sides: earlier archives kept endpoint order. Explicit
        # command defaults must not turn an already-used drive into new evidence.
        # Selecting other output times or nodes does not create a new trajectory.
        # This history check is deliberately separate from exact result pairing.
        row = {k: v for k, v in row.items() if k not in ("times", "grid") and v != {}}
        geometry = row.get("geometry", {})
        if "parts" in geometry:
            geometry = {k: v for k, v in geometry.items() if v != {}}
            parts = {name: {"angle_deg": 0, "gain": 1, "boundary": {}, **part}
                     for name, part in geometry["parts"].items()}
            gap = geometry.get("min_gap", 0)
            links = [{"contact": False, "weight": 0, "min_gap": gap, "couplings": {}, **link}
                     for link in geometry.get("links", [])]
            row = dict(row, geometry=dict(geometry, min_gap=gap, parts=parts, links=links))
        waves = {name: {"kind": "command", **record}
                 for name, record in known_waveforms(spec, row).items()}
        maps = arrays(row.get("maps", {}), folder)
        supplied = row.get("conditions", {}).keys() | maps.keys()
        if waves.keys() != signals or supplied != spec.get("units", {}).keys():
            return None  # Some training inputs were optional for this predictor.
        # Signed zero in a map (e.g. SDF at the surface) is the same physical value.
        maps = {k: np.asarray(v, dtype=float) + 0. for k, v in maps.items()}
        return physical_id(spec, row, maps, waves=waves)

    used = {key(r, training_root) for part in ("train", "val") for r in split[part]}
    usage = {}
    for row in requests:
        identity = key(row, root)
        if identity is None:
            continue
        reused = identity in used
        if reused or verified:
            usage[row["id"]] = reused
    return usage


def search(run, source, out, *, model=None):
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
        },
        "design",
    )
    if type(plan.get("allow_outside", False)) is not bool:
        raise ValueError("allow_outside must be boolean")
    p.spec = prediction_spec(p.spec, plan)
    validate_criteria(p.spec, plan)
    if "sampling" in plan and (plan["sampling"] not in ("random", "sobol") or "budget" not in plan):
        raise ValueError("sampling needs random/sobol and a budget")
    base = list(rows(plan))
    assemblies = _prepare_variants(plan, base)
    extra_masks = {
        r["mask"] for k in ("objectives", "constraints") for r in plan.get(k, []) if "mask" in r
    }
    baseline = sha256()
    original_inputs, original_loads = [], {}
    layouts = {}
    for r in base:
        if any(ch.get("kind") == "observed" for ch in r.get("signals", {}).values()):
            raise ValueError("design cannot require future observations")
        sample = p.sample(r, root, share=True)
        # Fail before search if model or criterion is not applicable to this task.
        fields, _ = p.forward(sample, comparison=baseline)
        if assemblies:
            layouts[r["id"]] = sample.axes, sample.t, sample.map_axes
        sample = sample.at_outputs()
        if extra_masks - sample.raw.keys():
            raise ValueError("unknown criterion mask")
        original_inputs.append(sample.fingerprint)
        result = assess(plan, p.spec, [(sample, fields)])
        if not result.get("reasons"):
            original_loads.update(result["loads"])
        for path in plan.get("variables", {}):
            _replace(dict(r), path, 0)
    del sample, fields
    folder = output_dir(out)
    _bundle_maps(base, assemblies, root, folder, p.spec, layouts)
    base_key = tuple(original_inputs), baseline.digest()
    root = folder
    requests, entries, items = [], [], []
    inputs_seen = {}
    for i, change in enumerate(_proposals(plan)):
        label = f"d{i:06}"
        item = {"id": label, "changes": change}
        items.append(item)
        trial = _trial(base, change, assemblies)
        cases = [dict(r, id=_load_id(label, r)) for r in trial]
        try:
            samples = [p.sample(r, root, share=True) for r in cases]
            if any(_gap_rules(r) != _gap_rules(b) for r, b in zip(trial, base)):
                raise ValueError("design cannot change the specified pair clearance limits or required contact")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            item.update(status="invalid_input", reason=str(exc))
            continue
        try:
            key, predictions = p.design_loads(samples, predict=True)
            samples = [s.at_outputs() for s in samples]
            item.update(_compare_changes(p, base, change, trial, key, base_key, root, assemblies))
            item.update(
                outside=sorted(set().union(*(m["outside"] for _, m in predictions))),
                confirmation="pending",
            )
            _assess_prediction(
                item, plan, p.spec, [(s, f) for s, (f, _) in zip(samples, predictions)]
            )
        except (ValueError, FloatingPointError, KeyError) as exc:
            item.update(status="unassessed", reason=str(exc))
            continue
        identities, effective = key
        inputs_seen.setdefault(effective, []).append((item, identities))
        item["cases"] = [s.id for s in samples]
        for r, s, (f, meta) in zip(cases, samples, predictions, strict=True):
            # A removed role can make a criterion unavailable. Keep the other evidence.
            masks = extra_masks & s.raw.keys()
            entries.append(save_fields(folder, len(entries), f, meta, s, p.spec, r, masks))
            requests.append(r)
    # A repeated draw of the same design must share any ambiguity found later.
    for group in inputs_seen.values():
        first, initial = group[0]
        other = next((c for c, ids in group if ids != initial), None)
        if other is None:
            continue
        for candidate, ids in group:
            peer = other if ids == initial else first
            candidate.update(identifiable=False, same_input_as=peer["id"])
            candidate["status"] = _status(candidate, plan)
    _changes_from_base(items, original_loads)
    result = _summary(items, "design", p.source)
    save(folder / "plan.json", plan)
    result["plan_digest"] = file_digest(folder / "plan.json")
    save(folder / "requests.json", {"cases": requests})
    save(
        folder / "index.json",
        dict(
            stage="design",
            plan_digest=result["plan_digest"],
            split_digest=_split_digest(p.info.get("identity")),
            **p.source,
            features=p.signature["features"],
            spec=p.spec,
            cases=entries,
        ),
    )
    save(folder / "summary.json", result)
    return result


def _feasibility(candidate):
    # Older searches may report only the final status. Exclusion alone proves nothing.
    value = candidate.get("feasibility", candidate["status"])
    return value if value in ("feasible", "infeasible") else "unknown"


def _comparison(verified, predicted, reference="feasibility"):
    """Include a proven violation even when some reference loads are missing."""
    comparable = predicted_feasible = reference_feasible = 0
    false_accepts, missed = [], []
    for item in verified:
        pred, ref = item[predicted], item[reference]
        if pred not in ("feasible", "infeasible") or ref == "unknown":
            continue
        comparable += 1
        predicted_feasible += pred == "feasible"
        reference_feasible += ref == "feasible"
        if pred == "feasible" and ref == "infeasible":
            false_accepts.append(item["id"])
        elif pred == "infeasible" and ref == "feasible":
            missed.append(item["id"])
    return dict(comparable=comparable, predicted_feasible=predicted_feasible,
                reference_feasible=reference_feasible, false_accepts=false_accepts, missed=missed)


def _independent_feasibility(item, provenance):
    """One independent violation suffices, even among mixed or incomplete loads."""
    if item["confirmation"] == "complete":
        return item["feasibility"]
    for key, load in item.get("loads", {}).items():
        if provenance[key]["status"] == "independent":
            for point in load.values():
                if point.get("margin", point.get("margin_upper_bound", 0)) < 0:
                    return "infeasible"
    return "unknown"


def confirm(folder, source, out):
    """Rescore matched references and distinguish independent design evidence."""
    folder = Path(folder)
    idx = load(folder / "index.json")
    spec = idx["spec"]
    request = read_task(source)
    check_keys(request, {"cases", "criteria", "provenance"}, "confirmation")
    pending = reference_rows(idx, request)
    paired = {}
    discrepancies = {}
    provenance = {}

    def compare(key, loaded=None):
        s, fields, truth, origin = paired_case(folder, spec, Path(source).parent, pending.pop(key), loaded)
        provenance[s.id] = origin
        paired[s.id] = (s, truth)
        discrepancies[s.id] = errors(spec, s, fields, truth)

    def record(_, sample, fields):
        if sample.id in pending:
            compare(sample.id, (sample, fields))

    plan, previous = saved_design(folder, idx, request, record)
    for key in list(pending):
        compare(key)
    verified = []
    for candidate in previous["candidates"]:
        if "cases" not in candidate:
            continue
        missing = [k for k in candidate["cases"] if k not in paired]
        item = {
            "id": candidate["id"],
            "predicted_status": candidate["status"],
            "predicted_feasibility": _feasibility(candidate),
            "predicted_score": candidate["score"],
            **{k: candidate[k] for k in ("outside", "identifiable", "same_input_as_base",
                                         "physical_input_changed", "model_input_changed",
                                         "individual_unavailable", "joint_input_changed", "joint_unavailable")
               if k in candidate},
        }
        present = [paired[k] for k in candidate["cases"] if k in paired]
        if present:
            item.update(assess(plan, spec, present))
        partial = missing or item.get("reasons")
        if not present:
            item["confirmation"] = "none"
        elif partial:
            item["confirmation"] = "partial"
        elif all(provenance[k]["status"] == "independent" for k in candidate["cases"]):
            item["confirmation"] = "complete"
        else:
            item["confirmation"] = "unverified"
        if missing:
            item.update(missing=missing, score=None, objectives=[])
            if "margins" in item:
                item["observed_margins"] = item["margins"]
                item["margins"] = {k: v for k, v in item["margins"].items() if v < 0}
            if item.get("status") != "infeasible":
                item["status"] = "unconfirmed"
        item["feasibility"] = _feasibility(item)
        item["independent_feasibility"] = _independent_feasibility(item, provenance)
        verified.append(item)
    _changes_from_base(verified, predictions={v["id"]: v for v in previous["candidates"]})
    best, front = ranking([v for v in verified if v["confirmation"] == "complete"])
    result = dict(
        independent_comparison=dict(
            best=best, front=front,
            physical_comparison=_comparison(verified, "predicted_feasibility", "independent_feasibility"),
            **_comparison(verified, "predicted_status", "independent_feasibility"),
        ),
        **_summary(verified, "reference", idx),
        provenance=provenance,
        criteria=plan,
        criteria_source="replacement" if "criteria" in request else (
            "original" if "plan_digest" in idx else "unverified_original"
        ),
        predicted_best=previous["best"],
        physical_comparison=_comparison(verified, "predicted_feasibility"),
        **_comparison(verified, "predicted_status"),
        confirmation_counts=dict(Counter(r["confirmation"] for r in verified)),
        predicted_counts=previous.get("counts", {}),
        incomplete=sum(r["confirmation"] != "complete" for r in verified),
        **reference_metrics(discrepancies, provenance),
        errors=discrepancies,
    )
    save(output_dir(out) / "summary.json", result)
    return result
