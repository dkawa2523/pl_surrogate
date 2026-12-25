"""Change actual assemblies and commands, not features or predicted fields."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from .criteria import assess, ranking, validate_criteria
from .data import arrays, check_keys, file_digest, load, output_dir, rows, save
from .inference import Predictor, model_source, pair_results, prediction_spec, save_fields, stored_case
from .metrics import errors, summarize
from .models import design_inputs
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
    for key in keys:
        index = int(key) if isinstance(parent, list) and key.isdigit() else key
        if isinstance(parent, list) and not isinstance(index, int):
            raise ValueError(f"expected numeric index in {path}")
        container = parent
        parent = container[index]
    container[index] = deepcopy(value)


def _gap_rules(case):
    return {
        tuple(sorted((link["a"], link["b"]))): (
            link.get("min_gap"),
            link.get("max_gap"),
        )
        for link in case.get("geometry", {}).get("links", [])
        if "min_gap" in link or "max_gap" in link
    }


def _effective(p, samples):
    digest = sha256()
    for s in samples:
        values = design_inputs(p.model, s, p.stats).numpy()
        values[values == 0] = 0  # signed zeros are the same model input
        digest.update(values)
    return digest.digest()


def _invisible(p, base, change, trial, actual, root, assemblies):
    # Detect an ignored design freedom even if another one changes the inputs.
    invisible = []
    for key in change:
        alt = _trial(base, {path: v for path, v in change.items() if path != key}, assemblies)
        if alt == trial:
            continue
        try:
            other = [p.sample(r, root) for r in alt]
            key_without_change = _effective(p, other)
        except (KeyError, ValueError, FloatingPointError):
            continue  # this individual change cannot be made in isolation
        if key_without_change == actual:
            invisible.append(key)
    return invisible


def _trial(base, change, assemblies):
    trial = deepcopy(base)
    for r in trial:
        if "assembly" in change:
            assembly = assemblies[change["assembly"]]
            r["geometry"] = deepcopy(assembly["geometry"])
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
    if any("maps" in r for r in base) and (paths or variants) and not plan.get("fixed_maps"):
        if not variants or any("maps" not in a for a in variants.values()):
            raise ValueError(
                "declare fixed_maps=true for invariant maps or supply maps with every assembly"
            )
    for key, assembly in variants.items():
        check_keys(assembly, {"geometry", "maps"}, key)
        if not key or not isinstance(assembly.get("geometry"), dict):
            raise ValueError("each assembly needs a name and geometry")
        if "maps" in assembly:
            if plan.get("fixed_maps") or set(assembly["maps"]) != {r["id"] for r in base}:
                raise ValueError("provide one map per load and omit fixed_maps")
        for r in base:
            for k in ("min_gap", "bounds"):
                if assembly["geometry"].get(k) != r.get("geometry", {}).get(k):
                    raise ValueError(f"assembly cannot change {k}")
    return variants


def _bundle_maps(base, assemblies, root, folder):
    """Keep a single relative copy per distinct input file across candidate requests."""
    copies = {}

    def copy(ref):
        if not isinstance(ref, str):
            return ref
        if ref not in copies:
            # Copy numeric NPZ maps only, including variants skipped by a finite budget.
            maps = arrays(ref, root)
            if any(a.dtype.kind not in "biuf" or a.ndim not in (2, 3) for a in maps.values()):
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
        if "maps" in r:
            r["maps"] = copy(r["maps"])
    for a in assemblies.values():
        if "maps" in a:
            a["maps"] = {key: copy(v) for key, v in a["maps"].items()}


def _assess_prediction(item, plan, spec, loads):
    item.update(assess(plan, spec, loads))
    item["feasibility"] = item["status"]
    if item["status"] == "feasible":
        if not item["identifiable"]:
            item["status"] = "indistinguishable"
        elif item["outside"] and not plan.get("allow_outside"):
            item["status"] = "outside"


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
    if "criteria" not in request:
        # A partial confirmation needs only the predictions paired to later labels.
        criteria = {k: original[k] for k in ("objectives", "constraints") if k in original}
        return criteria, summary
    criteria = request["criteria"]
    check_keys(criteria, {"objectives", "constraints"}, "criteria")
    spec = index["spec"]
    validate_criteria(spec, criteria)
    plan = {**criteria, "allow_outside": original.get("allow_outside", False)}
    entries = {e["id"]: e for e in index["cases"]}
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
                "identifiable",
                "same_input_as",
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
    return criteria, _summary(items, "design", index)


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
    for r in base:
        if any(ch.get("kind") == "observed" for ch in r.get("signals", {}).values()):
            raise ValueError("design cannot require future observations")
        sample = p.sample(r, root)
        # Fail before search if model or criterion is not applicable to this task.
        fields, _ = p.forward(sample)
        if extra_masks - sample.raw.keys():
            raise ValueError("unknown criterion mask")
        assess(plan, p.spec, [(sample, fields)])
        for path in plan.get("variables", {}):
            _replace(deepcopy(r), path, 0)
    folder = output_dir(out)
    _bundle_maps(base, assemblies, root, folder)
    root = folder
    requests, entries, items = [], [], []
    inputs_seen = {}
    for i, change in enumerate(_proposals(plan)):
        label = f"d{i:06}"
        item = {"id": label, "changes": change}
        items.append(item)
        trial = _trial(base, change, assemblies)
        cases = [dict(r, id=label + "/" + r["id"]) for r in trial]
        try:
            if any(_gap_rules(r) != _gap_rules(b) for r, b in zip(trial, base)):
                raise ValueError("design cannot change the specified pair clearance limits")
            samples = [p.sample(r, root) for r in cases]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            item.update(status="invalid_input", reason=str(exc))
            continue
        try:
            key = _effective(p, samples)
            invisible = _invisible(p, base, change, trial, key, root, assemblies)
            predictions = [p.forward(s) for s in samples]
            outside = sorted(set().union(*(m["outside"] for _, m in predictions)))
            item.update(
                outside=outside,
                inactive=invisible,
                identifiable=not invisible,
                confirmation="pending",
            )
            _assess_prediction(
                item, plan, p.spec, [(s, f) for s, (f, _) in zip(samples, predictions)]
            )
        except (ValueError, FloatingPointError, KeyError) as exc:
            item.update(status="unassessed", reason=str(exc))
            continue
        inputs_seen.setdefault(key, []).append(item)
        item["cases"] = [s.id for s in samples]
        for r, s, (f, meta) in zip(cases, samples, predictions, strict=True):
            meta["conditions"] = r.get("conditions", {})
            # A removed role can make a criterion unavailable. Keep the other evidence.
            masks = extra_masks & s.raw.keys()
            entries.append(save_fields(folder, len(entries), f, meta, s, p.spec, masks))
            requests.append(r)
    # A repeated draw of the same design must share any ambiguity found later.
    for group in inputs_seen.values():
        first = group[0]
        other = next((c for c in group if c["changes"] != first["changes"]), None)
        if other is None:
            continue
        for candidate in group:
            peer = other if candidate["changes"] == first["changes"] else first
            candidate.update(identifiable=False, same_input_as=peer["id"])
            if candidate["feasibility"] == "feasible":
                candidate["status"] = "indistinguishable"
    result = _summary(items, "design", p.source)
    save(folder / "plan.json", plan)
    result["plan_digest"] = file_digest(folder / "plan.json")
    save(folder / "requests.json", {"cases": requests})
    save(
        folder / "index.json",
        dict(
            stage="design",
            plan_digest=result["plan_digest"],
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


def _comparison(verified, predicted):
    """Include a proven violation even when some reference loads are missing."""
    comparable = 0
    false_accepts, missed = [], []
    for item in verified:
        pred, ref = item[predicted], item["feasibility"]
        if pred not in ("feasible", "infeasible") or ref == "unknown":
            continue
        comparable += 1
        if pred == "feasible" and ref == "infeasible":
            false_accepts.append(item["id"])
        elif pred == "infeasible" and ref == "feasible":
            missed.append(item["id"])
    return dict(comparable=comparable, false_accepts=false_accepts, missed=missed)


def confirm(folder, source, out):
    """Recompute identical criteria on independent reference fields for whole designs."""
    folder = Path(folder)
    idx = load(folder / "index.json")
    spec = idx["spec"]
    request = read_task(source)
    check_keys(request, {"cases", "criteria"}, "confirmation")
    plan, previous = saved_design(folder, idx, request)
    paired = {}
    discrepancies = {}
    for s, fields, truth in pair_results(folder, idx, request, Path(source).parent):
        paired[s.id] = (s, truth)
        discrepancies[s.id] = errors(spec, s, fields, truth)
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
            **{k: candidate[k] for k in ("outside", "identifiable") if k in candidate},
        }
        present = [paired[k] for k in candidate["cases"] if k in paired]
        if present:
            item.update(assess(plan, spec, present))
        partial = missing or item.get("reasons")
        item["confirmation"] = "none" if not present else ("partial" if partial else "complete")
        if missing:
            item.update(missing=missing, score=None, objectives=[])
            if "margins" in item:
                item["observed_margins"] = item["margins"]
                item["margins"] = {k: v for k, v in item["margins"].items() if v < 0}
            if item.get("status") != "infeasible":
                item["status"] = "unconfirmed"
        item["feasibility"] = _feasibility(item)
        verified.append(item)
    result = _summary(verified, "reference", idx)
    result.update(
        criteria=plan,
        criteria_source="replacement" if "criteria" in request else (
            "original" if "plan_digest" in idx else "unverified_original"
        ),
        predicted_best=previous["best"],
        physical_comparison=_comparison(verified, "predicted_feasibility"),
        **_comparison(verified, "predicted_status"),
        incomplete=sum(r["confirmation"] != "complete" for r in verified),
        metrics=summarize(discrepancies.values()),
        errors=discrepancies,
    )
    save(output_dir(out) / "summary.json", result)
    return result
