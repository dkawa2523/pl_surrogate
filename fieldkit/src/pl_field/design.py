"""Change actual assemblies and commands, not features or predicted fields."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from .criteria import assess, ranking, validate_criteria
from .data import case_data, check_keys, load, output_dir, read_truth, rows, save
from .inference import Predictor, save_fields, stored_fields
from .metrics import errors, summarize
from .signals import realize_signals
from .table import read_task


def _replace(row, path, value):
    # Only user-designated physical parameters can change.
    keys = path.split(".")
    if keys[0] not in {"geometry", "signals", "conditions"} or len(keys) < 2:
        raise ValueError(f"invalid design path: {path}")
    if keys[0] == "signals" and (len(keys) < 3 or keys[2] not in {"time", "value"}):
        raise ValueError("only command time and value may vary")
    if keys[0] == "geometry" and keys[1] not in {"parts", "links", "background", "terminals"}:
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
        tuple(sorted((link["a"], link["b"]))): (link.get("min_gap"), link.get("max_gap"))
        for link in case.get("geometry", {}).get("links", [])
        if "min_gap" in link or "max_gap" in link
    }


def _effective(samples):
    digest = sha256()
    for s in samples:
        digest.update(s.tensor().numpy().tobytes())
    return digest.digest()


def _invisible(p, base, change, samples, root):
    # Detect an ignored design freedom even if another one changes the inputs.
    invisible = []
    actual = _effective(samples)
    actual_rows = _trial(base, change)
    for key in change:
        alt = _trial(base, {path: v for path, v in change.items() if path != key})
        if alt == actual_rows:
            continue
        try:
            other = [p.sample(r, root) for r in alt]
        except (KeyError, ValueError):
            continue  # this individual change cannot be made in isolation
        if _effective(other) == actual:
            invisible.append(key)
    return invisible


def _trial(base, change):
    trial = deepcopy(base)
    for r in trial:
        for path, v in change.items():
            _replace(r, path, v)
    return trial


def _proposals(plan):
    space = plan.get("variables", {})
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


def _summary(items, stage):
    best, front = ranking(items)
    return {
        "stage": stage,
        "best": best,
        "front": front,
        "candidates": items,
        "counts": dict(Counter(i["status"] for i in items)),
    }


def search(run, source, out, *, model=None):
    p = Predictor(run, model)
    plan = read_task(source)
    root = Path(source).resolve().parent
    check_keys(
        plan,
        {"variables", "budget", "cases", "constraints", "objectives", "seed", "allow_outside"},
        "design",
    )
    if type(plan.get("allow_outside", False)) is not bool:
        raise ValueError("allow_outside must be boolean")
    validate_criteria(p.spec, plan)
    base = list(rows(plan))
    for r in base:
        if any(ch.get("kind") == "observed" for ch in r.get("signals", {}).values()):
            raise ValueError("design cannot require future observations")
        if isinstance(r.get("maps"), str):
            r["maps"] = str((root / r["maps"]).resolve())
        sample = p.sample(r, root)
        # Fail before search if model or criterion is not applicable to this task.
        fields, _ = p.forward(sample)
        assess(plan, p.spec, [(sample, fields)])
        for path in plan.get("variables", {}):
            _replace(deepcopy(r), path, 0)
    folder = output_dir(out)
    requests, entries, items = [], [], []
    inputs_seen = {}
    for i, change in enumerate(_proposals(plan)):
        label = f"d{i:06}"
        item = {"id": label, "changes": change}
        items.append(item)
        trial = _trial(base, change)
        for r in trial:
            r["id"] = label + "/" + r["id"]
        try:
            if any(_gap_rules(r) != _gap_rules(b) for r, b in zip(trial, base)):
                raise ValueError("design cannot change the specified pair clearance limits")
            samples = [p.sample(r, root) for r in trial]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            item.update(status="invalid_input", reason=str(exc))
            continue
        try:
            invisible = _invisible(p, base, change, samples, root)
            predictions = [p.forward(s) for s in samples]
            outside = sorted(set().union(*(m["outside"] for _, m in predictions)))
            item.update(assess(plan, p.spec, [(s, f) for s, (f, _) in zip(samples, predictions)]))
            item["outside"] = outside
            if outside and not plan.get("allow_outside") and item["status"] == "feasible":
                item["status"] = "outside"
        except (ValueError, FloatingPointError, KeyError) as exc:
            item.update(status="unassessed", reason=str(exc))
            continue
        if invisible and item["status"] == "feasible":
            item.update(status="indistinguishable", inactive=invisible)
        key = _effective(samples)
        previous = inputs_seen.setdefault(key, item)
        if change != previous["changes"]:
            for candidate, other in ((previous, item), (item, previous)):
                if candidate["status"] in {"feasible", "outside", "indistinguishable"}:
                    candidate.update(status="indistinguishable", same_input_as=other["id"])
        item["cases"] = [s.id for s in samples]
        for r, (f, meta) in zip(trial, predictions):
            meta["realized"] = realize_signals(
                r.get("signals", {}), p.spec.get("signal_options", {})
            )
            entries.append(save_fields(folder, len(entries), f, meta))
            requests.append(r)
    result = _summary(items, "design")
    save(folder / "requests.json", {"cases": requests})
    save(
        folder / "index.json",
        dict(stage="design", model=p.label, weight_id=p.weight_id, spec=p.spec, cases=entries),
    )
    save(folder / "plan.json", plan)
    save(folder / "summary.json", result)
    return result


def confirm(folder, source, out):
    """Recompute identical criteria on independent reference fields for whole designs."""
    folder = Path(folder)
    idx = load(folder / "index.json")
    spec = idx["spec"]
    plan = load(folder / "plan.json")
    previous = load(folder / "summary.json")
    entries = {e["id"]: e for e in idx["cases"]}
    paired = {}
    discrepancies = {}
    for r in rows(read_task(source), training=True):
        s = case_data(spec, r, Path(source).parent)
        if s.id not in entries or entries[s.id]["input_id"] != s.fingerprint:
            raise ValueError(f"{s.id}: unknown or changed design/load/time")
        truth = read_truth(s, spec, r["truth"], Path(source).parent)
        paired[s.id] = (s, truth)
        discrepancies[s.id] = errors(spec, s, stored_fields(folder, entries[s.id], spec), truth)
    verified = []
    for candidate in previous["candidates"]:
        if "cases" not in candidate:
            continue
        missing = [k for k in candidate["cases"] if k not in paired]
        item = {
            "id": candidate["id"],
            "predicted_status": candidate["status"],
            "predicted_score": candidate["score"],
        }
        if missing:
            item.update(status="unconfirmed", missing=missing)
        else:
            try:
                item.update(assess(plan, spec, [paired[k] for k in candidate["cases"]]))
            except (ValueError, KeyError) as exc:
                item.update(status="unassessed", reason=str(exc))
        verified.append(item)
    result = _summary(verified, "reference")
    result.update(
        predicted_best=previous["best"],
        metrics=summarize(discrepancies.values()),
        errors=discrepancies,
        false_accepts=[
            a["id"]
            for a in verified
            if a["predicted_status"] == "feasible" and a["status"] == "infeasible"
        ],
        missed=[
            a["id"]
            for a in verified
            if a["predicted_status"] == "infeasible" and a["status"] == "feasible"
        ],
    )
    save(output_dir(out) / "summary.json", result)
    return result
