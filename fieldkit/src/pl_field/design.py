"""Compare and independently confirm designs, including re-use without a predictor."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .criteria import assess, ranking, validate_criteria
from .data import (
    arrays, case_layout, check_keys, file_digest, input_times, load, output_dir,
    partitions, resolved_inputs, save, spec_from, split_identity, trajectory_inputs, vector,
)
from .metrics import errors, reference_metrics
from .observables import observation_frames, with_quadrature
from .results import model_source, paired_case, reference_rows, stored_case
from .table import read_task


def _summary_matches(summary, index):
    return "summary_digest" not in index or json_digest(summary) == index["summary_digest"]


def can_rank_designs(summary, *, index=None):
    """Check selection for automatic prediction ranking, optionally pairing a saved search index."""
    model = summary.get("model")
    if not (summary.get("stage") == "design" and not summary.get("train_only")
            and isinstance(model, str) and model and summary.get("selected") == model):
        return False
    if index is None:
        return True
    keys = ("stage", "model", "selected", "train_only", "model_digest", "weight_id", "plan_digest")
    return all(summary.get(k) == index.get(k) for k in keys) and _summary_matches(summary, index)


def design_summary(items, stage, source):
    # Selection applies to the whole prediction run, including screening for near misses.
    # A reference ranking depends on the measured fields, never on the chosen predictor.
    best, front = ranking(items) if stage == "reference" or can_rank_designs(source) else (None, [])
    return {
        "stage": stage,
        **model_source(source),
        "best": best,
        "front": front,
        "candidates": items,
        "counts": dict(Counter(i["status"] for i in items)),
    }


# Keep the published decision for confirmations and archives without frame comparisons.
_INPUT_EVIDENCE = (
    "outside", "physical_input_changed", "model_input_changed", "identifiable",
    "indistinguishable_loads", "same_input_as", "same_input_as_base", "inactive",
    "individual_unavailable", "joint_input_changed", "joint_unavailable",
)


def decision_frames(sample, plan):
    frames = set()
    for kind in ("objectives", "constraints"):
        for rule in plan.get(kind, ()):
            try:
                frames.update(observation_frames(sample, rule))
            except ValueError:
                # assess records unavailable observations and prevents ranking.
                continue
    return frames


def input_decisions(comparisons, frames):
    """Apply the same per-load visibility rule on first scoring and on saved fields."""
    results, groups = {}, {}
    order = {load: sorted(indices) for load, indices in frames.items()}
    for label, data in comparisons.items():
        hidden = set()

        def visible(changes):
            if not changes:
                return None  # No physical change.
            blind = {load for load, trials in changes.items() if any(map(frames[load].isdisjoint, trials))}
            hidden.update(blind)
            return len(blind) < len(changes)

        changed = visible(data["base"])
        result = dict(physical_input_changed=changed is not None, model_input_changed=bool(changed),
                      inactive=[k for k, v in data["controls"].items() if visible(v) is False],
                      identifiable=True, indistinguishable_loads=hidden)
        if changed is False:
            result["same_input_as_base"] = True
        if "individual_unavailable" in data:
            result["individual_unavailable"] = data["individual_unavailable"]
            if "joint_unavailable" in data:
                result["joint_unavailable"] = data["joint_unavailable"]
            result["joint_input_changed"] = visible(data.get("joint"))
            result["identifiable"] = result["joint_input_changed"] is True
        results[label] = result
        for load, inputs in data["inputs"].items():
            for kind in ("frames", "nearby"):
                for keys in inputs.get(kind, ()):
                    key = tuple(keys[i] for i in order[load])
                    group = groups.setdefault((load, key), {"frames": [], "nearby": []})
                    group[kind].append((label, inputs["physical"]))
    # Two variants close to a third placement need not be close to each other.
    for (load, _), group in groups.items():
        native, nearby = group["frames"], group["nearby"]
        if not native:
            continue
        for candidates, peers in ((native, native + nearby), (nearby, native)):
            first, initial = peers[0]
            other = next((c for c, physical in peers if physical != initial), None)
            for label, physical in candidates:
                peer = other if physical == initial else first
                if peer is not None:
                    results[label]["same_input_as"] = peer
                    results[label]["indistinguishable_loads"].add(load)
    for result in results.values():
        if hidden := result.pop("indistinguishable_loads"):
            result.update(identifiable=False, indistinguishable_loads=sorted(hidden))
    return results


def design_status(item, plan, source):
    if item["feasibility"] == "feasible":
        if not item["identifiable"]:
            return "indistinguishable"
        if item["outside"] and not plan.get("allow_outside"):
            return "outside"
        if source.get("train_only"):
            return "unvalidated"
    return item["feasibility"]


def assess_prediction(item, plan, spec, loads):
    item.update(assess(plan, spec, loads))
    item["feasibility"] = item["status"]


def changes_from_base(items, baseline=None, predictions=None):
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


def load_id(design, row):
    return design + "/" + row["id"]


def design_criteria(spec, plan, *, legacy=False):
    return {k: [with_quadrature(spec, r, legacy=legacy) for r in plan[k]]
            for k in ("objectives", "constraints") if k in plan}


def saved_design(folder, index, request, record):
    """Return the criteria and predictions used together for comparison."""
    if index["stage"] != "design":
        raise ValueError("new criteria require saved search results")
    summary = load(folder / "summary.json")
    source = model_source(index)
    # Losing the training mode would enable recommendations on reassessment.
    for key in (source.keys() & summary.keys()) | {"train_only", "physics_skipped"}:
        if summary.get(key) != source.get(key):
            raise ValueError(f"design summary and index disagree on {key}")
    digest = index.get("plan_digest")
    if digest != summary.get("plan_digest") or (digest and file_digest(folder / "plan.json") != digest):
        raise ValueError("design plan, summary and index disagree; pass new criteria separately")
    original = load(folder / "plan.json")
    if source.get("physics_skipped", False) != (original.get("physics") == []):
        raise ValueError("design plan and index disagree on skipped physics checks")
    entries = {e["id"]: e for e in index["cases"]}
    expected = set()
    for candidate in summary["candidates"]:
        if "cases" not in candidate:
            continue  # input or prediction failed before any field was saved
        ids = candidate["cases"]
        loads = {load_id(candidate["id"], row) for row in original["cases"]}
        if not loads or len(ids) != len(loads) or set(ids) != loads or expected & loads:
            raise ValueError(f"{candidate['id']}: inconsistent design loads")
        if ("criteria" not in request and "feasibility" in candidate
                and candidate["status"] != design_status(candidate, original, source)):
            raise ValueError(f"{candidate['id']}: inconsistent saved design status")
        expected.update(loads)
    if expected != entries.keys() or len(entries) != len(index["cases"]):
        raise ValueError("design loads do not match the saved field index")
    if not _summary_matches(summary, index):
        raise ValueError("saved design summary differs from index")
    if "criteria" not in request:
        # A partial confirmation needs only the predictions paired to later labels.
        criteria = design_criteria(index["spec"], original, legacy=True)
        for item in summary["candidates"]:
            if "cases" in item:
                record(criteria, item, None)
        return criteria, summary
    criteria = request["criteria"]
    check_keys(criteria, {"objectives", "constraints"}, "criteria")
    spec = index["spec"]
    validate_criteria(spec, criteria)
    criteria = design_criteria(spec, criteria)
    plan = {**criteria, "allow_outside": original.get("allow_outside", False)}
    comparisons = index.get("frame_inputs")
    if "frame_inputs_digest" in summary or comparisons is not None:
        if comparisons is None or json_digest(comparisons) != summary.get("frame_inputs_digest"):
            raise ValueError("saved frame inputs differ from design summary")
    decisions = None
    items = []
    for old in summary["candidates"]:
        if "cases" not in old:
            items.append(old)
            continue
        if "identifiable" not in old:
            raise ValueError("reassessment requires 0.2 design metadata")
        item = {k: old[k] for k in ("id", "cases", "changes", "confirmation", "outside") if k in old}
        loads = [stored_case(folder, entries[k], spec) for k in item["cases"]]
        if comparisons is None:
            item.update({k: old[k] for k in _INPUT_EVIDENCE if k in old})
        else:
            if decisions is None:
                # Design changes cannot alter the clock of a load.
                frames = {s.id.split("/", 1)[1]: decision_frames(s, plan) for s, _ in loads}
                decisions = input_decisions(comparisons, frames)
            item.update(decisions[item["id"]])
        assess_prediction(item, plan, spec, loads)
        item["status"] = design_status(item, plan, source)
        record(criteria, item, loads)
        del loads
        items.append(item)
    changes_from_base(items)
    return criteria, design_summary(items, "design", index)


def json_digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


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
    verified = not digest or digest == json_digest(split_identity(task, training_root))
    axes, layouts, _ = case_layout(spec)
    clock = next(iter(index.get("cases", ())), None)
    first = split["train"][0]
    signals = first.get("signals", {}).keys()

    def key(row, folder):
        row = resolved_inputs(spec, row)
        waves = row.get("signals", {})
        maps = arrays(row.get("maps", {}), folder)
        supplied = row.get("conditions", {}).keys() | maps.keys()
        if (waves.keys() != signals or supplied != spec.get("units", {}).keys()
                or bool(row.get("geometry")) != bool(first.get("geometry"))):
            return None  # Some training inputs were optional for this predictor.
        t, _, _ = input_times(spec, row, vector(row.get("times", [0.]), "times"), clock)
        identity, _, _ = trajectory_inputs(spec, row, maps, axes, layouts, t)
        return identity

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
    root = Path(source).parent
    idx = load(folder / "index.json")
    spec = idx["spec"]
    request = read_task(source)
    check_keys(request, {"cases", "targets", "criteria", "provenance", "surface"}, "confirmation")
    pending = reference_rows(idx, request, root)
    discrepancies = {}
    provenance = {}
    verified = []

    def verify(plan, candidate, loads):
        # Only this candidate's references must coexist to evaluate all its loads.
        present, missing = [], []
        for i, key in enumerate(candidate["cases"]):
            if key not in pending:
                missing.append(key)
                continue
            loaded = None if loads is None else loads[i]
            s, fields, truth, origin, _ = paired_case(folder, spec, root, pending.pop(key), loaded)
            if not origin["units_checked"]:
                raise ValueError(f"{key}: confirm requires known matching units for the reference fields in targets")
            provenance[key] = origin
            discrepancies[key] = {"errors": errors(spec, s, fields, truth)}
            present.append((s, truth))
        item = {
            "id": candidate["id"],
            "predicted_status": candidate["status"],
            "predicted_feasibility": _feasibility(candidate),
            "predicted_score": candidate["score"],
            **{k: candidate[k] for k in _INPUT_EVIDENCE if k in candidate},
        }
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

    plan, previous = saved_design(folder, idx, request, verify)
    changes_from_base(verified, predictions={v["id"]: v for v in previous["candidates"]})
    best, front = ranking([v for v in verified if v["confirmation"] == "complete"])
    result = dict(
        independent_comparison=dict(
            best=best, front=front,
            physical_comparison=_comparison(verified, "predicted_feasibility", "independent_feasibility"),
            **_comparison(verified, "predicted_status", "independent_feasibility"),
        ),
        **design_summary(verified, "reference", idx),
        **({"surface_checked": "surface" in request} if "surface" in spec else {}),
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
        **reference_metrics(spec, discrepancies, provenance),
        errors={k: v["errors"] for k, v in discrepancies.items()},
    )
    save(output_dir(out) / "summary.json", result)
    return result
