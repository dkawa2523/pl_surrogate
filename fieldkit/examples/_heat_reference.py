"""Check the two examples' physical assumptions before solving any heat balance."""

import json

from pl_field import can_rank_designs, training_usage


def shortlist(summary, index):
    """Check the leading pair and probe promising or borderline rejected designs."""
    if not can_rank_designs(summary, index=index):
        raise ValueError("automatic screening requires the validation winner and matching search files. "
                         "Check the search directory or omit --screen to check all designs")
    inputs = {r["id"]: r["input_id"] for r in index["cases"]}
    distinct = {}
    for c in summary["candidates"]:
        if (c["status"] in ("feasible", "infeasible") and c["identifiable"]
                and not c["outside"] and c["score"] is not None):
            distinct.setdefault(tuple(inputs[k] for k in c["cases"]), c)
    ranked = sorted(distinct.values(), key=lambda c: c["score"])
    feasible = [c for c in ranked if c["status"] == "feasible"]
    rejected = [c for c in ranked if c["status"] == "infeasible"]
    chosen = feasible[:2] + rejected[:1]
    if len(rejected) > 1:
        chosen.append(min(rejected[1:], key=lambda c: abs(c["margins"]["constraints.0"])))
    return chosen


def reference_inputs(folder, design, problem, source, screen):
    """Select whole designs using predictions only, then check the issued commands."""
    requests = json.loads((design / "requests.json").read_bytes())["cases"]
    index = json.loads((design / "index.json").read_bytes())
    if screen:
        chosen = shortlist(json.loads((design / "summary.json").read_bytes()), index)
        for item in chosen:
            print(item["id"], item["changes"], item["status"], item["margins"])
        needed = {key for item in chosen for key in item["cases"]}
        requests = [r for r in requests if r["id"] in needed]
        if len(requests) != len(needed) or {r["id"] for r in requests} != needed:
            raise ValueError("screen requires every selected load exactly once")
    if not requests:
        raise ValueError("no load requests")
    return requests, provenance(folder, index, requests, problem, source)


def provenance(folder, index, requests, problem, source):
    spec = index["spec"]
    if (any(spec.get(k) != v for k, v in problem.items())
            or spec.get("surface") != problem.get("surface") or spec.get("measure", "cartesian") != "cartesian"):
        raise ValueError("reference requires the specified grid, units and terminal assignment")
    channels = spec.get("signal_options", {}).get("channels", {})
    entries = {r["id"]: r for r in index["cases"]}
    for row in requests:
        entry = entries[row["id"]]
        commands = entry.get("realized") or {}
        if entry["times"] != row["times"] or commands.keys() != row["signals"].keys():
            raise ValueError("reference requires the issued times and commands")
        for name, signal in row["signals"].items():
            actual = commands[name]
            # The independent solvers expect self-contained watt commands.
            signal.setdefault("unit", channels.get(name, {}).get("unit"))
            if (actual["kind"] != "command" or actual["interpolation"] != "step" or actual["tau"]
                    or actual["time"] != signal["time"] or actual["unit"] != "W" or signal["unit"] != "W"
                    or actual["value"] != signal["value"] or actual["drive"] != signal["value"]):
                raise ValueError("reference requires the issued step commands without lag")
    train = folder / "train.json"
    usage = training_usage(index, requests, train) if train.exists() else {}
    origins = {}
    for row in requests:
        key = row["id"]
        origins[key] = dict(source=source, derived_from_prediction=False)
        if key in usage:
            origins[key]["used_for_training_or_tuning"] = usage[key]
    return origins
