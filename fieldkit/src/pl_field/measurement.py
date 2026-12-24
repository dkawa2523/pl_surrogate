"""Postprocess saved predictions or independently sampled fields."""

from pathlib import Path

import torch

from .data import (
    Sample,
    arrays,
    check_keys,
    load,
    output_dir,
    read_truth,
    save,
    spec_from,
    vector,
)
from .design import reassess
from .inference import stored_fields, stored_sample
from .observables import OBSERVATION_KEYS, observe
from .physics import evaluate_physics


def _external(folder):
    obj = load(folder / "fields.json")
    check_keys(obj, {"grid", "targets", "measure", "masks", "units", "cases"}, "external field")
    spec = spec_from(obj)
    x, y = (vector(spec["grid"][k], k, 2) for k in ("x", "y"))
    for row in obj["cases"]:
        check_keys(row, {"id", "times", "fields", "maps"}, "external sample")
        t = vector(row.get("times", [0.0]), "times")
        raw = {}
        maps = arrays(row.get("maps", {}), folder)
        if set(maps) != set(spec.get("units", {})):
            raise ValueError("declare units for every external map")
        for k, a in maps.items():
            q = torch.tensor(a, dtype=x.dtype)
            if (
                q.shape not in ((len(y), len(x)), (len(t), len(y), len(x)))
                or not torch.isfinite(q).all()
            ):
                raise ValueError(f"invalid external map {k}")
            raw[k] = q.expand(len(t), -1, -1)
        for mask in spec.get("masks", {}).values():
            if mask not in raw or not ((raw[mask] == 0) | (raw[mask] == 1)).all():
                raise ValueError(f"expected binary external mask {mask}")
        s = Sample(row["id"], x, y, t, raw, [], {"timed": "times" in row}, "")
        yield spec, s, read_truth(s, spec, row["fields"], folder)


def _saved(folder, index):
    spec = index["spec"]
    for item in index["cases"]:
        yield spec, stored_sample(folder, item, spec), stored_fields(folder, item, spec)


def measure(results, source, out):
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
    idx = {} if external else load(folder / "index.json")
    records = _external(folder) if external else _saved(folder, idx)
    result = dict(
        stage="measurement",
        origin=idx.get("stage", "external"),
        request=request,
        cases={},
    )
    if "criteria" in request:
        if external:
            raise ValueError("new criteria require saved search results")
        result["design"] = reassess(folder, idx, request["criteria"])
        if not rules and not request.get("physics"):
            result["cases"] = {item["id"]: {} for item in idx["cases"]}
            records = []
            spec = idx["spec"]
    if idx:
        result.update(model=idx["model"], weight_id=idx["weight_id"])
    for spec, s, fields in records:
        if not isinstance(s.id, str) or not s.id or s.id in result["cases"]:
            raise ValueError("missing or duplicate case id")
        outputs = {}
        for name, rule in rules.items():
            check_keys(rule, OBSERVATION_KEYS, "observation")
            outputs[name] = observe(spec, s, fields, rule)
        result["cases"][s.id] = outputs
        if request.get("physics"):
            terms = [{"measure": spec.get("measure", "cartesian"), **t} for t in request["physics"]]
            _, report = evaluate_physics(terms, fields, s.raw, s.x, s.y, s.t)
            result.setdefault("physics", {})[s.id] = report
    if not result["cases"]:
        raise ValueError("no field cases")
    result.update(
        targets=spec["targets"],
        measure=spec.get("measure", "cartesian"),
        grid=spec["grid"],
    )
    save(output_dir(out) / "summary.json", result)
    return result
