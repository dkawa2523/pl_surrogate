"""Postprocess saved predictions or independently sampled fields."""

from pathlib import Path

from .data import (
    arrays,
    check_keys,
    field_sample,
    load,
    output_dir,
    physics_terms,
    truth_fields,
    save,
    spec_from,
)
from .design import saved_design
from .inference import model_source, stored_case
from .observables import observe_fields
from .physics import evaluate_sample


def _external(folder):
    obj = load(folder / "fields.json")
    check_keys(obj, {"grid", "targets", "measure", "masks", "units", "cases"}, "external field")
    spec = spec_from(obj)
    for row in obj["cases"]:
        check_keys(row, {"id", "times", "origin_time", "grid", "fields", "maps"}, "external sample")
        maps = arrays(row.get("maps", {}), folder)
        if set(maps) != set(spec.get("units", {})):
            raise ValueError("declare units for every external map")
        fields = arrays(row["fields"], folder)
        s = field_sample(spec, row, maps, timed="times" in row, external_fields=fields)
        yield spec, s, truth_fields(s, spec, fields)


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
    cropped = {e["id"] for e in idx.get("cases", ())
               if "physics_times" in e and e["physics_times"] != e["times"]}
    result = dict(
        stage="measurement",
        origin=idx.get("stage", "external"),
        request=request,
        cases={},
    )

    def record(spec, s, fields):
        if not isinstance(s.id, str) or not s.id or s.id in result["cases"]:
            raise ValueError("missing or duplicate case id")
        if s.query_grid is not None:
            result.setdefault("case_grids", {})[s.id] = s.query_grid
        if s.signature["timed"]:
            result.setdefault("times", {})[s.id] = s.t.tolist()
        result["cases"][s.id] = observe_fields(spec, s, fields, rules)
        if request.get("physics"):
            terms = physics_terms(spec, request["physics"])
            _, report = evaluate_sample(terms, fields, s, spec, external=external, cropped=s.id in cropped)
            result.setdefault("physics", {})[s.id] = report

    if external:
        if "criteria" in request:
            raise ValueError("new criteria require saved search results")
        for spec, s, fields in _external(folder):
            record(spec, s, fields)
    else:
        spec = idx["spec"]
        result.update(model_source(idx))

        if "criteria" in request:
            _, result["design"] = saved_design(folder, idx, request, record)
        else:
            for item in idx["cases"]:
                record(spec, *stored_case(folder, item, spec))
    if not result["cases"]:
        raise ValueError("no field cases")
    result.update(
        targets=spec["targets"],
        measure=spec.get("measure", "cartesian"),
        grid=spec["grid"],
    )
    save(output_dir(out) / "summary.json", result)
    return result
