"""Export raw inputs, persist physical fields and pair references independently of any predictor."""

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import torch

from .data import (
    PREDICTION, FilePath, arrays, case_data, case_layout, check_keys, field_sample,
    file_digest, file_identities, input_times, load, map_values, named_units, open_npz,
    physical_id, point_arrays, require_names, resolve_maps, save, saved_inputs,
    spec_from, staged_output, stream_digest, write_npz,
)
from .geometry import surface_frame
from .history import array_digest, legacy_id
from .metrics import assessment_labels
from .table import case_rows, read_task, rows


def layout_metadata(sample, spec):
    """Describe the actual cases and canonical arrays alongside the default grid."""
    layout = {}
    if "order" in spec["grid"]:
        layout["array_order"] = "".join(reversed(sample.axes))
    if sample.query_grid is not None:
        layout["grid"] = sample.query_grid
    return layout


def features(source: FilePath, out: FilePath):
    """Inspect actual arrays without the model, teacher files or fitted statistics."""
    obj = read_task(source)
    root = Path(source).parent
    cases = case_rows(obj, root, inputs_only=True)
    spec = spec_from(obj, inputs_only=True)
    layout = case_layout(spec)
    with staged_output(out) as folder:
        entries = []
        for i, row in enumerate(cases):
            sample = case_data(spec, row, root, layout=layout)
            if entries and entries[0].get("point_dimensions") != sample.signature.get("point_dimensions"):
                raise ValueError(f"{sample.id}: changed point input dimensions")
            name = f"features_{i:06}.npz"
            # Keep the documented time-first shape, including broadcast static inputs.
            write_npz(folder / name, {**sample.raw, **point_arrays(spec, sample)}, compressed=True)
            entry = dict(id=sample.id, times=sample.t.tolist(), file=name,
                         **layout_metadata(sample, spec), **sample.signature)
            if sample.origin_time is not None:
                entry["origin_time"] = sample.origin_time
            entries.append(entry)
            del sample
        if "targets" not in obj:
            del spec["targets"]
        result = dict(spec=spec, cases=entries)
        save(folder / "index.json", result)
    return result


def fit_files(info, *, validation=False):
    """Relative files for all candidates, given model.json or the fit summary."""
    models = info["models"]
    if not isinstance(models, dict) or not models or (
        info["selected"] is not None and info["selected"] not in models
    ):
        raise ValueError("invalid model selection")
    require_names(models, "model labels")
    root, detail = "model.json", "weights.npz"
    if validation:
        root = "summary.json"
        detail = "training.json" if info.get("train_only") else "validation.json"
    return [root, *(f"{label}/{detail}" for label in models)]


_PAIRING = "physical-v2"


def json_digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _prediction_tag(entry, spec):
    """Bind numerical support and its interpretation to the saved physical fields."""
    layout_keys = ("grid", "measure", "targets", "units", "masks", "teachers", "surface", "map_grids")
    case_keys = ("id", "input_id", "times", "timed", "conditions", "grid", "origin_time", "input_history")
    prefix = PREDICTION
    current = entry.get("pairing") == _PAIRING
    if current:
        prefix += b"2 "
        layout_keys += ("geometry_units", "drives", "differences", "reciprocals", "signal_options")
        case_keys += ("realized", "array_order", "physics_times")
    layout = {k: spec[k] for k in layout_keys if k in spec}
    case = {k: entry[k] for k in case_keys if k in entry}
    if current and "support" in entry:
        case["support_digest"] = entry["digests"]["support"]
    if "forecast_start" in entry:
        case.update(forecast_start=entry["forecast_start"], physics_times=entry.get("physics_times"))
    return prefix + json_digest([layout, case]).encode()


def model_source(index):
    """Carry recorded provenance only. Older results may not record selection."""
    keys = ("model", "selected", "model_digest", "weight_id", "volume_grid", "surface",
            "train_only", "physics_skipped", "initializations")
    result = {k: index[k] for k in keys if k in index}
    if "surface" in index.get("spec", {}):
        result["surface"] = index["spec"]["surface"]
    return result


def reference_identity(truth, regions):
    """Identify the submitted values and effective selection support independently."""
    identity = {} if truth is None else {"reference_digest": array_digest(truth)}
    if regions:
        # Absent, empty and partially covered masks have different meanings.
        missing = sorted(k for k, mask in regions.items() if mask is None)
        masks = {k: v for k, v in regions.items() if v is not None}
        identity["selection_digest"] = array_digest(masks, json.dumps(missing).encode(), dtype="?")
    return identity


def _prediction_digest(index):
    """Equal field archives can still have different applicability or evaluation records."""
    cases = [json_digest(case) for case in index["cases"]]
    return json_digest([model_source(index), index.get("selection_masks"), cases])


def save_prediction_index(folder, index):
    index["prediction_digest"] = _prediction_digest(index)
    save(folder / "index.json", index)


def predictions_match(index):
    # Previous indexes bind each field to its physical support only.
    return "prediction_digest" not in index or index["prediction_digest"] == _prediction_digest(index)


def load_prediction_index(folder):
    index = load(Path(folder) / "index.json")
    if not predictions_match(index):
        raise ValueError("saved predictions do not match model provenance in the prediction index")
    return index


def save_fields(folder, index, fields, meta, sample, spec, row, extra_masks):
    """Keep physical support independent of the current feature generator."""
    keys = set(spec.get("masks", {}).values()) | set(extra_masks) | set(sample.signature["maps"])
    keys.update(saved_inputs(spec, sample.raw))
    support = point_arrays(spec, sample)
    for key in sorted(keys):
        a = sample.raw[key]
        support[key] = (a[0] if a.stride(0) == 0 else a).numpy()
    meta.update(conditions=row.get("conditions", {}), pairing=_PAIRING, timed=sample.signature["timed"],
                file=f"fields_{index:06}.npz", digests={})
    if support:
        meta["support"] = f"support_{index:06}.npz"
        with (folder / meta["support"]).open("w+b") as handle:
            write_npz(handle, support, compressed=True)
            meta["digests"]["support"] = stream_digest(handle)
    # Hash the finished archives before releasing their handles.
    with (folder / meta["file"]).open("w+b") as handle:
        write_npz(handle, fields, comment=_prediction_tag(meta, spec))
        meta["digests"]["file"] = stream_digest(handle)
    return meta


def _local(folder, name):
    file = (Path(folder) / name).resolve()
    if not file.is_relative_to(Path(folder).resolve()):
        raise ValueError("result refers to files outside its directory")
    return file


def _asset(folder, entry, key):
    path = _local(folder, entry[key])
    # Earlier indexes may only have a physical tag, or no tag at all.
    if "digests" not in entry and entry.get("pairing") != _PAIRING:
        return path
    if entry.get("digests", {}).get(key) != file_digest(path):
        raise ValueError(f"{entry['id']}: saved {key} does not match the prediction index")
    return path


def stored_fields(folder, entry, spec, sample, *, keep=None):
    fields = {}
    with open_npz(_asset(folder, entry, "file")) as (values, tag):
        if (tag is not None or entry.get("pairing") == _PAIRING) and tag != _prediction_tag(entry, spec):
            raise ValueError(f"{sample.id}: saved field and physical metadata disagree")
        # Validate even unrequested quantities, releasing those arrays first.
        names = spec["targets"]
        for key in values.files:
            if key not in names:
                values[key]  # Check extra archive members without retaining them.
        if keep is not None:
            names = sorted(names, key=keep.__contains__)
        for k in names:
            value = torch.from_numpy(values[k])
            if tuple(value.shape) != sample.shape or value.is_complex() or torch.isinf(value).any():
                raise ValueError("invalid saved prediction")
            missing = torch.isnan(value)
            if missing.any() and (k not in sample.domains or not torch.equal(missing, ~sample.domains[k])):
                raise ValueError("invalid saved prediction")
            if keep is None or k in keep:
                fields[k] = value
            del value, missing
    return fields


def stored_sample(folder, entry, spec):
    if "support" in entry.get("digests", {}) and "support" not in entry:
        raise ValueError(f"{entry['id']}: missing saved support")
    maps = arrays(str(_asset(folder, entry, "support")), folder) if "support" in entry else {}
    return field_sample(spec, entry, maps, timed=entry.get("timed", len(entry["times"]) > 1),
                        fingerprint=entry["input_id"])


def stored_case(folder, entry, spec, *, keep=None):
    sample = stored_sample(folder, entry, spec)
    return sample, stored_fields(folder, entry, spec, sample, keep=keep)


def _provenance(entry, origin, surface_matched):
    """Validate one declaration before checking for conflicts across cases."""
    label = entry["id"] + ": provenance"
    flags = {"derived_from_prediction", "used_for_training_or_tuning"}
    check_keys(origin, flags | {"source"}, label)
    if "source" in origin and (not isinstance(origin["source"], str) or not origin["source"].strip()):
        raise ValueError(f"{label} requires a nonempty source")
    for key in flags & origin.keys():
        if type(origin[key]) is not bool:
            raise ValueError(f"{label}.{key} must be boolean")

    if origin.get("derived_from_prediction"):
        status = "self_reference"
    elif origin.get("used_for_training_or_tuning"):
        status = "reused"
    elif "source" in origin and flags <= origin.keys():
        status = "independent" if surface_matched else "surface_unverified"
    else:
        status = "unknown"
    return dict(origin, status=status, input_history=entry.get("input_history", "unverified"))


def _reference(pair, root, folder, fields, spec):
    """A prediction archive takes precedence over any declaration of independence."""
    entry, row, origin, checked = pair
    values = row["truth"]
    canonical = False
    if isinstance(values, str):
        path = Path(root) / values
        if path.samefile(_local(folder, entry["file"])):  # includes old archives and hard links
            canonical = True
            values = {k: v.numpy() for k, v in fields.items()}
        else:
            with open_npz(path) as (archive, tag):
                values = dict(archive)
            if tag is not None:
                if tag != _prediction_tag(entry, spec):
                    raise ValueError(f"{entry['id']}: prediction reference belongs to a different case or layout")
                canonical = True
    if canonical:
        origin.update(derived_from_prediction=True, status="self_reference")
        checked = {name for name, unit in spec["targets"].items() if unit is not None}
    return arrays(values, root), origin, canonical, checked


def match_surface(spec, obj):
    """An implicit surface permits numerical comparison, not independent confirmation."""
    if "surface" in obj:
        surface_frame(obj["surface"])
        if obj["surface"] != spec.get("surface"):
            raise ValueError("reference surface origin and basis must match the saved prediction")
    return "surface" not in spec or "surface" in obj


def reference_rows(index, obj, root):
    """Check shared declarations once. The submitted fields can differ by case."""
    surface_matched = match_surface(index["spec"], obj)
    targets = index["spec"]["targets"]
    declared = named_units(obj.get("targets", {}), "reference targets")
    check_keys(declared, targets, "reference targets")
    checked = set()
    for name, unit in declared.items():
        expected = targets[name]
        if unit is None or expected is None:
            continue
        if unit != expected:
            raise ValueError(f"{name}: expected reference unit {expected}, got {unit}")
        checked.add(name)
    entries = {e["id"]: e for e in index["cases"]}
    if len(entries) != len(index["cases"]):
        raise ValueError("duplicate prediction id")
    labels = {row["id"]: row for row in rows(obj, training=True)}
    if unknown := labels.keys() - entries.keys():
        raise ValueError(f"unknown id: {sorted(unknown)}")
    provenance = obj.get("provenance", {})
    check_keys(provenance, labels, "provenance")
    pairs = {}
    shared = defaultdict(list)
    for key, row in labels.items():
        if "truth" not in row:
            raise ValueError(f"{key}: missing reference truth")
        entry = entries[key]
        origin = _provenance(entry, provenance.get(key, {}), surface_matched)
        pairs[key] = entry, row, origin, checked
        if isinstance(row["truth"], str):
            for identity in file_identities(root / row["truth"]):
                shared[identity].append((entry["input_id"], origin))

    # A file can cover repeated inputs, but no alias can be independent if
    # the file is known to have been reused or derived from a prediction.
    for group in shared.values():
        if len(group) < 2:
            continue
        if len({input_id for input_id, _ in group}) > 1:
            affected = {"independent", "surface_unverified", "unknown"}
        elif any(o["status"] in ("reused", "self_reference") for _, o in group):
            affected = {"independent"}
        else:
            continue
        for _, origin in group:
            if origin["status"] in affected:
                origin["status"] = "conflicting_reference"
    return pairs


def paired_case(folder, spec, root, pair, loaded=None, *, masks=None):
    """Match physical inputs before reading a label. Reuse a design being reassessed."""
    entry, row = pair[:2]
    pairing = entry.get("pairing")
    if pairing in ("physical", _PAIRING):
        sample = loaded[0] if loaded else stored_sample(folder, entry, spec)
        _, maps, sites = resolve_maps(spec, sample.map_axes, arrays(row.get("maps", {}), root))
        identity = physical_id(spec, row, maps | sites, canonical=pairing == _PAIRING)
        if pairing == "physical" and identity != entry["input_id"] and row.get("geometry", {}).get("links"):
            # Historical indexes hashed the submitted endpoint and list order.
            identity = physical_id(spec, row, maps, ordered_links=True)
        times, requested, _ = input_times(spec, row, sample.t, entry)
        if entry.get("physics_times", entry["times"]) != times.tolist():
            raise ValueError(f"{row['id']}: changed physics times")
        for key, value in maps.items():
            actual = map_values(spec, row, key, value, sample.axes, times, sample.map_axes,
                                check_only=key not in sample.raw)
            if actual is None or not torch.equal(actual[requested], sample.raw[key]):
                raise ValueError(f"{row['id']}: changed input map {key} or saved support")
    elif "pairing" not in entry:
        sample = case_data(spec, row, root, legacy_units=True)
        identity = legacy_id(row, sample.raw)
    else:
        raise ValueError("unknown result pairing method")
    if (identity != entry["input_id"] or entry["times"] != row.get("times", [0.0])
            or ("timed" in entry and entry["timed"] is not ("times" in row))
            or ("pairing" in entry and entry.get("conditions", {}) != row.get("conditions", {}))):
        raise ValueError(f"{row['id']}: changed conditions, times or design")
    fields = loaded[1] if loaded else stored_fields(folder, entry, spec, sample)
    values, origin, canonical, checked = _reference(pair, root, folder, fields, spec)
    truth, regions = assessment_labels(spec, sample, values, masks or {}, canonical=canonical)
    teachers = spec.get("teachers", {})
    used = {teachers[k]["field"] if k in teachers else k for k in truth}
    origin["units_checked"] = bool(used) and used <= checked
    origin.update(reference_identity(truth, regions))
    return sample, fields, truth, origin, regions
