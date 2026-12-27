"""Read-only predictor and physical-unit outputs, including independent scoring."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .data import (
    CASE,
    PREDICTION,
    arrays,
    case_data,
    case_layout,
    check_keys,
    field_sample,
    file_digest,
    input_times,
    label_paths,
    legacy_id,
    load,
    loads,
    map_values,
    output_dir,
    partitions,
    physical_id,
    physics_terms,
    read_npz,
    truth_fields,
    require_names,
    rows,
    save,
    saved_inputs,
    spec_from,
    split_identity,
    stream_digest,
    task_cases,
    write_npz,
)
from .grid import edges
from .metrics import compare_case, summarize, summarize_observations
from .models import build, check_query, model_inputs, needs_coordinates, network_fields
from .observables import check_observed_labels, check_observations, observe_fields
from .physics import evaluate_sample
from .table import read_task
from .transforms import range_flags


def _prediction_tag(entry, spec):
    """Bind each new NPZ to its case and physical layout without embedding the input data."""
    layout = {k: spec[k] for k in ("grid", "measure", "targets", "units", "masks", "teachers", "surface", "map_grids") if k in spec}
    case = {k: entry[k] for k in ("id", "input_id", "times", "timed", "conditions", "grid", "origin_time") if k in entry}
    return PREDICTION + sha256(json.dumps([layout, case], sort_keys=True).encode()).hexdigest().encode()


def _record_inputs(digest, args):
    """Preserve argument and case boundaries. Never mutate data used by the model."""
    digest.update(len(args).to_bytes(4, "little"))
    for arg in args:
        a = arg.detach().cpu().numpy()
        digest.update(f"{a.dtype}:{a.shape}|".encode())
        digest.update(np.ascontiguousarray(np.where(a == 0, 0, a)))


def evaluate_case(model, sample, spec, stats, terms, *, comparison=None):
    """Use identical physical predictions and residuals in selection and inference."""
    deriv = needs_coordinates(model.input_form, terms)
    if deriv and hasattr(model, "volume_axes"):
        raise ValueError("autograd on a volume cannot serve as a surface derivative")
    with torch.set_grad_enabled(deriv):
        args, coords = model_inputs(model, sample, stats, derivatives=deriv)
        if comparison is not None:
            _record_inputs(comparison, args)
        if model.input_form == "fixed":
            pred = model.fields(*args, stats)
        else:
            _, pred = network_fields(model, args, stats)
        pred = {k: pred[k] for k in spec["targets"]}
        _, report = evaluate_sample(terms, pred, sample, spec, coordinates=coords)
    return {k: v[sample.requested].detach() for k, v in pred.items()}, report


def model_source(index):
    """Carry recorded provenance only. Older results may not record selection."""
    keys = ("model", "selected", "model_digest", "weight_id", "volume_grid", "surface")
    result = {k: index[k] for k in keys if k in index}
    if "surface" in index.get("spec", {}):
        result["surface"] = index["spec"]["surface"]
    return result


def _layout_metadata(sample, spec):
    """Describe the actual cases and canonical arrays alongside the default grid."""
    layout = {}
    if sample.origin_time is not None:
        layout["origin_time"] = sample.origin_time
    if "order" in spec["grid"]:
        layout["array_order"] = "".join(reversed(sample.axes))
    if sample.query_grid is not None:
        layout["grid"] = sample.query_grid
    return layout


class Predictor:
    def __init__(self, run, model=None):
        self.folder = Path(run)
        content = (self.folder / "model.json").read_bytes()
        info = loads(content)
        self.info = info
        self.legacy_units = "target_order" not in info
        self.spec = info["spec"]
        self._layout = case_layout(self.spec)
        if "target_order" in info:
            order = info["target_order"]
            units = self.spec["targets"]
            if len(order) != len(units) or set(order) != units.keys():
                raise ValueError("model output order does not match target units")
            self.spec["targets"] = {name: units[name] for name in order}
        self.label = model or info["selected"]
        if self.label is None:
            raise ValueError(
                "no candidate met validation criteria, inspect summary.json or specify a model for exploratory predictions"
            )
        if self.label not in info["models"]:
            raise ValueError(f"choose one of {list(info['models'])}")
        require_names([self.label], "model label")
        self.options = info["models"][self.label]
        layout = info["inputs"][self.label] if "inputs" in info else info
        self.signature = layout["signature"]
        if ("features" in self.signature and "features" in self.options
                and self.options["features"] != self.signature["features"]):
            raise ValueError("saved feature order differs from the model input signature")
        self.model = build(self.options, layout["shape"], spec=self.spec, signature=self.signature)
        weights = self.folder / self.label / "weights.npz"
        self.weight_id = file_digest(weights)
        self.source = dict(
            model=self.label, selected=info["selected"],
            model_digest=sha256(content).hexdigest(), weight_id=self.weight_id,
        )
        if "volume_grid" in self.options:
            self.source["volume_grid"] = self.options["volume_grid"]
        if self.weight_id != info["weights"][self.label]:
            raise ValueError(f"{self.label}: weights differ from the selected training run")
        with np.load(weights, allow_pickle=False) as state:
            self.model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
        self.model.eval()
        self.stats = {k: torch.tensor(v, dtype=torch.float64) for k, v in layout["stats"].items()}

    def sample(self, row, root=".", *, share=False):
        """Keep a caller's editable sample isolated. Internal consumers only read the shared layout."""
        sample = case_data(self.spec, row, root, self.signature, legacy_units=self.legacy_units,
                           layout=self._layout if share else None)
        check_query(self.model.options, sample)
        return sample

    def design_loads(self, samples, *, predict):
        """Compare actual predictor arguments across the loads of one proposal or control."""
        digest = sha256()
        identities, predictions = [], []
        for s in samples:
            identities.append(s.fingerprint)
            if predict:
                predictions.append(self.forward(s, comparison=digest))
            else:
                with torch.no_grad():
                    args, _ = model_inputs(self.model, s, self.stats)
                    _record_inputs(digest, args)
        return (tuple(identities), digest.digest()), predictions

    def forward(self, s, physics=None, *, comparison=None):
        terms = self.spec["physics"] if physics is None else physics_terms(self.spec, physics)
        fields, report = evaluate_case(self.model, s, self.spec, self.stats, terms, comparison=comparison)
        meta = {
            "id": s.id,
            "times": s.t[s.requested].tolist(),
            "input_id": s.fingerprint,
            "realized": s.realized,
            "outside": range_flags(s, self.stats),
            "physics": report,
            **_layout_metadata(s, self.spec),
        }
        if s.requested.start:
            meta["physics_times"] = s.t.tolist()
        return fields, meta

    @torch.no_grad()
    def query(self, case, points, *, root="."):
        """Decode independent points in the learned space. This does not certify the interior."""
        if self.model.input_form != "points":
            raise ValueError("direct point queries require a coordinate model")
        if self.spec.get("masks") or "x_edges" in self.spec["grid"]:
            raise ValueError("point queries require an unmasked nodal domain")
        check_keys(case, CASE, "prediction case")
        s = self.sample(case, root, share=True)
        args, _ = model_inputs(self.model, s, self.stats, points=points)
        _, physical = network_fields(self.model, args, self.stats, volume=True)
        volume = hasattr(self.model, "volume_axes")
        return dict(id=s.id, **self.source, times=s.t[s.requested].tolist(), timed=s.signature["timed"],
                    units=self.spec["targets"].copy(), points=np.asarray(points, dtype=float), length_unit="m",
                    surface=None if volume else deepcopy(self.spec.get("surface")), internal_volume=volume,
                    fields={k: physical[k][s.requested].numpy() for k in self.spec["targets"]},
                    outside=range_flags(s, self.stats))

    def predict(self, case, *, root=".", physics=None, observations=None):
        """Return physical fields and optional measurements using the same rules as measure."""
        check_keys(case, CASE, "prediction case")
        s = self.sample(case, root, share=True)
        fields, meta = self.forward(s, physics)
        s = s.at_outputs()
        grid = deepcopy({**self.spec["grid"], **(s.query_grid or {})})
        if "order" in grid:
            grid["order"] = meta["array_order"]
        if observations is not None:
            meta["observations"] = observe_fields(self.spec, s, fields, observations)
        return {
            **meta,
            **self.source,
            "features": self.signature["features"].copy(),
            "grid": grid,
            "timed": s.signature["timed"],
            "measure": self.spec.get("measure", "cartesian"),
            **({"surface": deepcopy(self.spec["surface"])} if "surface" in self.spec else {}),
            "masks": {name: mask.numpy() for name, mask in s.domains.items()},
            "units": self.spec["targets"].copy(),
            "fields": {k: v.numpy() for k, v in fields.items()},
        }


def prediction_spec(spec, request):
    """Choose what to retain for later measurements without changing the fitted inputs."""
    extra = saved_inputs(request)
    if not extra:
        return spec
    return {**spec, "save_inputs": list(dict.fromkeys(saved_inputs(spec) + extra))}


def save_fields(folder, index, fields, meta, sample, spec, row, extra_masks):
    """Keep physical support independent of the current feature generator."""
    keys = set(spec.get("masks", {}).values()) | set(extra_masks) | set(sample.signature["maps"])
    keys.update(spec.get("save_inputs", []))
    support = {}
    for key in sorted(keys):
        a = sample.raw[key]
        support[key] = (a[0] if a.stride(0) == 0 else a).numpy()
    meta.update(conditions=row.get("conditions", {}), pairing="physical", timed=sample.signature["timed"],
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


def run_prediction(run, source, out, *, model=None, test=False):
    p = Predictor(run, model)
    obj = read_task(source)
    root = Path(source).resolve().parent
    rules = {}
    if test:
        if p.label != p.info["selected"]:
            raise ValueError("held-out evaluation requires the validation winner")
        split = partitions(obj, root)
        if p.spec != spec_from(obj) or p.info["identity"] != split_identity(obj, root):
            raise ValueError("held-out evaluation requires the original task and split")
        if "label_paths" in p.info and p.info["label_paths"] != label_paths(obj):
            raise ValueError("held-out evaluation requires the original label paths")
        cases = split["test"]
        if not cases:
            raise ValueError("no held-out cases")
        terms = None
        rules = p.info.get("selection", {}).get("observations", {})
    else:
        check_keys(obj, {"cases", "physics", "save_inputs"}, "request")
        p.spec = prediction_spec(p.spec, obj)
        cases = list(rows(obj))
        terms = obj.get("physics")
    masks = {r["mask"] for r in rules.values() if "mask" in r}
    folder = output_dir(out)
    index = []
    for i, r in enumerate(cases):
        s = p.sample(r, root, share=True)
        fields, meta = p.forward(s, terms)
        s = s.at_outputs()
        if test:
            truth = truth_fields(s, p.spec, arrays(r["truth"], root, evaluation=True))
            check_observed_labels(p.spec, s, truth, required=True)
            meta.update(compare_case(p.spec, s, fields, truth, rules))
        index.append(save_fields(folder, i, fields, meta, s, p.spec, r, masks))
    result = dict(
        stage="test" if test else "prediction",
        **p.source,
        features=p.signature["features"],
        spec=p.spec,
        cases=index,
        source=Path(source).name,
        terms=p.spec["physics"] if terms is None else terms,
    )
    if test:
        result["metrics"] = summarize(m["errors"] for m in index)
        if rules:
            result["observations"] = rules
            result["observation_errors"] = summarize_observations(m["observation_errors"] for m in index)
    save(folder / "index.json", result)
    return result


def _local(folder, name):
    file = (Path(folder) / name).resolve()
    if not file.is_relative_to(Path(folder).resolve()):
        raise ValueError("result refers to files outside its directory")
    return file


def _asset(folder, entry, key):
    path = _local(folder, entry[key])
    # Earlier indexes only have a physical tag, or no tag at all.
    if "digests" in entry and entry["digests"].get(key) != file_digest(path):
        raise ValueError(f"{entry['id']}: saved {key} does not match the prediction index")
    return path


def stored_fields(folder, entry, spec, sample):
    values, tag = read_npz(_asset(folder, entry, "file"))
    if tag is not None and tag != _prediction_tag(entry, spec):
        raise ValueError(f"{sample.id}: saved field and physical metadata disagree")
    fields = {k: torch.from_numpy(values[k]) for k in spec["targets"]}
    for k, value in fields.items():
        if tuple(value.shape) != sample.shape or value.is_complex() or torch.isinf(value).any():
            raise ValueError("invalid saved prediction")
        if torch.isnan(value).any():
            if k not in sample.domains or not torch.equal(torch.isnan(value), ~sample.domains[k]):
                raise ValueError("invalid saved prediction")
    return fields


def stored_sample(folder, entry, spec):
    if "support" in entry.get("digests", {}) and "support" not in entry:
        raise ValueError(f"{entry['id']}: missing saved support")
    maps = arrays(str(_asset(folder, entry, "support")), folder) if "support" in entry else {}
    return field_sample(spec, entry, maps, timed=entry.get("timed", len(entry["times"]) > 1),
                        fingerprint=entry["input_id"])


def stored_case(folder, entry, spec):
    sample = stored_sample(folder, entry, spec)
    return sample, stored_fields(folder, entry, spec, sample)


def _reference(pair, root, folder, fields, spec):
    """Separate evidence about a reference from its numerical agreement."""
    entry, row, origin = pair
    label = f"{row['id']}: provenance"
    flags = {"derived_from_prediction", "used_for_training_or_tuning"}
    check_keys(origin, flags | {"source"}, label)
    if "source" in origin and (not isinstance(origin["source"], str) or not origin["source"].strip()):
        raise ValueError(f"{label} requires a nonempty source")
    for key in flags & origin.keys():
        if type(origin[key]) is not bool:
            raise ValueError(f"{label}.{key} must be boolean")

    values = row["truth"]
    canonical = False
    derived = origin.get("derived_from_prediction")
    if isinstance(values, str):
        path = Path(root) / values
        if path.samefile(_local(folder, entry["file"])):  # includes old archives and hard links
            derived = canonical = True
            values = {k: v.numpy() for k, v in fields.items()}
        else:
            values, tag = read_npz(path)
            if tag is not None:
                if tag != _prediction_tag(entry, spec):
                    raise ValueError(f"{label}: prediction reference belongs to a different case or layout")
                derived = canonical = True
    if derived:
        origin = dict(origin, derived_from_prediction=True)
        status = "self_reference"
    elif origin.get("used_for_training_or_tuning"):
        status = "reused"
    elif "source" in origin and flags <= origin.keys():
        status = "independent"
    else:
        status = "unknown"
    return arrays(values, root), dict(origin, status=status), canonical


def reference_rows(index, obj):
    """Join declarations by ID only. Paired fields still require physical agreement."""
    entries = {e["id"]: e for e in index["cases"]}
    if len(entries) != len(index["cases"]):
        raise ValueError("duplicate prediction id")
    labels = {row["id"]: row for row in rows(obj, training=True)}
    if unknown := labels.keys() - entries.keys():
        raise ValueError(f"unknown id: {sorted(unknown)}")
    provenance = obj.get("provenance", {})
    check_keys(provenance, labels, "provenance")
    return {key: (entries[key], row, provenance.get(key, {})) for key, row in labels.items()}


def paired_case(folder, spec, root, pair, loaded=None):
    """Match physical inputs before reading a label. Reuse a design being reassessed."""
    entry, row, _ = pair
    if entry.get("pairing") == "physical":
        maps = arrays(row.get("maps", {}), root)
        identity = physical_id(spec, row, maps)
        if identity != entry["input_id"] and row.get("geometry", {}).get("links"):
            # Historical indexes hashed the submitted endpoint and list order.
            identity = physical_id(spec, row, maps, ordered_links=True)
        sample = loaded[0] if loaded else stored_sample(folder, entry, spec)
        times, requested = input_times(spec, row, sample.t)
        if "physics_times" in entry and entry["physics_times"] != times.tolist():
            raise ValueError(f"{row['id']}: changed physics times")
        for key, value in maps.items():
            actual = map_values(spec, row, key, value, sample.axes, times, sample.map_axes)[requested]
            if key not in sample.raw or not torch.equal(actual, sample.raw[key]):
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
    values, origin, canonical = _reference(pair, root, folder, fields, spec)
    return sample, fields, truth_fields(sample, spec, values, canonical=canonical), origin


def reference_metrics(reports, provenance, observed=None):
    """Keep all comparisons separate from the subset with independent references."""
    independent = [k for k in reports if provenance[k]["status"] == "independent"]
    result = dict(
        matched_cases=len(reports), independent_cases=len(independent),
        metrics=summarize(reports.values()),
        independent_metrics=summarize(reports[k] for k in independent),
    )
    if observed:
        result.update(
            observation_errors=summarize_observations(observed.values()),
            independent_observation_errors=summarize_observations(observed[k] for k in independent),
        )
    return result


def score(folder, source, out):
    """Match later labels against predicted trajectories, not against row order."""
    index = load(Path(folder) / "index.json")
    obj = read_task(source)
    check_keys(obj, {"cases", "observations", "provenance"}, "reference")
    spec = index["spec"]
    rules = obj.get("observations", {})
    check_observations(spec, rules)
    reports = {}
    observed = {}
    provenance = {}
    for pair in reference_rows(index, obj).values():
        s, fields, truth, origin = paired_case(folder, spec, Path(source).parent, pair)
        provenance[s.id] = origin
        report = compare_case(spec, s, fields, truth, rules)
        reports[s.id] = report["errors"]
        if rules:
            observed[s.id] = report["observation_errors"]
    result = {
        "stage": "paired",
        **model_source(index),
        **reference_metrics(reports, provenance, observed),
        "cases": reports,
        "provenance": provenance,
        "unmatched": sorted({e["id"] for e in index["cases"]} - set(reports)),
    }
    if rules:
        result.update(observations=rules, observation_cases=observed)
    save(output_dir(out) / "summary.json", result)
    return result


def plot(folder, field, case_id, frame, out, *, axis=None, at=None):
    """Render a saved frame or an axis-aligned physical cut without running a model."""
    import matplotlib
    from .grid import bracket, snap_node

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = load(Path(folder) / "index.json")
    spec = index["spec"]
    case = next((e for e in index["cases"] if e["id"] == case_id), None)
    if not case or field not in spec["targets"] or type(frame) is not int or not 0 <= frame < len(case["times"]):
        raise ValueError("select an existing case, field and zero-based frame")
    sample, fields = stored_case(folder, case, spec)
    values = fields[field][frame]
    if field in sample.domains:
        values = values.masked_fill(~sample.domains[field][frame], torch.nan)
    grid = case.get("grid", spec["grid"])
    axes = list(sample.axes)
    label = f"{field} [{spec['targets'][field]}]"
    time = "steady" if case.get("timed") is False else f"t={case['times'][frame]} s"
    title = f"{case_id}, {time}"
    if "volume_grid" in index:
        title += f", sampled from 3D grid '{index['volume_grid']}'"
    if len(axes) == 3:
        if axis not in axes or type(at) not in (int, float) or not np.isfinite(at):
            raise ValueError("3D plot requires --axis x/y/z and --at in metres")
        dim = -1 - axes.index(axis)
        axes.remove(axis)
        coord = sample.axes[axis]
        faces = grid.get(f"{axis}_edges")
        title += f", {axis}={at} m"
        if faces is None:
            q = coord.new_tensor(at)
            i, j, frac = bracket(coord, snap_node(coord, q, q.abs()))
            values = torch.lerp(values.select(dim, i), values.select(dim, j), frac.to(values))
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


def features(source, out):
    """Inspect actual arrays without the model, teacher files or fitted statistics."""
    obj = read_task(source)
    root = Path(source).parent
    cases = task_cases(obj, root, inputs_only=True)
    spec = spec_from(obj, inputs_only=True)
    layout = case_layout(spec)
    folder = output_dir(out)
    entries = []
    for i, row in enumerate(cases):
        sample = case_data(spec, row, root, layout=layout)
        name = f"features_{i:06}.npz"
        # Keep the documented time-first shape, including broadcast static inputs.
        write_npz(folder / name, sample.raw, compressed=True)
        entries.append(dict(id=sample.id, times=sample.t.tolist(), file=name,
                            **_layout_metadata(sample, spec), **sample.signature))
    if "targets" not in obj:
        del spec["targets"]
    result = dict(spec=spec, cases=entries)
    save(folder / "index.json", result)
    return result
