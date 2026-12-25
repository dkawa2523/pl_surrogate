"""Read-only predictor and physical-unit outputs, including independent scoring."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .data import (
    CASE,
    Sample,
    arrays,
    case_data,
    check_keys,
    file_digest,
    label_paths,
    legacy_id,
    load,
    loads,
    output_dir,
    partitions,
    physical_id,
    physics_terms,
    truth_fields,
    require_names,
    rows,
    save,
    saved_inputs,
    spec_from,
    split_identity,
    vector,
)
from .grid import edges
from .metrics import (check_observations, errors, observation_errors, reference_observations,
                      summarize, summarize_observations)
from .models import build, needs_coordinates, predict_fields
from .physics import evaluate_physics
from .table import read_task
from .transforms import range_flags


def evaluate_case(model, sample, spec, stats, terms):
    """Use identical physical predictions and residuals in selection and inference."""
    deriv = needs_coordinates(model.input_form, terms)
    with torch.set_grad_enabled(deriv):
        pred, coords = predict_fields(model, sample, spec["targets"], stats, derivatives=deriv)
        _, report = evaluate_physics(
            terms, pred, sample.raw, sample.x, sample.y, sample.t, coordinates=coords, grid=spec["grid"]
        )
    return {k: v.detach() for k, v in pred.items()}, report


def model_source(index):
    """Carry recorded provenance only. Older results may not record selection."""
    return {k: index[k] for k in ("model", "selected", "model_digest", "weight_id") if k in index}


class Predictor:
    def __init__(self, run, model=None):
        self.folder = Path(run)
        content = (self.folder / "model.json").read_bytes()
        info = loads(content)
        self.info = info
        self.spec = info["spec"]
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
        self.model = build(self.options, layout["shape"], spec=self.spec)
        weights = self.folder / self.label / "weights.npz"
        self.weight_id = file_digest(weights)
        self.source = dict(
            model=self.label, selected=info["selected"],
            model_digest=sha256(content).hexdigest(), weight_id=self.weight_id,
        )
        if self.weight_id != info["weights"][self.label]:
            raise ValueError(f"{self.label}: weights differ from the selected training run")
        with np.load(weights, allow_pickle=False) as state:
            self.model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
        self.model.eval()
        self.stats = {k: torch.tensor(v, dtype=torch.float64) for k, v in layout["stats"].items()}

    def sample(self, row, root="."):
        spec = {**self.spec, "features": self.signature["features"]}
        signature = self.signature
        signals = signature.get("signals", {})
        omitted = {k for k, (_, kind) in signals.items()
                   if kind == "observed" and k not in row.get("signals", {})}
        if omitted:
            # A comparison may include sensors that the chosen candidate never uses.
            # case_data still requires every feature, drive, saved channel and mask.
            options = dict(spec.get("signal_options", {}))
            options["channels"] = {
                k: v for k, v in options.get("channels", {}).items() if k not in omitted
            }
            options["products"] = [
                pair for pair in options.get("products", []) if omitted.isdisjoint(pair)
            ]
            spec["signal_options"] = options
            signature = {**signature, "signals": {k: v for k, v in signals.items() if k not in omitted}}
        return case_data(spec, row, root, signature, legacy_units="target_order" not in self.info)

    def forward(self, s, physics=None):
        terms = self.spec["physics"] if physics is None else physics_terms(self.spec, physics)
        fields, report = evaluate_case(self.model, s, self.spec, self.stats, terms)
        meta = {
            "id": s.id,
            "times": s.t.tolist(),
            "input_id": s.fingerprint,
            "realized": s.realized,
            "outside": range_flags(s, self.stats),
            "physics": report,
        }
        return fields, meta

    def predict(self, case, *, root=".", physics=None):
        check_keys(case, CASE, "prediction case")
        s = self.sample(case, root)
        fields, meta = self.forward(s, physics)
        return {
            **meta,
            **self.source,
            "features": self.signature["features"].copy(),
            "grid": deepcopy(self.spec["grid"]),
            "units": self.spec["targets"].copy(),
            "fields": {k: v.numpy() for k, v in fields.items()},
        }


def prediction_spec(spec, request):
    """Choose what to retain for later measurements without changing the fitted inputs."""
    extra = saved_inputs(request)
    if not extra:
        return spec
    return {**spec, "save_inputs": list(dict.fromkeys(saved_inputs(spec) + extra))}


def save_fields(folder, index, fields, meta, sample, spec, extra_masks=()):
    """Keep physical support independent of the current feature generator."""
    keys = set(spec.get("masks", {}).values()) | set(extra_masks) | set(sample.signature["maps"])
    keys.update(spec.get("save_inputs", []))
    support = {}
    for key in sorted(keys):
        a = sample.raw[key]
        support[key] = (a[0] if a.stride(0) == 0 else a).numpy()
    if support:
        name = f"support_{index:06}.npz"
        np.savez_compressed(folder / name, **support)
        meta["support"] = name
    meta["pairing"] = "physical"
    meta["timed"] = sample.signature["timed"]
    filename = f"fields_{index:06}.npz"
    np.savez(folder / filename, **{k: v.numpy() for k, v in fields.items()})
    return dict(meta, file=filename)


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
        s = p.sample(r, root)
        fields, meta = p.forward(s, terms)
        if test:
            truth = truth_fields(s, p.spec, arrays(r["truth"], root))
            meta["errors"] = errors(p.spec, s, fields, truth)
            if rules:
                refs = reference_observations(p.spec, s, truth, rules)
                meta["observation_errors"] = observation_errors(p.spec, s, fields, refs, rules)
            if not meta["errors"]:
                raise ValueError(f"{s.id}: no test observations")
        meta["conditions"] = r.get("conditions", {})
        index.append(save_fields(folder, i, fields, meta, s, p.spec, masks))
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


def stored_fields(folder, entry, spec, sample=None):
    with np.load(_local(folder, entry["file"]), allow_pickle=False) as z:
        fields = {k: torch.from_numpy(z[k]) for k in spec["targets"]}
    shape = (len(entry["times"]), len(spec["grid"]["y"]), len(spec["grid"]["x"]))
    for k, value in fields.items():
        if tuple(value.shape) != shape or torch.isinf(value).any():
            raise ValueError("invalid saved prediction")
        if torch.isnan(value).any():
            mask = spec.get("masks", {}).get(k)
            if sample is None:
                sample = stored_sample(folder, entry, spec)
            if mask not in sample.raw or not torch.equal(torch.isnan(value), sample.raw[mask] == 0):
                raise ValueError("invalid saved prediction")
    return fields


def stored_sample(folder, entry, spec):
    x, y = (vector(spec["grid"][key], key, 2) for key in ("x", "y"))
    t = vector(entry["times"], "times")
    shape = (len(t), len(y), len(x))
    raw = {}
    if "support" in entry:
        for key, v in arrays(str(_local(folder, entry["support"])), folder).items():
            if v.shape not in (shape, shape[1:]) or not np.isfinite(v).all():
                raise ValueError("invalid stored support")
            raw[key] = torch.as_tensor(v, dtype=x.dtype).expand(shape)
    for key, value in entry.get("conditions", {}).items():
        raw[key] = torch.full(shape, value, dtype=x.dtype)
    return Sample(
        entry["id"],
        x,
        y,
        t,
        raw,
        [],
        {"timed": entry.get("timed", len(t) > 1)},
        entry["input_id"],
    )


def stored_case(folder, entry, spec):
    sample = stored_sample(folder, entry, spec)
    return sample, stored_fields(folder, entry, spec, sample)


def pair_results(folder, index, obj, root):
    """Read later labels after matching by case ID and physical input, never row number."""
    spec = index["spec"]
    entries = {e["id"]: e for e in index["cases"]}
    if len(entries) != len(index["cases"]):
        raise ValueError("duplicate prediction id")
    for row in rows(obj, training=True):
        entry = entries.get(row["id"])
        if not entry:
            raise ValueError(f"{row['id']}: unknown id")
        if entry.get("pairing") == "physical":
            sample = stored_sample(folder, entry, spec)
            identity = physical_id(spec, row, arrays(row.get("maps", {}), root))
        elif "pairing" not in entry:
            sample = case_data(spec, row, root, legacy_units=True)
            identity = legacy_id(row, sample.raw)
        else:
            raise ValueError("unknown result pairing method")
        if identity != entry["input_id"]:
            raise ValueError(f"{row['id']}: changed conditions, times or design")
        truth = truth_fields(sample, spec, arrays(row["truth"], root))
        yield sample, stored_fields(folder, entry, spec, sample), truth


def score(folder, source, out):
    """Match later labels against predicted trajectories, not against row order."""
    index = load(Path(folder) / "index.json")
    obj = read_task(source)
    check_keys(obj, {"cases", "observations"}, "reference")
    spec = index["spec"]
    rules = obj.get("observations", {})
    check_observations(spec, rules)
    reports = {}
    observed = {}
    for s, fields, truth in pair_results(folder, index, obj, Path(source).parent):
        report = errors(spec, s, fields, truth)
        if not report:
            raise ValueError(f"{s.id}: no observations")
        reports[s.id] = report
        if rules:
            refs = reference_observations(spec, s, truth, rules)
            observed[s.id] = observation_errors(spec, s, fields, refs, rules)
    result = {
        "stage": "paired",
        **model_source(index),
        "cases": reports,
        "metrics": summarize(reports.values()),
        "unmatched": sorted({e["id"] for e in index["cases"]} - set(reports)),
    }
    if rules:
        result.update(observations=rules, observation_cases=observed,
                      observation_errors=summarize_observations(observed.values()))
    save(output_dir(out) / "summary.json", result)
    return result


def plot(folder, field, case_id, frame, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    index = load(Path(folder) / "index.json")
    spec = index["spec"]
    case = next((e for e in index["cases"] if e["id"] == case_id), None)
    if not case or field not in spec["targets"] or not 0 <= frame < len(case["times"]):
        raise ValueError("select an existing case, field and zero-based frame")
    sample = stored_sample(folder, case, spec)
    z = stored_fields(folder, case, spec, sample)[field][frame].numpy()
    if mask := spec.get("masks", {}).get(field):
        z = np.ma.masked_where(sample.raw[mask][frame].numpy() == 0, z)
    fig, ax = plt.subplots(layout="constrained")
    grid = spec["grid"]
    im = ax.pcolormesh(
        edges(sample.x, grid.get("x_edges")), edges(sample.y, grid.get("y_edges")), z, shading="flat"
    )
    fig.colorbar(im, ax=ax, label=field + " [" + spec["targets"][field] + "]")
    ax.set(xlabel="x [m]", ylabel="y [m]", title=f"{case_id}, t={case['times'][frame]} s")
    with Path(out).open("xb") as fp:
        fig.savefig(fp, format="png")
    plt.close(fig)


def features(source, out):
    """Inspect actual arrays without the model, teacher files or fitted statistics."""
    from .data import SPEC

    obj = read_task(source)
    check_keys(obj, SPEC | {"cases"}, "features")
    spec = spec_from(obj, inputs_only=True)
    folder = output_dir(out)
    entries = []
    for i, row in enumerate(rows(obj)):
        sample = case_data(spec, row, Path(source).parent)
        name = f"features_{i:06}.npz"
        np.savez(folder / name, **{k: a.numpy() for k, a in sample.raw.items()})
        entries.append(dict(id=sample.id, times=sample.t.tolist(), file=name, **sample.signature))
    if "targets" not in obj:
        del spec["targets"]
    result = dict(spec=spec, cases=entries)
    save(folder / "index.json", result)
    return result
