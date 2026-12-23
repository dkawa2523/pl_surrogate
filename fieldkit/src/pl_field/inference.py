"""Read-only predictor and physical-unit outputs, including independent scoring."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .data import (
    CASE,
    case_data,
    check_keys,
    load,
    output_dir,
    partitions,
    read_truth,
    rows,
    save,
    spec_from,
    split_identity,
)
from .metrics import errors, summarize
from .models import build, predict_fields, range_flags
from .physics import evaluate_physics
from .table import read_task


class Predictor:
    def __init__(self, run, model=None):
        self.folder = Path(run)
        info = load(self.folder / "model.json")
        self.info = info
        self.spec = info["spec"]
        self.label = model or info["selected"]
        if self.label not in info["models"]:
            raise ValueError(f"choose one of {list(info['models'])}")
        self.options = info["models"][self.label]
        self.model = build(self.options, info["shape"])
        weights = self.folder / self.label / "weights.npz"
        self.weight_id = sha256(weights.read_bytes()).hexdigest()
        if self.weight_id != info["weights"][self.label]:
            raise ValueError(f"{self.label}: weights differ from the selected training run")
        with np.load(weights, allow_pickle=False) as state:
            self.model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
        self.model.eval()
        self.stats = {k: torch.tensor(v, dtype=torch.float64) for k, v in info["stats"].items()}

    def sample(self, row, root="."):
        return case_data(self.spec, row, root, self.info["signature"])

    def forward(self, s, physics=None):
        terms = (
            self.spec["physics"]
            if physics is None
            else [{"measure": self.spec.get("measure", "cartesian"), **term} for term in physics]
        )
        deriv = any(term.get("method") == "autograd" for term in terms)
        if deriv and self.options["kind"] != "coordinate":
            raise ValueError("autograd requires a coordinate model")
        with torch.set_grad_enabled(deriv):
            pred, coords = predict_fields(
                self.model, s, self.spec["targets"], self.stats, derivatives=deriv
            )
            _, report = evaluate_physics(terms, pred, s.raw, s.x, s.y, s.t, coordinates=coords)
        fields = {n: v.detach() for n, v in pred.items()}
        if not all(torch.isfinite(v).all() for v in fields.values()):
            raise FloatingPointError(f"{s.id}: nonfinite physical prediction")
        meta = {
            "id": s.id,
            "times": s.t.tolist(),
            "input_id": s.fingerprint,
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
            "model": self.label,
            "weight_id": self.weight_id,
            "grid": self.spec["grid"],
            "units": self.spec["targets"],
            "fields": {k: v.numpy() for k, v in fields.items()},
        }


def save_fields(folder, index, fields, meta):
    filename = f"fields_{index:06}.npz"
    np.savez(folder / filename, **{k: v.numpy() for k, v in fields.items()})
    return dict(meta, file=filename)


def run_prediction(run, source, out, *, model=None, test=False):
    p = Predictor(run, model)
    obj = read_task(source)
    root = Path(source).resolve().parent
    if test:
        split = partitions(obj)
        if p.spec != spec_from(obj) or p.info["identity"] != split_identity(obj, root):
            raise ValueError("held-out evaluation requires the original task and split")
        cases = split["test"]
        if not cases:
            raise ValueError("no held-out cases")
        terms = None
    else:
        check_keys(obj, {"cases", "physics"}, "request")
        cases = list(rows(obj))
        terms = obj.get("physics")
    folder = output_dir(out)
    index = []
    for i, r in enumerate(cases):
        s = p.sample(r, root)
        fields, meta = p.forward(s, terms)
        if test:
            truth = read_truth(s, p.spec, r["truth"], root)
            meta["errors"] = errors(p.spec, s, fields, truth)
            if not meta["errors"]:
                raise ValueError(f"{s.id}: no test observations")
        meta["conditions"] = r.get("conditions", {})
        index.append(save_fields(folder, i, fields, meta))
    result = dict(
        stage="test" if test else "prediction",
        model=p.label,
        weight_id=p.weight_id,
        spec=p.spec,
        cases=index,
        source=str(Path(source).resolve()),
        terms=p.spec["physics"] if terms is None else terms,
    )
    if test:
        result["metrics"] = summarize(m["errors"] for m in index)
    save(folder / "index.json", result)
    return result


def stored_fields(folder, entry, spec):
    with np.load(Path(folder) / entry["file"], allow_pickle=False) as z:
        fields = {k: torch.from_numpy(z[k]) for k in spec["targets"]}
    shape = (len(entry["times"]), len(spec["grid"]["y"]), len(spec["grid"]["x"]))
    if any(tuple(v.shape) != shape or not torch.isfinite(v).all() for v in fields.values()):
        raise ValueError("invalid saved prediction")
    return fields


def score(folder, source, out):
    """Match later labels against predicted trajectories, not against row order."""
    index = load(Path(folder) / "index.json")
    spec = index["spec"]
    obj = read_task(source)
    check_keys(obj, {"cases"}, "reference")
    by_id = {e["id"]: e for e in index["cases"]}
    reports = {}
    for r in rows(obj, training=True):
        s = case_data(spec, r, Path(source).parent)
        e = by_id.get(s.id)
        if not e or e["input_id"] != s.fingerprint:
            raise ValueError(f"{s.id}: unknown id or changed conditions, times or design")
        labels = read_truth(s, spec, r["truth"], Path(source).parent)
        reports[s.id] = errors(spec, s, stored_fields(folder, e, spec), labels)
        if not reports[s.id]:
            raise ValueError(f"{s.id}: no observations")
    result = {
        "stage": "paired",
        "model": index["model"],
        "cases": reports,
        "metrics": summarize(reports.values()),
        "unmatched": sorted(set(by_id) - set(reports)),
    }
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
    z = stored_fields(folder, case, spec)[field][frame].numpy()
    fig, ax = plt.subplots(layout="constrained")
    im = ax.pcolormesh(spec["grid"]["x"], spec["grid"]["y"], z, shading="nearest")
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
