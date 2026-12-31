"""Run a fitted predictor and evaluate physical fields during validation or after restoration."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .data import (
    CASE, array_digest, arrays, case_data, case_layout, case_rows, check_keys, feature_names, label_paths,
    loads, output_dir, partitions, physical_id, physics_terms, point_arrays, point_weights,
    require_names, resolve_maps, rows, save, saved_inputs,
    spec_from, split_identity, stream_digest, write_npz,
)
from .metrics import (assessment_labels, averaging_groups, compare_case, comparison_metrics,
                      new_input_metrics, reference_observations)
from .models import build, check_query, model_inputs, needs_coordinates, predict_fields
from .observables import check_teachers, observation_masks, observe_fields, teacher_labels, with_quadrature
from .point_inputs import part_amount, part_measure, source_positions
from .physics import evaluate_sample, physics_inputs, validate_physics
from .results import match_surface, save_fields
from .table import read_task
from .transforms import range_flags


def evaluation_inputs(spec, masks, *, physics=None, save=True):
    """Collect channels beyond the predictor's features and physical domain."""
    terms = spec["physics"] if physics is None else physics
    required = physics_inputs(terms) | masks
    if save:
        required.update(saved_inputs(spec))
    return required


def assessment_masks(rules, regions):
    """Truth-only scoring regions must never become predictor inputs."""
    return observation_masks(rules, selection=True).union(v for v in regions.values() if isinstance(v, str))


def _frame_keys(arrays, sample, form, *, prefix=b""):
    """One identity per requested frame, including the prefix for recurrent models."""
    first = sample.requested.start or 0
    history = form == "history"
    digest = sha256(prefix)
    for i in range(0 if history else first, len(sample.t)):
        for array in arrays:
            a = array if form == "fixed" else array[i]
            digest.update(f"{a.dtype}:{a.shape}|".encode())
            digest.update(np.ascontiguousarray(np.where(a == 0, 0, a)))
        if i >= first:
            yield digest.digest()
        if not history:
            digest = sha256(prefix)


def _point_keys(options, clouds, first):
    """Keep exact joint sites separate from the rounding intervals of their measures."""
    groups = []
    for key, (layout, values) in clouds.items():
        pos = source_positions(options, key, layout["points"]).to(values.dtype).numpy()
        w = point_weights(layout).numpy()
        owner = layout.get("parts")
        owner = owner.numpy() if owner is not None else np.zeros(len(w), dtype=int)
        rows = values.detach().cpu().numpy()
        if not np.isfinite(rows).all() or not np.isfinite(pos).all():
            raise FloatingPointError("nonfinite point input at the predictor's precision")
        total = None
        if "mass_scale" in layout:
            amount = part_amount(options["point_frames"][key], part_measure(layout)[1])
            total = amount.to(values.dtype).double().numpy()
        groups.append((pos, rows, owner, w, total))
    for i in range(first, len(rows)):
        digest = sha256()
        measures = []
        for pos, rows, owner, w, total in groups:
            x = np.column_stack((pos, rows[i]))
            x[x == 0] = 0.
            order = np.lexsort((*x.T, owner))
            x, part = x[order], owner[order]
            different = (part[1:] != part[:-1]) | (x[1:] != x[:-1]).any(1)
            start = np.r_[0, np.flatnonzero(different) + 1]
            # Repeated identical sites contribute just one joint mass within a part.
            fractions = (np.add.reduceat(w[order], start) / w.sum()).astype(x.dtype)
            cuts = np.flatnonzero(np.diff(part[start])) + 1
            pieces = {}
            for j, (sites, mass) in enumerate(zip(np.split(x[start], cuts), np.split(fractions, cuts), strict=True)):
                v = np.log(mass.astype(float))
                if total is not None:
                    v = np.r_[total[j], v]
                pieces.setdefault(sha256(sites).digest(), []).append(v)
            digest.update(len(pieces).to_bytes(8, "little"))
            for label, parts in sorted(pieces.items()):
                digest.update(label)
                digest.update(len(parts).to_bytes(8, "little"))
                # Indistinguishable supports have no stable ordering. Require a
                # difference in some site's multiset, not just a different pairing.
                measures.append(parts[0] if len(parts) == 1 else np.sort(parts, axis=0).ravel())
        # Keep a few rounding units around each log ratio. A change in the
        # common scale of relative weights must not count as a new design.
        yield digest.digest(), np.concatenate(measures), 4 * np.finfo(rows.dtype).eps


def _record_inputs(frames, args, model, sample, resolution):
    """Fingerprint what each requested output can see, after projection and casting."""
    if resolution:
        (direct, values, radius), = resolution
        args = (direct, *args[1:]) if direct is not None else args[1:]
        values = values.detach().double().cpu().numpy()
        radius = radius.detach().double().cpu().numpy()
    first = sample.requested.start or 0
    if model.point_groups:
        fixed, clouds = args
        args = (fixed,)
        points = _point_keys(model.options, clouds, first)
    arrays = [x.detach().cpu().numpy() for x in args]
    grouped = model.comparison_inputs(sample, *arrays) if hasattr(model, "comparison_inputs") else None
    if grouped is not None:
        arrays = [grouped[0]]
    # Only the network carries history. The direct path restores the current frame.
    bases = [sample.raw[k].numpy() for k in model.options.get("residual_from", {}).values()]
    if bases:
        direct_keys = _frame_keys(bases, sample, "grid")
    for i, key in enumerate(_frame_keys(arrays, sample, model.input_form), first):
        if bases:
            key = sha256(key + next(direct_keys)).digest()
        if model.point_groups:
            sites, v, r = next(points)
            key = sha256(key + sites).digest()
        elif resolution:
            v, r = values[i], radius[i]
        if grouped is not None:
            parts = grouped[1][i]
            if any(len(p) > 1 for p in parts):
                choices = [(key,), *parts]
                if model.point_groups:
                    # Fixed coincident kernels already compare alternatives. Adjacent
                    # bins represent overlapping measure intervals in the same frame.
                    bins = np.floor(v / (2 * r))
                    choices.extend(zip(bins, bins + 1))
                frames.append({"parts": choices})
                continue
            key = sha256(key + repr(parts).encode()).digest()
        frames.append((key, v - r, v + r) if model.point_groups or resolution else key)


def _prediction_inputs(model, sample, stats, comparison, derivatives=False):
    resolution = [] if comparison is not None else None
    args, coords = model_inputs(model, sample, stats, derivatives=derivatives, resolution=resolution)
    if comparison is not None:
        _record_inputs(comparison, args, model, sample, resolution)
    return args, coords


def model_sample(sample, form, terms, spec):
    """Only a state update or a required field stencil needs an auxiliary prediction."""
    if form == "history" or not sample.requested.start:
        return sample
    if terms and validate_physics(dict(spec, physics=terms), sample, check_origin=True):
        return sample
    frames = sample.at_outputs()
    if terms:
        frames.physics_sample = sample
    return frames


def evaluate_case(model, sample, spec, stats, terms, *, comparison=None):
    """Use identical physical predictions and residuals in selection and inference."""
    sample = model_sample(sample, model.input_form, terms, spec)
    deriv = needs_coordinates(model.input_form, terms)
    if deriv and hasattr(model, "volume_axes"):
        raise ValueError("autograd on a volume cannot serve as a surface derivative")
    with torch.set_grad_enabled(deriv):
        args, coords = _prediction_inputs(model, sample, stats, comparison, deriv)
        pred = predict_fields(model, args, stats, raw=sample.raw)
        pred = {k: pred[k] for k in spec["targets"]}
        _, report = evaluate_sample(terms, pred, sample, spec, coordinates=coords)
    return {k: v[sample.requested].detach() for k, v in pred.items()}, report


def validate_case(model, sample, spec, stats, truth, rules, *, regions, references):
    """Score a checkpoint or a restored candidate on the same physical support."""
    fields, physics = evaluate_case(model, sample, spec, stats, spec["physics"])
    result = compare_case(spec, sample.at_outputs(), fields, truth, rules,
                          references=references, regions=regions)
    result["physics"] = physics
    result.update(sample.forecast_metadata())
    return result


def _layout_metadata(sample, spec):
    """Describe the actual cases and canonical arrays alongside the default grid."""
    layout = {}
    if "order" in spec["grid"]:
        layout["array_order"] = "".join(reversed(sample.axes))
    if sample.query_grid is not None:
        layout["grid"] = sample.query_grid
    return layout


def saved_candidate(run, model):
    """Resolve one saved candidate and its provenance without building a second network."""
    content = (Path(run) / "model.json").read_bytes()
    info = loads(content)
    if "target_order" in info:
        order = info["target_order"]
        units = info["spec"]["targets"]
        if len(order) != len(units) or set(order) != units.keys():
            raise ValueError("model output order does not match target units")
        info["spec"]["targets"] = {name: units[name] for name in order}
    if info.get("train_only") and not model:
        raise ValueError("train_only has no validation winner for evaluate. "
                         "Specify a model for predict or search and use score for later references")
    label = model or info["selected"]
    if label is None:
        raise ValueError(
            "no validation winner, inspect summary.json or specify a model for exploratory predictions"
        )
    if label not in info["models"]:
        raise ValueError(f"choose one of {list(info['models'])}")
    require_names([label], "model label")
    options = info["models"][label]
    layout = info["inputs"][label] if "inputs" in info else info
    signature = layout["signature"]
    if ("features" in signature and "features" in options
            and options["features"] != signature["features"]):
        raise ValueError("saved feature order differs from the model input signature")
    source = dict(model=label, model_digest=sha256(content).hexdigest(), weight_id=info["weights"][label])
    return info, layout, source


@contextmanager
def weight_archive(run, source):
    """Read the exact archive bound to the selected model.json."""
    label = source["model"]
    with (Path(run) / label / "weights.npz").open("rb") as handle:
        if stream_digest(handle) != source["weight_id"]:
            raise ValueError(f"{label}: weights differ from the selected training run")
        handle.seek(0)
        with np.load(handle, allow_pickle=False) as state:
            yield state


class Predictor:
    def __init__(self, run, model=None):
        self.folder = Path(run)
        info, layout, source = saved_candidate(run, model)
        self.info = info
        identities = info.get("trajectory_ids", ())
        self._known = identities if isinstance(identities, dict) else dict.fromkeys(identities)
        self.legacy_units = "target_order" not in info
        self.spec = info["spec"]
        self._layout = case_layout(self.spec)
        self.label = source["model"]
        self.options = info["models"][self.label]
        self.signature = layout["signature"]
        # Temporary CPU layer initialization must not consume the caller's RNG.
        with torch.random.fork_rng(devices=[]):
            _, layouts, _ = self._layout
            self.model = build(self.options, layout["shape"], spec=self.spec,
                               signature=self.signature, layouts=layouts)
        self.weight_id = source["weight_id"]
        self.source = dict(source, selected=info["selected"])
        if "initializations" in info:
            self.source["initializations"] = info["initializations"]
        if info.get("train_only"):
            self.source["train_only"] = True
        if "volume_grid" in self.options:
            self.source["volume_grid"] = self.options["volume_grid"]
        with weight_archive(run, source) as state:
            self.model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
        self.model.eval()
        self.stats = {k: torch.tensor(v, dtype=torch.float64) for k, v in layout["stats"].items()}

    def sample(self, row, root=".", *, share=False, history=True, extra_inputs=None):
        """Keep a caller's editable sample isolated. Internal consumers only read the shared layout."""
        sample = case_data(self.spec, row, root, self.signature, legacy_units=self.legacy_units,
                           layout=self._layout if share else None,
                           history=self._known if history else (),
                           extra_inputs=extra_inputs)
        return self._view(sample)

    def _view(self, sample):
        """Candidates from one fit share physical inputs, but choose their own columns and grid support."""
        if sample.names != self.signature["features"]:
            names = feature_names(self.signature["features"], sample.raw)
            sample = replace(sample, names=names, signature=dict(sample.signature, features=names))
        check_query(self.model.options, sample, self.model.scalar_inputs)
        return sample

    def design_sources(self, row, sample):
        """Compare the assembly and conditions once, then known fields and drives on the model clock."""
        static = {k: row[k] for k in ("geometry", "conditions") if k in row}
        fixed = physical_id(self.spec, static, {}, canonical=True)
        sig = sample.signature
        signals = set(sig["signal_features"]).intersection(sample.names)
        signals.update(k + ".value" for k in sig["signals"])
        variable = sig.get("point_dimensions", {})
        keys = sorted(signals.union(sig["maps"]).difference(variable))
        arrays = [(sample.raw[k].flatten(1)[:, 0] if k in signals else sample.raw[k]).numpy() for k in keys]
        if variable:
            # At coincident sites another frame can break a tie. Compare the physical
            # rows of this frame alone, retaining the full history for reference matching.
            points = point_arrays(self.spec, sample)
            frames = []
            for i in range(len(sample.t)):
                maps = {k: sample.raw[k][i].numpy() for k in variable}
                _, values, sites = resolve_maps(self.spec, sample.map_axes, maps | points)
                key = array_digest(values | sites, normalize_zero=True)
                frames.append(np.frombuffer(bytes.fromhex(key), dtype=np.uint8))
            arrays.append(np.stack(frames))
        return _frame_keys(arrays, sample, self.model.input_form, prefix=(fixed + repr(keys)).encode())

    def design_load(self, sample, *, predict, physics=None):
        """Keep physical and actual predictor inputs paired for a single load."""
        frames = []
        if predict:
            result = self.forward(sample, physics, comparison=frames)
        else:
            result = None
            with torch.no_grad():
                # A comparison-only load never evaluates equations.
                s = model_sample(sample, self.model.input_form, (), self.spec)
                _prediction_inputs(self.model, s, self.stats, frames)
        return (sample.trajectory, frames), result

    def forward(self, s, physics=None, *, comparison=None):
        terms = self.spec["physics"] if physics is None else physics_terms(self.spec, physics)
        fields, report = evaluate_case(self.model, s, self.spec, self.stats, terms, comparison=comparison)
        meta = {
            "id": s.id,
            "times": s.t[s.requested].tolist(),
            "input_id": s.fingerprint,
            "input_history": s.input_history,
            "realized": s.realized,
            "outside": range_flags(s, self.stats, history=self.model.input_form == "history",
                                   options=self.model.options, spec=self.spec),
            "physics": report,
            **_layout_metadata(s, self.spec),
            **s.forecast_metadata(),
        }
        if physics is not None and not terms:
            meta["physics_skipped"] = True
        return fields, meta

    @torch.no_grad()
    def query(self, case, points, *, root="."):
        """Decode independent points in the learned space. This does not certify the interior."""
        if self.model.input_form != "points":
            raise ValueError("direct point queries require a coordinate model")
        if self.spec.get("masks") or "x_edges" in self.spec["grid"]:
            raise ValueError("point queries require an unmasked nodal domain")
        check_keys(case, CASE, "prediction case")
        s = self.sample(case, root, share=True, extra_inputs=())
        args, _ = model_inputs(self.model, s.at_outputs(), self.stats, points=points)
        physical = predict_fields(self.model, args, self.stats, volume=True)
        volume = hasattr(self.model, "volume_axes")
        return dict(id=s.id, **self.source, times=s.t[s.requested].tolist(), timed=s.signature["timed"],
                    input_history=s.input_history,
                    units=self.spec["targets"].copy(), points=np.asarray(points, dtype=float), length_unit="m",
                    surface=None if volume else deepcopy(self.spec.get("surface")), internal_volume=volume,
                    fields={k: physical[k].numpy() for k in self.spec["targets"]},
                    outside=range_flags(s, self.stats), **s.forecast_metadata())

    def predict(self, case, *, root=".", physics=None, observations=None):
        """Return physical fields and optional measurements using the same rules as measure."""
        check_keys(case, CASE, "prediction case")
        extras = evaluation_inputs(self.spec, observation_masks(observations or {}), physics=physics, save=False)
        s = self.sample(case, root, share=True, extra_inputs=extras)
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


def assessment_reference(spec, sample, row, root, regions, rules, *, identify=True):
    """Score the requested labels, retaining the supplied fields for observations and pairing."""
    values = arrays(row.get("truth", {}), root, evaluation=True)
    source, active = assessment_labels(spec, sample, values, regions)
    labels = teacher_labels(spec, sample, source, assessment=True)
    refs = reference_observations(spec, sample, source, rules)
    return labels, active, refs, array_digest(source) if identify else None


def run_prediction(run, source, out, *, model=None, test=False):
    p = Predictor(run, model)
    obj = read_task(source)
    root = Path(source).resolve().parent
    rules = {}
    selection = p.info.get("selection", {})
    regions = selection.get("masks", {})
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
        groups = averaging_groups(cases, selection.get("average", "case"))
        terms = None
        rules = {k: with_quadrature(p.spec, rule, legacy=True)
                 for k, rule in selection.get("observations", {}).items()}
    else:
        check_keys(obj, {"cases", "physics", "save_inputs", "surface"}, "request")
        match_surface(p.spec, obj)
        p.spec = prediction_spec(p.spec, obj)
        cases = list(rows(obj))
        terms = obj.get("physics")
    masks = assessment_masks(rules, regions)
    extras = evaluation_inputs(p.spec, masks, physics=terms)
    folder = output_dir(out)
    index = []
    for i, r in enumerate(cases):
        s = p.sample(r, root, share=True, extra_inputs=extras)
        fields, meta = p.forward(s, terms)
        s = s.at_outputs()
        if test:
            truth, active, refs, digest = assessment_reference(p.spec, s, r, root, regions, rules)
            meta.update(compare_case(p.spec, s, fields, truth, rules, regions=active, references=refs),
                        reference_digest=digest)
        index.append(save_fields(folder, i, fields, meta, s, p.spec, r, masks & s.raw.keys()))
    result = dict(
        stage="test" if test else "prediction",
        **p.source,
        features=p.signature["features"],
        spec=p.spec,
        cases=index,
        source=Path(source).name,
        terms=p.spec["physics"] if terms is None else terms,
    )
    if terms == []:
        result["physics_skipped"] = True
    if regions:
        result["selection_masks"] = regions
    if test:
        quantities = check_teachers(p.spec)
        result["average"] = selection.get("average", "case")
        if groups:
            result["groups"] = groups
        reports = {m["id"]: m for m in index}
        result.update(comparison_metrics(reports, quantities, groups=groups))
        result["input_history"] = dict(Counter(m["input_history"] for m in index))
        new = {k: m for k, m in reports.items() if m["input_history"] == "new"}
        result.update(new_input_metrics(new, quantities, groups, masked=bool(regions)))
        if rules:
            result["observations"] = rules
    save(folder / "index.json", result)
    return result


def features(source, out):
    """Inspect actual arrays without the model, teacher files or fitted statistics."""
    obj = read_task(source)
    root = Path(source).parent
    cases = case_rows(obj, root, inputs_only=True)
    spec = spec_from(obj, inputs_only=True)
    layout = case_layout(spec)
    folder = output_dir(out)
    entries = []
    for i, row in enumerate(cases):
        sample = case_data(spec, row, root, layout=layout)
        if entries and entries[0].get("point_dimensions") != sample.signature.get("point_dimensions"):
            raise ValueError(f"{sample.id}: changed point input dimensions")
        name = f"features_{i:06}.npz"
        # Keep the documented time-first shape, including broadcast static inputs.
        write_npz(folder / name, {**sample.raw, **point_arrays(spec, sample)}, compressed=True)
        entry = dict(id=sample.id, times=sample.t.tolist(), file=name,
                     **_layout_metadata(sample, spec), **sample.signature)
        if sample.origin_time is not None:
            entry["origin_time"] = sample.origin_time
        entries.append(entry)
    if "targets" not in obj:
        del spec["targets"]
    result = dict(spec=spec, cases=entries)
    save(folder / "index.json", result)
    return result
