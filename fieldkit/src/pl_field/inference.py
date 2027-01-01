"""Run a fitted predictor and evaluate physical fields during validation or after restoration."""

import math
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import repeat
from pathlib import Path

import numpy as np
import torch

from .blocks import HistoryState
from .data import (
    CASE, CaseBuffer, FilePath, arrays, case_data, case_layout, check_keys, feature_names, field_view,
    loads, physical_id, physics_terms, point_arrays,
    require_names, resolve_maps, saved_inputs,
    spec_from, staged_output, stream_digest,
)
from .history import array_digest, saved_history
from .input_evidence import effective_keys, frame_keys, point_keys
from .metrics import (assessment_labels, averaging_groups, compare_case, comparison_metrics,
                      new_input_metrics, reference_observations)
from .model_inputs import assemble
from .models import build, check_query, needs_coordinates, predict_fields, prediction_block
from .observables import check_teachers, observation_masks, observe_fields, teacher_labels, with_quadrature
from .point_inputs import comparison_points
from .physics import evaluate_sample, physics_inputs, validate_physics
from .results import (features as features, layout_metadata, match_surface, reference_identity, save_fields,
                      save_prediction_index)
from .table import label_paths, partitions, read_task, rows, split_identity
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


def _comparison_keys(args, model, sample, resolution):
    """Fingerprint what each requested output can see, after projection and casting."""
    first = sample.requested.start or 0
    intervals = repeat((None, None))
    if resolution:
        (direct, values, radius), = resolution
        args = (direct, *args[1:]) if direct is not None else args[1:]
        if values is not None:
            values = values.detach().double().cpu().numpy()
            radius = radius.detach().double().cpu().numpy()
            intervals = ((None, (values[i], radius[i])) for i in range(first, len(sample.t)))
    if model.frame_columns.point_groups:
        fixed, clouds = args
        args = (fixed,)
        intervals = point_keys(comparison_points(model.options, clouds), range(first, len(sample.t)))
    arrays = [x.detach().cpu().numpy() for x in args]
    grouped = model.comparison_inputs(sample, *arrays) if hasattr(model, "comparison_inputs") else None
    parts = None
    if grouped is not None:
        direct, parts = grouped
        arrays = [direct]
    # Only the network carries history. The direct path restores the current frame.
    bases = [sample.raw[k].numpy() for k in model.options.get("residual_from", {}).values()]
    return effective_keys(sample, model.input_form, arrays, bases, intervals, parts)


def _run_frames(model, sample, stats, comparison, *, derivatives=False, targets=None, buffer=None):
    """Accumulate complete physical fields. A recurrent state belongs to this case only."""
    n = len(sample.t)
    stream = (model.input_form == "history" and targets is not None and buffer is not None
              and stats["scale"].device.type == "cpu"
              and buffer.needs_storage(math.prod(sample.shape) * len(targets) * stats["scale"].element_size()))
    block = n if derivatives else prediction_block(model, sample, stream_history=stream)
    carry = HistoryState() if stream and block < n else None
    trajectory = None
    # Design evidence is cumulative. Interval drives are aligned on the full clock.
    if carry is not None and (comparison is not None or "initial_features" in model.options):
        trajectory, _ = assemble(model, sample, stats)
        if comparison is not None:
            comparison.extend(_comparison_keys(trajectory, model, sample, []))
    fields = {}
    for start in range(0, n, block):
        section = slice(start, start + block)
        part = sample if block >= n else sample.frame_slice(section)
        if trajectory is not None:
            args = tuple(x[section] for x in trajectory)
            coords = None
        else:
            resolution = [] if comparison is not None else None
            args, coords = assemble(model, part, stats, derivatives=derivatives, resolution=resolution)
            if comparison is not None:
                comparison.extend(_comparison_keys(args, model, part, resolution))
                del resolution
        if targets is not None:
            values = predict_fields(model, args, stats, raw=part.raw, carry=carry)
            values = {k: values[k] for k in targets}
            if block >= n:
                return values, coords
            stored = buffer.write_frames(values, start, n) if buffer is not None else None
            if stored is not None:
                fields = stored
            else:
                if not start or buffer is not None:
                    # If scratch space ran out, retain the completed prefix before continuing in RAM.
                    arrays = {k: v.new_empty((n, *v.shape[1:])) for k, v in values.items()}
                    if start:
                        for key in arrays:
                            arrays[key][:start] = fields[key]
                    fields, buffer = arrays, None
                for key in values:
                    fields[key][section] = values[key]
            del values
        del args
    return fields, None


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


def evaluate_case(model, sample, spec, stats, terms, *, comparison=None, buffer=None):
    """Use identical physical predictions and residuals in selection and inference."""
    sample = model_sample(sample, model.input_form, terms, spec)
    deriv = needs_coordinates(model.input_form, terms)
    if deriv and hasattr(model, "volume_axes"):
        raise ValueError("autograd on a volume cannot serve as a surface derivative")
    with torch.set_grad_enabled(deriv):
        pred, coords = _run_frames(model, sample, stats, comparison, derivatives=deriv,
                                   targets=spec["targets"], buffer=buffer)
        _, report = evaluate_sample(terms, pred, sample, spec, coordinates=coords)
    if deriv:
        pred = {k: v.detach() for k, v in pred.items()}
    return field_view(pred, sample.requested), report


def validate_case(model, sample, spec, stats, truth, rules, *, regions, references):
    """Score a checkpoint or a restored candidate on the same physical support."""
    fields, physics = evaluate_case(model, sample, spec, stats, spec["physics"])
    result = compare_case(spec, sample.at_outputs(), fields, truth, rules,
                          references=references, regions=regions)
    return {**result, "physics": physics, **sample.forecast_metadata()}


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
    def __init__(self, run: FilePath, model: str | None = None):
        self.folder = Path(run)
        info, layout, source = saved_candidate(run, model)
        self.info = info
        self._known = saved_history(info, layout["signature"])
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
                           transferred=bool(self.info.get("initializations")), extra_inputs=extra_inputs)
        return self._view(sample)

    def _view(self, sample):
        """Candidates from one fit share physical inputs, but choose their own columns and grid support."""
        if sample.names != self.signature["features"]:
            names = feature_names(self.signature["features"], sample.raw)
            sample = replace(sample, names=names, signature=dict(sample.signature, features=names))
        check_query(self.model.options, sample, self.signature)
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
        return frame_keys(arrays, sample, self.model.input_form, prefix=(fixed + repr(keys)).encode())

    def design_load(self, sample, *, predict, physics=None):
        """Keep physical and actual predictor inputs paired for a single load."""
        frames = []
        if predict:
            result = self.forward(sample, physics, comparison=frames, buffer=CaseBuffer())
        else:
            result = None
            with torch.no_grad():
                # A comparison-only load never evaluates equations.
                s = model_sample(sample, self.model.input_form, (), self.spec)
                _run_frames(self.model, s, self.stats, frames)
        return (sample.trajectory, frames), result

    def forward(self, s, physics=None, *, comparison=None, buffer=None):
        terms = self.spec["physics"] if physics is None else physics_terms(self.spec, physics)
        fields, report = evaluate_case(self.model, s, self.spec, self.stats, terms,
                                       comparison=comparison, buffer=buffer)
        meta = {
            "id": s.id,
            "times": s.t[s.requested].tolist(),
            "input_id": s.fingerprint,
            "input_history": s.input_history,
            "realized": s.realized,
            "outside": range_flags(s, self.stats, history=self.model.input_form == "history",
                                   options=self.model.options, spec=self.spec),
            "physics": report,
            **layout_metadata(s, self.spec),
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
        args, _ = assemble(self.model, s.at_outputs(), self.stats, points=points)
        physical = predict_fields(self.model, args, self.stats, volume=True)
        volume = hasattr(self.model, "volume_axes")
        return dict(id=s.id, **self.source, times=s.t[s.requested].tolist(), timed=s.signature["timed"],
                    input_history=s.input_history,
                    units=self.spec["targets"].copy(), points=np.asarray(points, dtype=float), length_unit="m",
                    surface=None if volume else deepcopy(self.spec.get("surface")), internal_volume=volume,
                    fields={k: physical[k].numpy() for k in self.spec["targets"]},
                    outside=range_flags(s, self.stats), **s.forecast_metadata())

    def predict(self, case, *, root: FilePath = ".", physics=None, observations=None):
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
    return labels, active, refs, reference_identity(source if identify else None, active)


def run_prediction(run: FilePath, source: FilePath, out: FilePath, *, model: str | None = None, test: bool = False):
    p = Predictor(run, model)
    obj = read_task(source)
    root = Path(source).resolve().parent
    rules = {}
    selection = p.info.get("selection", {})
    regions = selection.get("masks", {})
    groups = None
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

    def predict_case(i, r):
        s = p.sample(r, root, share=True, extra_inputs=extras)
        fields, meta = p.forward(s, terms, buffer=CaseBuffer())
        s = s.at_outputs()
        if test:
            truth, active, refs, identity = assessment_reference(p.spec, s, r, root, regions, rules)
            meta.update(compare_case(p.spec, s, fields, truth, rules, regions=active, references=refs),
                        **identity)
        return save_fields(folder, i, fields, meta, s, p.spec, r, masks & s.raw.keys())

    with staged_output(out) as folder:
        index = [predict_case(i, r) for i, r in enumerate(cases)]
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
        save_prediction_index(folder, result)
        return result
