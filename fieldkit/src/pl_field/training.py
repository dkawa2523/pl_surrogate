"""Fit and compare models with a validation-only selection boundary."""

import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .blocks import HistoryState, recompute
from .data import (
    CaseBuffer,
    FilePath,
    arrays,
    case_data,
    case_layout,
    check_keys,
    check_mask_unit,
    check_scales,
    feature_names,
    field_view,
    file_digest,
    physics_terms,
    require_names,
    save,
    spec_from,
    staged_output,
    write_npz,
)
from .grid import time_widths
from .history import inherit_history, saved_history
from .inference import (assessment_masks, assessment_reference, evaluation_inputs, model_sample,
                        saved_candidate, validate_case, weight_archive)
from .losses import (check_teacher_support, loss_scales, observation_loss, target_fields, teacher_loss,
                     teacher_totals, teacher_weights, validate_teacher_loss)
from .metrics import averaging_groups, comparison_metrics, supervised_labels
from .model_inputs import assemble, frame_inputs, prepare_frames, query_inputs, scalar_inputs
from .models import (build, check_initialization, fit_statistics, forward_frames, input_form, needs_basis_labels,
                     needs_coordinates, network_fields, output_units, prediction_block, prepare_options,
                     restoration_options, trainable_frames)
from .observables import check_observations, check_teachers, teacher_labels, with_quadrature
from .optimization import accumulate, gradient_epochs, prepare_updates
from .physics import evaluate_sample, history_penalty, physics_inputs, physics_support
from .table import initialization_sources, label_paths, partitions, read_task, split_identity, training_groups
from .transforms import (fit_fields, grid_predictions, input_names, normalize_fields, restore_mapping,
                         target_statistics, transform_training)


@dataclass
class _Experiment:
    config: dict
    spec: dict
    split: dict
    data: dict
    layouts: dict
    history: dict[str, float | None]
    training_groups: dict
    scoring: dict
    physical: dict
    comparison: dict | None
    plans: dict
    incomplete: list
    groups: dict | None
    repeated: list[str]
    selection_ids: list[str] | None
    withheld: str | None
    forecasts: set[str]

    def split_summary(self):
        counts = {k: len(v) for k, v in self.split.items()}
        if self.config.get("train_only"):
            return {"counts": counts, "train_only": True}
        return {
            "counts": counts,
            **({"groups": self.groups, "average": "group"} if self.groups else {}),
            "repeated_validation_inputs": self.repeated,
            **({"selection_inputs": "new"} if self.selection_ids is not None else {}),
            **({"selection_withheld": self.withheld} if self.withheld else {}),
        }


def _after_origin(sample, teachers, name):
    """Labels can have their own clock, even when supplied via a full field."""
    clock = teachers.get(name, {}).get("times", sample.t)
    return slice(1, None) if float(sample.origin_time) == float(clock[0]) else slice(None)


def prediction_gaps(options, quantities, forecasts):
    """Copied initial data can be checked but cannot establish forecast skill."""
    if not trainable_frames(options).start:
        return []
    return [f"no forecast reference after origin for {k}" for k in sorted(quantities.keys() - forecasts)]


def validation_support(sample, truth, regions, limits, teachers):
    """Assess required coverage once, before selecting any candidate or epoch."""
    observed, forecasts, incomplete = set(), set(), []
    for name, region in regions.items():
        if region is None:
            raise ValueError(f"{sample.id}: missing selection mask for {name}")
    for name, values in truth.items():
        domain = regions.get(name, sample.domains.get(name))
        valid = torch.isfinite(values)
        if domain is not None:
            valid &= domain
        if valid.any():
            observed.add(name)
            if sample.origin_time is not None and valid[_after_origin(sample, teachers, name)].any():
                forecasts.add(name)
        if name in limits:
            expected = valid.numel() if domain is None else int(domain.sum())
            count = int(valid.sum())
            if not expected or count != expected:
                incomplete.append(f"{sample.id}: incomplete rmse {name} ({count}/{expected} points)")
    if not observed or not regions.keys() <= observed:
        raise ValueError(f"{sample.id}: no validation observations for the requested selection")
    incomplete.extend(f"{sample.id}: missing reference for rmse {k}" for k in limits if k not in truth)
    return observed, forecasts, incomplete


def _initializations(config, root, spec, split, history):
    # All candidates are compared on the same unseen inputs, including in CV.
    sources, inherited = {}, {}
    for name, folder, label in initialization_sources(config):
        run = Path(root) / folder
        info, layout, source = saved_candidate(run, label)
        previous = info["spec"]
        if info.get("target_order") != list(spec["targets"]):
            raise ValueError(f"{name}: initialize_from requires matching ordered targets")
        # Supervision, validation rules and scales belong to the new problem.
        independent = {"features", "teachers", "physics", "physical_scales", "save_inputs"}
        for key in (previous.keys() | spec.keys()) - independent:
            default = "cartesian" if key == "measure" else None
            if previous.get(key, default) != spec.get(key, default):
                raise ValueError(f"{name}: initialize_from differs in {key}")
        inherit_history(history, saved_history(info, layout["signature"]))
        for key, values in info.get("training_groups", {}).items():
            inherited.setdefault(key, set()).update(values)
        sources[name] = run, source, layout, info["models"][label]
    return sources, training_groups(config, split, inherited)


def prepare_experiment(config, root, *, groups=None):
    if not isinstance(config.get("models"), dict):
        raise TypeError("models must map labels to model options")
    if type(config.get("seed", 0)) is not int:
        raise ValueError("seed must be an integer")
    require_names(config["models"], "model labels")
    model_names = {name.lower() for name in config["models"]}
    if len(model_names) != len(config["models"]) or model_names & {"model.json", "summary.json"}:
        raise ValueError("model labels must have distinct output paths, ignoring case")
    if not config["models"]:
        raise ValueError("models is empty")
    spec = spec_from(config)
    split = partitions(config, root, fitting=True)
    train_only = config.get("train_only", False)
    selection = config.get("selection", {})
    quantities = check_teachers(spec)
    masks = _check_selection(selection, spec, quantities)
    average = selection.get("average", "case")
    if groups is None and average != "case":
        # CV resolves every fold in advance. In an ordinary fit the split identity
        # binds test groups too, so check them before opening any labels.
        groups = averaging_groups(split["val"], average)
        averaging_groups(split["test"], average)
    rules = selection.get("observations", {})
    if rules:
        rules = {k: with_quadrature(spec, r) for k, r in rules.items()}
        selection = dict(selection, observations=rules)
        config = dict(config, selection=selection)
    # A single pass supplies the union needed by all candidates and validation.
    # An implicit feature list still means every configured channel.
    required = evaluation_inputs(spec, assessment_masks(rules, masks))
    for opts in config["models"].values():
        features = opts.get("features", spec.get("features")) if isinstance(opts, dict) else None
        if not isinstance(features, list):
            required = None
            break
        required.update(features)
        required.update(physics_inputs(opts.get("internal_physics", ())))
    scoring = {}
    covered = set()
    history, new_coverage, forecasts = {}, set(), set()
    repeated, new_ids = [], []
    incomplete = []
    data = {}
    buffer = CaseBuffer()
    layout = case_layout(spec)
    signature = None
    # Transferred histories determine which convention records the new training rows.
    sources, used_groups = _initializations(config, root, spec, split, history)
    for part in ("train", "val"):
        # Validation cases are compared only against training, never against each other.
        known = history.copy() if part == "val" and split[part] else None
        examples = []
        for row in split[part]:
            s = case_data(spec, row, root, layout=layout, history=known, record=history,
                          transferred=bool(sources), extra_inputs=required)
            physics_support(spec["physics"], s, spec, trace=False)
            # Check physical inputs here. Each candidate selects its derived channels below.
            schema = {k: v for k, v in s.signature.items() if k not in ("available", "features")}
            if signature is not None and signature != schema:
                raise ValueError(f"{s.id}: different feature, time or channel definition. Expected {signature}")
            signature = schema
            output = s.at_outputs()
            if part == "val":
                truth, active, refs, identity = assessment_reference(spec, output, row, root, masks, rules, identify=False)
                observed, later, missing = validation_support(
                    output, truth, active, selection.get("max_rmse", {}), spec.get("teachers", {}))
                covered.update(observed)
                if s.input_history == "known":
                    repeated.append(s.id)
                elif s.input_history == "new":
                    new_ids.append(s.id)
                    new_coverage.update(observed)
                    forecasts.update(later)
                incomplete.extend(missing)
                scoring[s.id] = buffer.keep(active), refs, identity
            else:
                labels = supervised_labels(spec, output, arrays(row.get("truth", {}), root), masks)
                truth = teacher_labels(spec, output, labels, assessment=False)
            if part == "train" and output is not s:
                truth = {k: v if k in spec.get("teachers", {}) else
                         torch.cat((v.new_full((1, *v.shape[1:]), torch.nan), v)) for k, v in truth.items()}
            s.raw = buffer.keep(s.raw)
            s.domains = buffer.keep(s.domains)
            examples.append((s, buffer.keep(truth)))
        data[part] = examples
    if not train_only and covered != quantities.keys():
        raise ValueError("validation must cover all selection targets")
    # Model construction uses the declared source layouts, never a particular case's point cloud.
    _, layouts, _ = layout
    plans = {}
    for name, opt in config["models"].items():
        try:
            plan = _candidate(opt, data, spec, layouts, train_only=train_only)
            initial = _warm_start(sources[name], plan, data, spec, opt["initialize_from"]) if name in sources else None
            plans[name] = plan, initial
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"model {name!r}: {exc}") from exc
    physical, observed = target_statistics(data["train"], spec)
    scales = None if train_only else _comparison_scales(spec, quantities, observed, selection.get("scales", {}))
    withheld = None
    if missing := covered - new_coverage:
        withheld = ("no new validation input with observations for " + ", ".join(sorted(missing))
                    if new_coverage else "all validation inputs repeat training inputs")
    # Narrow the score only in a mixed validation set with evidence for every
    # quantity. A withheld fit still saves a diagnostic checkpoint on all cases.
    selection_ids = new_ids if not withheld and len(new_ids) < len(split["val"]) else None
    return _Experiment(
        config=config, spec=spec, split=split, data=data, history=history, training_groups=used_groups,
        scoring=scoring, physical=physical, comparison=scales, plans=plans, incomplete=incomplete, layouts=layouts,
        groups=groups, repeated=repeated, selection_ids=selection_ids, withheld=withheld, forecasts=forecasts,
    )


def _candidate_signature(source, names):
    """Keep the physical sources, but only this candidate's derived signal columns."""
    signature = dict(source, features=names)
    signature.pop("available", None)
    if "signal_features" in source:
        signature["signal_features"] = sorted(set(names).intersection(source["signal_features"]))
    return signature


def _warm_start(source_data, plan, data, spec, initialization):
    """Bind compatible weights and, when requested, the fitted mapping to this candidate."""
    run, source, layout, saved = source_data
    options, expected, method, _ = plan
    preserve = initialization.get("preserve_mapping", False)
    # Earlier fits included the signal columns computed for neighbouring candidates.
    prior = layout["signature"]
    if expected != _candidate_signature(prior, prior["features"]):
        raise ValueError("initialize_from requires the same input channels and time representation")
    check_initialization(options, method, saved, data, spec, expected, preserve_mapping=preserve)
    if not preserve:
        return run, source, None
    if not isinstance(layout.get("stats"), dict):
        raise ValueError("initialize_from: missing saved transforms")
    return run, dict(source, preserve_mapping=True), layout["stats"]


def _comparison_scales(spec, quantities, observed, specified):
    """Choose common units of error before any candidate transforms the training labels."""
    result = {}
    for name in quantities:
        field = spec.get("teachers", {}).get(name, {}).get("field", name)
        if name in specified:
            result[name] = specified[name]
        elif field not in observed:
            result[name] = spec["physical_scales"][field]
        else:
            std, peak = observed[field]
            if std > 0:
                result[name] = std
            elif len(quantities) == 1:
                result[name] = peak or 1.0  # Preserve single-quantity scores and ordering.
            else:
                raise ValueError(f"constant training field {field!r}: set selection.scales.{name} "
                                 "to compare multiple quantities")
    return result


def _check_selection(selection, spec, quantities):
    check_keys(selection, {"scales", "masks", "max_rmse", "max_residual", "observations", "average"}, "selection")
    check_observations(spec, selection.get("observations", {}), selection=True)
    targets = spec["targets"]
    masks = selection.get("masks", {})
    check_keys(masks, targets.keys() & quantities.keys(), "selection.masks")
    for source in masks.values():
        if isinstance(source, str) and source:
            check_mask_unit(spec, source)
            continue
        check_keys(source, {"truth"}, "selection mask")
        name = source.get("truth")
        if not isinstance(name, str) or not name.strip() or name in targets or name in quantities:
            raise ValueError("selection mask requires a truth key distinct from targets")
    check_scales(selection.get("scales", {}), quantities, "selection.scales")
    check_scales(selection.get("max_rmse", {}), quantities, "selection.max_rmse", allow_zero=True)
    check_scales(
        selection.get("max_residual", {}),
        {t["name"] for t in spec["physics"]},
        "selection.max_residual",
        allow_zero=True,
    )
    return masks


def _training_terms(options, method, spec, sample):
    """Keep the common evaluation operator fixed across all candidates."""
    shared = spec["physics"]
    form = input_form(options, method)
    needs_coordinates(form, shared)
    if "physics_weights" in options:
        weights = options["physics_weights"]
        check_scales(weights, {t["name"] for t in shared}, "physics_weights", allow_zero=True)
        shared = [{**t, "weight": weights.get(t["name"], 0)} for t in shared]
    active = [t for t in shared if t.get("weight", 0)]
    if active and method != "field":
        raise ValueError("this method fits observations only, use physics_weights={} for diagnostics")
    methods = options.get("physics_methods", {})
    check_keys(methods, {t["name"] for t in active}, "physics_methods (weighted terms only)")
    if methods:
        active = [dict(t, method=methods[t["name"]]) if t["name"] in methods else t for t in active]
    extra = options.get("internal_physics", [])
    if "internal_targets" in options or "internal_physics" in options:
        if method != "field" or not options.get("internal_targets") or not extra:
            raise ValueError("internal targets need field training with internal_physics")
        if not isinstance(extra, list) or any(not isinstance(t, dict) or not t.get("weight") for t in extra):
            raise ValueError("internal_physics requires weighted terms")
        active.extend(physics_terms(spec, extra))
    if methods or extra:
        needs_coordinates(form, active)
        physics_support(active, sample, spec, trace=False)
    return active


def _candidate(opt, data, spec, layouts, *, train_only):
    if not isinstance(opt, dict):
        raise TypeError("model options must be an object")
    local = dict(spec, targets=output_units(spec, opt))
    sample = data["train"][0][0]
    names = feature_names(opt.get("features", sample.names), sample.raw)
    signature = _candidate_signature(sample.signature, names)
    if sample.origin_time is not None:
        # Keep fixed-clock inputs unchanged. Only training cases determine the layout.
        origins = {s.origin_time for s, _ in data["train"]}
        if len(origins) == 1:
            signature["fixed_origin"] = sample.origin_time
            if any(s.origin_time != sample.origin_time for s, _ in data["val"]):
                raise ValueError("validation origin_time differs from the fixed training origin_time")
        else:
            if ("elapsed" in sample.signature["available"] or "elapsed" in local["targets"]
                    or "elapsed" in spec.get("teachers", {})):
                raise ValueError("elapsed is reserved for variable origin_time")
            signature["elapsed"] = True
    # Projections share raw arrays with the original case. No feature is recomputed.
    for pairs in data.values():
        for s, _ in pairs:
            if "features" not in opt and s.names != names:
                raise ValueError(f"{s.id}: different generated columns, select common features")
            if missing := set(names) - s.raw.keys():
                raise ValueError(f"{s.id}: unavailable features {sorted(missing)}")
            if opt.get("internal_targets", {}).keys() & s.signature["available"]:
                raise ValueError(f"{s.id}: internal field conflicts with input")
    validate_teacher_loss(opt, local["targets"])
    options = dict(opt, features=names)
    options.pop("initialize_from", None)
    form = input_form(options)
    validation = ((model_sample(s, form, spec["physics"], spec), y) for s, y in data["val"])
    method = prepare_options(options, data, local, layouts=layouts, validation=validation)
    if train_only and method != "field":
        raise ValueError("train_only requires a candidate that trains on fields")
    if method != "direct":
        prepare_updates(options)
    terms = _training_terms(options, method, local, sample)
    if spec.get("teachers"):
        for name, rule in spec["teachers"].items():
            if (any(name in y for _, y in data["train"])
                    and (method != "field" or rule["field"] in options.get("gradient_length", {}))):
                raise ValueError(f"{name}: observed labels need a field loss without grid slopes")
    return options, signature, method, terms


def _trainable_labels(sample, truth, learned, teachers):
    """Count supervision separately from the loss on the full requested trajectory."""
    if not learned.start or sample.requested.start:
        return truth.keys()  # No fixed frame among the requested labels.
    return {k for k, v in truth.items() if torch.isfinite(v[_after_origin(sample, teachers, k)]).any()}


def _case_views(cases, signature):
    """Share the physical data, selecting only this candidate's feature columns."""
    for sample, labels in cases:
        yield replace(sample, names=signature["features"], signature=signature), labels


def _materialize(plan, experiment):
    """Fit transforms on training data and keep basis labels separate from the loss."""
    options, signature, method, terms = plan
    spec = experiment.spec
    moments = dict(experiment.physical)
    for k, entry in sorted(options.get("internal_targets", {}).items()):
        moments[k] = (0., entry["scale"])
    form = input_form(options, method)
    local = dict(spec, targets=output_units(spec, options)) if options.get("internal_targets") else spec
    support = Counter()
    learned = trainable_frames(options)
    training = []
    for s, truth in _case_views(experiment.data["train"], signature):
        required = physics_support(terms, s, local)
        frames = model_sample(s, form, terms, local, required=required)
        if frames is not s:
            truth = field_view(truth, s.requested, preserve=spec.get("teachers", ()))
        if method == "field":
            # Audit and fitting use the same supervision. Keep partially observed tensors.
            available = [k for k, v in truth.items() if torch.isfinite(v).any()]
            if len(available) != len(truth):
                truth = field_view(truth, keys=available)
            support.update(required.keys())
            if not any(mask[learned].any() for mask in required.values()) and not _trainable_labels(
                    frames, truth, learned, spec.get("teachers", {})):
                raise ValueError(f"{s.id}: no observations or differentiable physics terms on trainable frames")
        if options.get("one_step"):
            if terms or truth.keys() != spec["targets"].keys() or any(
                not torch.isfinite(y[1:]).all() for y in truth.values()
            ):
                raise ValueError(f"{s.id}: one_step needs complete grid targets after the origin "
                                 "without observation labels or physics losses")
        training.append((frames, truth))
    if method == "field":
        check_teacher_support(training, spec.get("teachers", {}), options)
    for term in terms:
        if not support[term["name"]]:
            raise ValueError(f"{term['name']}: weighted physics term has no applicable training cases")
    if terms and options.get("loss_average") == "term":
        # Only training sees the adjusted weights. Validation and saved equations retain their scale.
        terms = [dict(t, weight=t["weight"] * (len(training) / support[t["name"]]))
                 if support[t["name"]] < len(training) else t for t in terms]
    stats = fit_statistics(training, moments, options=options, spec=spec)
    training, basis = transform_training(
        training, options, moments, stats, spec, fit_basis=needs_basis_labels(options)
    )
    return training, basis, stats, terms


def _build_candidate(plan, basis, stats, experiment, initial):
    options, signature, method, _ = plan
    sample = basis[0][0]
    shape = [len(stats["in_mean"]), len(stats["scale"]), *sample.shape[1:]]
    model = build(options, shape, spec=experiment.spec, signature=signature, layouts=experiment.layouts,
                  training=basis, stats=stats, method=method)
    label_stats = stats
    if initial:
        run, source, mapping = initial
        # A fitted reference or state scale is part of the map, not a trainable parameter.
        if mapping is not None:
            label_stats = restore_mapping(stats, mapping, options)
        with weight_archive(run, source) as state, torch.no_grad():
            current = model.state_dict()
            if set(state.files) != current.keys():
                raise ValueError("initialize_from: incompatible state keys")
            tensors = current.items() if mapping is not None else model.named_parameters()
            for key, parameter in tensors:
                value = torch.from_numpy(state[key])
                if value.shape != parameter.shape or value.dtype != parameter.dtype or not torch.isfinite(value).all():
                    raise ValueError(f"initialize_from: incompatible or nonfinite parameter {key}")
                parameter.copy_(value)
    return model, shape, label_stats


def audit(config_path: FilePath):
    experiment = prepare_experiment(read_task(config_path), Path(config_path).parent)
    reports = {}
    for name, (plan, initial) in experiment.plans.items():
        options, signature, method, _ = plan
        try:
            training, basis, stats, _ = _materialize(plan, experiment)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"model {name!r}: {exc}") from exc
        sample = training[0][0]
        form = input_form(options, method)
        scalars = scalar_inputs(options, form, signature, len(sample.axes), experiment.layouts)
        reports[name] = {
            "kind": options["kind"],
            "signature": signature,
            "input_form": form,
            **({"scalar_inputs": scalars} if scalars is not None else {}),
            "training": method,
            **({"volume_grid": options["volume_grid"]} if "volume_grid" in options else {}),
            "projected": options["spatial"] if method == "coefficients" else options.get("projected", []),
            "range_order": input_names(sample),
            "training_min": stats["low"].tolist(),
            "training_max": stats["high"].tolist(),
        }
        if experiment.comparison and (gaps := prediction_gaps(options, experiment.comparison, experiment.forecasts)):
            reports[name]["unmet"] = gaps
        if initial:
            with torch.random.fork_rng(devices=[]):
                _build_candidate(plan, basis, stats, experiment, initial)
            reports[name]["initialized_from"] = initial[1]
        del training, basis, stats
    sample = experiment.data["train"][0][0]
    return {
        **experiment.split_summary(),
        "targets": experiment.spec["targets"],
        **{k: experiment.spec[k] for k in ("units", "geometry_units", "teachers", "surface", "map_grids")
           if k in experiment.spec},
        "shape_" + "".join(reversed(sample.axes)): list(sample.shape[1:]),
        "test_truth_used": False,
        **({"unmet": experiment.incomplete, "selection_scales": experiment.comparison}
           if experiment.comparison is not None else {}),
        "models": reports,
    }


def _history_loss(model, sample, stats, supervise, factors, block, radius, physics):
    """Delay scoring until the right stencil is known. Never detach a history boundary."""
    n = len(sample.t)

    def advance(start, state, clock, tail):
        end = min(n, start + block)
        section = slice(start, end)
        part = sample.frame_slice(section)
        args, _ = assemble(model, part, stats)
        carry = HistoryState(state, clock)
        native, pred = network_fields(model, args, stats, raw=part.raw, carry=carry)
        costs = supervise(native, pred, section) if supervise is not None else None
        penalty = sample.t.new_zeros(())
        if physics is not None:
            if tail:
                pred = {k: torch.cat((tail[k], v)) for k, v in pred.items()}
            window = slice(max(0, start - 2 * radius), end)
            score = slice(max(0, start - radius), end if end == n else end - radius)
            penalty = physics(pred, window, score)
            if radius:
                # Clone only the overlap so a view cannot pin the entire block.
                tail = {k: v[-2 * radius:].clone() for k, v in pred.items()}
        return costs, penalty, carry.state, carry.time, tail

    state = clock = tail = None
    totals = penalty = sample.t.new_zeros(())
    for start in range(0, n, block):
        costs, loss, state, clock, tail = recompute(advance, start, state, clock, tail)
        if costs is not None:
            totals = totals + costs
        penalty = penalty + loss
    if supervise is None:
        if not penalty.requires_grad:
            raise ValueError(f"{sample.id}: no observations or differentiable physics terms")
        return penalty
    return teacher_loss(totals, factors) + penalty


def _loss(model, example, stats, spec, terms, unobserved, scales, factors, label_stats):
    s, truth = example
    options = model.options
    targets = spec["targets"]
    deriv = needs_coordinates(model.input_form, terms)
    # Only grid supervision uses a subset. Probes and equations still see all fields.
    indices = [i for i, k in enumerate(targets) if k in truth]
    count = len(indices)
    observations = [k for k in spec.get("teachers", {}) if k in truth]
    inventory = getattr(model, "inventory", ())
    supervise = grid_factors = None
    if count:
        label_scale = label_stats["scale"] if label_stats is not stats else None
        grid_spec = spec
        if count < len(targets):
            grid_spec = dict(spec, targets={k: unit for k, unit in targets.items() if k in truth})
            scales = scales[indices]
            inventory = [indices.index(i) for i in inventory]
        grid_factors = scales.new_tensor([factors[k] for k in grid_spec["targets"]]) if factors else None
        dt = time_widths(s)

        def supervise(native, pred, section):
            fields = grid_predictions(native, targets, stats, options, pred, label_scale=label_scale).movedim(1, 0)
            if count < len(targets):
                fields = fields[indices]
            labels = target_fields(s, field_view(truth, section, keys=grid_spec["targets"]), grid_spec["targets"])
            weights = teacher_weights(grid_spec, s, options, dt=dt[section])
            return teacher_totals(fields.flatten(1)[None], labels[None], weights, scales, options, inventory)

    if (model.input_form == "history" and "initial_features" not in options
            and not (inventory or observations or unobserved) and prediction_block(model, s) < len(s.t)):
        block = math.isqrt(len(s.t))
        radius, physics = history_penalty(terms, s, spec, block) if terms else (0, None)
        if block > 2 * radius:
            return _history_loss(model, s, stats, supervise, grid_factors, block, radius, physics)

    args, coords = assemble(model, s, stats, derivatives=deriv)
    if options.get("one_step"):
        # Reset only training intervals. The origin always comes from the known initial field.
        previous = torch.stack([truth[k][1:-1] for k in targets], 1)
        args = (*args, normalize_fields(previous, stats).to(args[0]))
    native, pred = network_fields(model, args, stats, raw=s.raw)
    supervised = native.new_zeros(())
    if supervise is not None:
        supervised = teacher_loss(supervise(native, pred, slice(None)), grid_factors)
    if observations:
        observed = [observation_loss(spec, s, pred, truth[k], k, label_stats, options) for k in observations]
        if factors:
            supervised = supervised + sum(factors[k] * v for k, v in zip(observations, observed))
        else:
            supervised = (count * supervised + sum(observed)) / (count + len(observed))
    # Spatial autograd can bypass the output tensor in the backward graph.
    # Unit factors leave the field and its derivatives unchanged and expose
    # sensitivity to each unobserved channel through that path as well.
    sensitivity = {}
    if deriv:
        for k in unobserved:
            sensitivity[k] = torch.ones_like(pred[k], requires_grad=True)
            pred[k] = pred[k] * sensitivity[k]
    penalty, _ = evaluate_sample(terms, pred, s, spec, coordinates=coords, training=True)
    if not truth and not penalty.requires_grad:
        raise ValueError(f"{s.id}: no observations or differentiable physics terms")
    if unobserved and penalty.requires_grad:
        checks = [(k, pred[k]) for k in unobserved] + list(sensitivity.items())
        gradients = torch.autograd.grad(
            penalty, [tensor for _, tensor in checks], retain_graph=True, allow_unused=True
        )
        for (k, _), g in zip(checks, gradients):
            if g is not None and torch.isfinite(g).all() and g[trainable_frames(options)].any():
                unobserved.discard(k)
    return supervised + penalty


def _static_batches(model, training, stats, spec, scales, factors, label_stats):
    """Precompute independent frame inputs on the host. Only the current batch needs VRAM."""
    options = model.options
    param = next(model.parameters())
    first = training[0][0]
    w = teacher_weights(spec, first, options, param.device)
    scales = scales.to(param.device)
    grid_factors = scales.new_tensor([factors[k] for k in spec["targets"]]) if factors else None
    affine = {key: stats[key].to(param.device) for key in ("offset", "scale", "fit_scale") if key in stats}
    label_scale = label_stats["scale"].to(param.device) if label_stats is not stats else None
    queries, _ = query_inputs(model, first, stats)
    queries = [q.to(param) for q in queries]
    buffer = CaseBuffer()
    frames = []
    for s, truth in training:
        args = frame_inputs(model, s, stats)
        labels = target_fields(s, truth, spec["targets"])
        values = (*[z.to(param.dtype) for z in args], labels)
        frames.append(buffer.keep(dict(enumerate(values))))

    def loss(indices):
        *args, labels = zip(*(frames[i].values() for i in indices))
        inputs = [torch.cat(x) for x in args]
        inputs.extend(q.expand(len(indices), *q.shape[1:]) for q in queries)
        z = forward_frames(model, prepare_frames(model, inputs))
        pred = grid_predictions(fit_fields(z, affine), spec["targets"], affine, options,
                                label_scale=label_scale).flatten(2)
        truth = torch.stack(labels).to(param.device)
        totals = teacher_totals(pred, truth, w, scales, options, getattr(model, "inventory", ()))
        return teacher_loss(totals, grid_factors)

    return loss


def _fit_fields(model, training, stats, spec, terms, label_stats):
    options = model.options
    spec = dict(spec, targets=model.output_units)
    learned = trainable_frames(options)
    teachers = spec.get("teachers", {})
    observed = {teachers.get(k, {}).get("field", k)
                for s, truth in training for k in _trainable_labels(s, truth, learned, teachers)}
    unobserved = model.output_units.keys() - observed
    # A surface sampled after physical decoding needs its physical scale and full forward path.
    trace = hasattr(model, "volume_axes")
    scales = loss_scales(label_stats, spec, options)
    n = len(training)
    # A subsequent batch mean contributes 1/n per case over an epoch. Keep each
    # teacher's total contribution at 1/number of teachers, even with missing labels.
    factors = None
    if options.get("loss_average") == "term":
        counts = Counter(k for _, truth in training for k in truth)
        factors = {k: n / (len(counts) * count) for k, count in counts.items()}
    # A trajectory, a derivative stencil and a recurrent state never cross cases.
    if (("batch_size" in options or "microbatch" in options)
            and not model.frame_columns.point_groups and not trace and not spec.get("teachers") and not terms and not unobserved
            and not training[0][0].signature["timed"] and all(s.query_grid is None for s, _ in training)):
        loss_for = _static_batches(model, training, stats, spec, scales, factors, label_stats)
        micro = options.get("microbatch", n)
    else:
        micro = 1

        def loss_for(indices):
            return _loss(model, training[indices[0]], stats, spec, terms, unobserved, scales, factors, label_stats)

    def backward(indices, current):
        return accumulate(loss_for, indices, micro, n, current)

    for progress in gradient_epochs(model, n, backward):
        if unobserved:
            raise ValueError(f"no observations or physics gradient for {sorted(unobserved)}")
        yield progress


def _checkpoints(model, method, training, stats, spec, terms, label_stats):
    if method == "direct":
        yield dict(loss=model.fit(training, stats))
        return
    options = model.options
    model.to(options.get("device", "cpu"))
    if method == "coefficients":
        epochs = model.fit_coefficients(training, stats)
    elif method == "field":
        epochs = _fit_fields(model, training, stats, spec, terms, label_stats)
    else:
        raise ValueError(f"unsupported training method {method!r}")
    for progress in epochs:
        epoch = progress["epoch"]
        if epoch == 1 or epoch == options["epochs"] or epoch % options.get("every", 5) == 0:
            yield progress


def _validation(model, data, stats, experiment, incomplete):
    selection = experiment.config.get("selection", {})
    model.eval()
    per_case = {}
    for s, truth in data:
        active, refs, identity = experiment.scoring[s.id]
        per_case[s.id] = validate_case(model, s, experiment.spec, stats, truth, selection.get("observations"),
                                      regions=active, references=refs)
        per_case[s.id].update(identity)
    result = selection_result(
        per_case, experiment.comparison, selection, incomplete,
        groups=experiment.groups, selection_ids=experiment.selection_ids,
    )
    return result, per_case


def selection_result(per_case, comparison, selection, incomplete, *, groups=None, expected_cases=None, selection_ids=None):
    """Apply eligibility limits independently of the field score used to rank candidates."""
    unmet = incomplete.copy()
    for case, entry in per_case.items():
        for name, limit in selection.get("max_residual", {}).items():
            term = entry["physics"][name]
            if not term["count"] or term["max_abs"] > limit:
                unmet.append(f"{case}: residual {name}")
        for name, obs in entry.get("observation_errors", {}).items():
            if obs["max_abs"] is None:
                unmet.append(f"{case}: incomplete observation {name}")
            elif obs["max_abs"] > selection["observations"][name]["max_abs"]:
                unmet.append(f"{case}: observation {name}")
    if expected_cases is not None and len(per_case) != expected_cases:
        # Missing folds cannot establish a pooled RMSE or score. Individual violations still stand.
        return dict(unmet=unmet, score=None)
    result = comparison_metrics(per_case, groups=groups, selection_ids=selection_ids)
    chosen = result.get("selection_metrics", result["metrics"])
    for k, limit in selection.get("max_rmse", {}).items():
        if chosen[k]["rmse"] > limit:
            unmet.append(f"rmse {k}")
    score = sum(chosen[k]["rmse"] / scale for k, scale in comparison.items()) / len(comparison)
    if not math.isfinite(score):
        raise ValueError("nonfinite validation score")
    return dict(result, score=score, selection_scales=comparison, unmet=unmet)


def selection_rank(validation):
    return bool(validation["unmet"]), validation["score"]


def _fit_model(plan, experiment, initial, folder):
    options, signature, method, _ = plan
    training, basis, stats, terms = _materialize(plan, experiment)
    model, shape, label_stats = _build_candidate(plan, basis, stats, experiment, initial)
    del basis  # A separately transformed copy is only needed during construction.
    checkpoints = _checkpoints(model, method, training, stats, experiment.spec, terms, label_stats)
    result = dict(kind=options["kind"], features=options["features"], training=method)
    if initial:
        result["initialized_from"] = initial[1]
    if "volume_grid" in options:
        result["volume_grid"] = options["volume_grid"]
    if experiment.config.get("train_only"):
        # No comparison or intermediate snapshots. The last update defines the asset.
        history = list(checkpoints)
        result["epoch"] = history[-1]["epoch"]
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if any(not torch.isfinite(v).all() for v in weights.values()):
            raise FloatingPointError("nonfinite final weights")
        detail = "training.json"
        record = dict(options=options, history=history)
    else:
        validation_cases = list(_case_views(experiment.data["val"], signature))
        history, best = [], None
        incomplete = experiment.incomplete + prediction_gaps(options, experiment.comparison, experiment.forecasts)
        for progress in checkpoints:
            validation, cases = _validation(model, validation_cases, stats, experiment, incomplete)
            history.append(dict(progress, score=validation["score"], eligible=not validation["unmet"]))
            if best is None or selection_rank(validation) < selection_rank(best[0]):
                snapshot = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
                best = validation, cases, snapshot
                if "epoch" in progress:
                    result["epoch"] = progress["epoch"]
        if best is None:
            raise RuntimeError("training produced no checkpoints")
        validation, selected_cases, weights = best
        result = {**result, **validation}
        detail = "validation.json"
        record = dict(options=options, history=history, cases=selected_cases)
    folder.mkdir()
    write_npz(folder / "weights.npz", weights)
    save(folder / detail, record)
    inputs = {"shape": shape, "signature": signature, "stats": {k: v.tolist() for k, v in stats.items()}}
    return result, inputs


def fit(config_path: FilePath, out: FilePath):
    """Publish all fitted candidates and the evidence used to select them, if any."""
    with staged_output(out) as folder:
        experiment = prepare_experiment(read_task(config_path), Path(config_path).parent)
        return fit_experiment(config_path, experiment, folder)


def fit_experiment(config_path, experiment, folder):
    cfg, spec, split = experiment.config, experiment.spec, experiment.split
    identity = split_identity(cfg, Path(config_path).parent)
    selection = cfg.get("selection", {})
    seed = cfg.get("seed", 0)
    results, params, inputs = {}, {}, {}
    for name, (plan, initial) in experiment.plans.items():
        options, _, method, _ = plan
        try:
            # Seed CPU initialization and only the selected accelerator, preserving the caller's RNG.
            devices = [torch.cuda.current_device()] if options.get("device") == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                torch.default_generator.manual_seed(seed)
                if devices:
                    torch.cuda.manual_seed(seed)
                results[name], inputs[name] = _fit_model(plan, experiment, initial, folder / name)
        except FloatingPointError as exc:
            raise FloatingPointError(f"{name}: {exc}") from exc
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            raise ValueError(f"model {name!r}: {exc}") from exc
        params[name] = restoration_options(options, method)
    summary = experiment.split_summary()
    if cfg.get("train_only"):
        decision = dict(train_only=True, selected=None, reference=None)
        summary.update(stage="training")
    else:
        reference = min(results, key=lambda k: selection_rank(results[k]))
        selected = None if results[reference]["unmet"] or experiment.withheld else reference
        decision = dict(selected=selected, reference=reference, selection=selection)
        summary.update(stage="validation", features=results[reference]["features"])
    summary.update(decision, models=results)
    state = {
        "spec": spec,
        "target_order": list(spec["targets"]),
        "label_paths": label_paths(cfg),
        "weights": {
            name: file_digest(folder / name / "weights.npz")
            for name in results
        },
        "identity": identity,
        # A plain list suffices when none of the stored matches expire.
        "trajectory_ids": (experiment.history if any(t is not None for t in experiment.history.values())
                           else sorted(experiment.history)),
        "inputs": inputs,
        "models": params,
        "seed": seed,
        **decision,
        "splits": {k: [r["id"] for r in v] for k, v in split.items()},
    }
    if experiment.training_groups:
        state["training_groups"] = experiment.training_groups
    initializations = {name: r["initialized_from"] for name, r in results.items() if "initialized_from" in r}
    if initializations:
        state["initializations"] = initializations
    save(folder / "summary.json", summary)
    save(folder / "model.json", state)
    return summary
