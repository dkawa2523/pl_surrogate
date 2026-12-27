"""Fit and compare models with a validation-only selection boundary."""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from .data import (
    arrays,
    case_data,
    case_layout,
    check_keys,
    check_mask_unit,
    check_scales,
    feature_names,
    file_digest,
    label_paths,
    output_dir,
    partitions,
    physics_terms,
    require_names,
    save,
    spec_from,
    selection_mask,
    split_identity,
    truth_fields,
    write_npz,
)
from .inference import evaluate_case
from .losses import observation_loss, loss_scales, target_fields, teacher_loss, teacher_weights, validate_teacher_loss
from .metrics import compare_case, errors, reference_observations, summarize, summarize_observations
from .models import (build, forward_frames, frame_inputs, input_form, model_inputs, needs_coordinates,
                     network_fields, output_units, prepare_frames, prepare_options, restoration_options)
from .observables import check_observed_labels, check_observations, check_teachers
from .optimization import accumulate, gradient_epochs
from .physics import evaluate_sample, validate_physics
from .table import read_task
from .transforms import fit_fields, input_names, statistics, target_statistics, transform_training


@dataclass
class _Experiment:
    config: dict
    spec: dict
    split: dict
    data: dict
    scoring: dict
    physical: dict
    comparison: dict
    plans: dict


def _prepare_experiment(path):
    config = read_task(path)
    root = Path(path).parent
    if not isinstance(config.get("models"), dict):
        raise TypeError("models must map labels to model options")
    if type(config.get("seed", 0)) is not int:
        raise ValueError("seed must be an integer")
    require_names(config["models"], "model labels")
    labels = {name.lower() for name in config["models"]}
    if len(labels) != len(config["models"]) or labels & {"model.json", "summary.json"}:
        raise ValueError("model labels must have distinct output paths, ignoring case")
    if not config["models"]:
        raise ValueError("models is empty")
    spec = spec_from(config)
    split = partitions(config, root)
    selection = config.get("selection", {})
    quantities = check_teachers(spec)
    masks = _check_selection(selection, spec, quantities)
    rules = selection.get("observations", {})
    regions = {v["truth"] for v in masks.values() if isinstance(v, dict)}
    scoring = {}
    covered = set()
    data = {}
    layout = case_layout(spec)
    signature = None
    for part in ("train", "val"):
        examples = []
        for row in split[part]:
            s = case_data(spec, row, root, layout=layout)
            validate_physics(spec, s)
            # Check physical inputs here. Each candidate selects its derived channels below.
            schema = {k: v for k, v in s.signature.items() if k not in ("available", "features")}
            if signature is not None and signature != schema:
                raise ValueError(f"{s.id}: different feature, time or channel definition. Expected {signature}")
            signature = schema
            values = arrays(row.get("truth", {}), root, evaluation=part == "val")
            labels = values
            if part == "val" and regions:
                labels = {k: v for k, v in values.items() if k not in regions}
            output = s.at_outputs()
            truth = truth_fields(output, spec, labels)
            check_observed_labels(spec, output, truth, required=part == "val")
            if part == "train" and output is not s:
                truth = {k: v if k in spec.get("teachers", {}) else
                         torch.cat((v.new_full((1, *v.shape[1:]), torch.nan), v)) for k, v in truth.items()}
            examples.append((s, truth))
            if part == "val":
                active = _selection_domains(output, spec, masks, values)
                observed = {k for k, v in truth.items()
                            if torch.isfinite(v[active[k]] if k in active else v).any()}
                if not observed or not masks.keys() <= observed:
                    raise ValueError(f"{s.id}: no validation observations for the requested selection")
                covered.update(observed)
                scoring[s.id] = active, reference_observations(spec, output, truth, rules)
        data[part] = examples
    if covered != quantities.keys():
        raise ValueError("validation must cover all selection targets")
    plans = {}
    for name, opt in config["models"].items():
        try:
            plans[name] = _candidate(opt, data, spec)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"model {name!r}: {exc}") from exc
    physical = target_statistics(data["train"], spec)
    scales = {name: selection.get("scales", {}).get(
        name, physical[spec.get("teachers", {}).get(name, {}).get("field", name)][1]
    ) for name in quantities}
    return _Experiment(config, spec, split, data, scoring, physical, scales, plans)


def _selection_domains(s, spec, masks, values):
    """Intersect scoring regions with physical domains before accounting for missing labels."""
    restricted = {}
    for k, source in masks.items():
        if isinstance(source, dict):
            name = source["truth"]
            mask = selection_mask(s, spec, values, name)
        else:
            name = source
            if name in s.map_axes:
                raise ValueError(f"{s.id}: selection mask {name} must be on the target grid")
            mask = s.raw.get(name)
        if mask is None or not ((mask == 1) | (mask == 0)).all():
            raise ValueError(f"{s.id}: expected binary selection mask {name}")
        mask = mask.bool()
        restricted[k] = mask & s.domains[k] if k in s.domains else mask
    return restricted


def _check_selection(selection, spec, quantities):
    check_keys(selection, {"scales", "masks", "max_rmse", "max_residual", "observations"}, "selection")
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
    form = input_form(options)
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
        needs_coordinates(form, active)
        validate_physics({**spec, "physics": active}, sample)
    extra = options.get("internal_physics", [])
    if "internal_targets" in options or "internal_physics" in options:
        if method != "field" or not options.get("internal_targets") or not extra:
            raise ValueError("internal targets need field training with internal_physics")
        if not isinstance(extra, list) or any(not isinstance(t, dict) or not t.get("weight") for t in extra):
            raise ValueError("internal_physics requires weighted terms")
        active = active + physics_terms(spec, extra)
        needs_coordinates(form, active)
        validate_physics(dict(spec, physics=active), sample)
    return active


def _view(data, signature):
    return {part: [(replace(s, names=signature["features"], signature=signature), y) for s, y in pairs]
            for part, pairs in data.items()}


def _candidate(opt, data, spec):
    if not isinstance(opt, dict):
        raise TypeError("model options must be an object")
    local = dict(spec, targets=output_units(spec, opt))
    sample = data["train"][0][0]
    names = feature_names(opt.get("features", sample.names), sample.raw)
    signature = {k: v for k, v in sample.signature.items() if k != "available"}
    signature["features"] = names
    if sample.origin_time is not None:
        # Keep fixed-clock inputs unchanged. Only training cases determine the layout.
        origins = {s.origin_time for s, _ in data["train"]}
        if len(origins) == 1:
            signature["fixed_origin"] = sample.origin_time
            if any(s.origin_time != sample.origin_time for s, _ in data["val"]):
                raise ValueError("validation origin_time differs from the fixed training origin_time")
        else:
            if "elapsed" in sample.raw or "elapsed" in local["targets"] or "elapsed" in spec.get("teachers", {}):
                raise ValueError("elapsed is reserved for variable origin_time")
            signature["elapsed"] = True
    # Projections share raw arrays with the original case. No feature is recomputed.
    for pairs in data.values():
        for s, y in pairs:
            if "features" not in opt and s.names != names:
                raise ValueError(f"{s.id}: different generated columns, select common features")
            if missing := set(names) - s.raw.keys():
                raise ValueError(f"{s.id}: unavailable features {sorted(missing)}")
            if s.raw.keys() & opt.get("internal_targets", {}).keys():
                raise ValueError(f"{s.id}: internal field conflicts with input")
    for k in ("every", "epochs", "batch_size", "microbatch"):
        if type(opt.get(k, 1)) is not int or opt.get(k, 1) <= 0:
            raise ValueError(f"{k}: positive integer required")
    for key, choices in (
        ("device", ("cpu", "cuda")),
        ("precision", ("float64", "float32")),
        ("optimizer", ("adam", "adamw")),
        ("schedule", ("constant", "cosine")),
    ):
        if key in opt and opt[key] not in choices:
            raise ValueError(f"{key}: choose from {choices}")
    check_scales({"weight_decay": opt.get("weight_decay", 0)}, {"weight_decay"}, "model", allow_zero=True)
    check_scales({"lr": opt.get("lr", 0.003)}, {"lr"}, "model")
    validate_teacher_loss(opt, local["targets"])
    options, method = prepare_options(opt, _view(data, signature), local)
    if method != "direct":
        options.setdefault("epochs", 100)
    terms = _training_terms(options, method, local, sample)
    if spec.get("teachers"):
        for name, rule in spec["teachers"].items():
            if (any(name in y for _, y in data["train"])
                    and (method != "field" or rule["field"] in options.get("gradient_length", {}))):
                raise ValueError(f"{name}: observed labels need a field loss without grid slopes")
    return options, signature, method, terms


def _materialize(plan, data, spec, physical):
    """Only the current candidate owns fitted statistics and transformed training labels."""
    options, signature, method, terms = plan
    view = _view(data, signature)
    moments = dict(physical)
    for k, entry in sorted(options.get("internal_targets", {}).items()):
        moments[k] = (0., entry["scale"])
    stats = statistics(view["train"], moments, options=options, spec=spec)
    if method != "direct":
        view["train"] = transform_training(view["train"], options, moments, stats, spec,
                                           physical="volume_grid" in options)
    return options, view, stats, method, terms


def _prepared(experiment):
    for name, plan in experiment.plans.items():
        try:
            yield name, _materialize(plan, experiment.data, experiment.spec, experiment.physical)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"model {name!r}: {exc}") from exc


def audit(config_path):
    experiment = _prepare_experiment(config_path)
    reports = {}
    for name, (options, view, stats, method, _) in _prepared(experiment):
        sample = view["train"][0][0]
        reports[name] = {
            "kind": options["kind"],
            "signature": sample.signature,
            "input_form": input_form(options),
            "training": method,
            **({"volume_grid": options["volume_grid"]} if "volume_grid" in options else {}),
            "projected": options["spatial"] if method == "coefficients" else options.get("projected", []),
            "range_order": input_names(sample),
            "training_min": stats["low"].tolist(),
            "training_max": stats["high"].tolist(),
        }
        del view
    return {
        "counts": {k: len(v) for k, v in experiment.split.items()},
        "targets": experiment.spec["targets"],
        **{k: experiment.spec[k] for k in ("teachers", "surface", "map_grids") if k in experiment.spec},
        "shape_" + "".join(reversed(sample.axes)): list(sample.shape[1:]),
        "test_truth_used": False,
        "selection_scales": experiment.comparison,
        "models": reports,
    }


def _loss(model, example, stats, spec, options, terms, unobserved, scales):
    s, truth = example
    targets = spec["targets"]
    deriv = needs_coordinates(model.input_form, terms)
    args, coords = model_inputs(model, s, stats, derivatives=deriv)
    native, pred = network_fields(model, args, stats)
    total = teacher_weights(spec, s, options)
    labels = target_fields(s, truth, targets)
    fields = native.movedim(1, 0).flatten(1)
    supervised = teacher_loss(
        fields[None], labels[None], total, scales, options, getattr(model, "inventory", ())
    )
    observations = [k for k in spec.get("teachers", {}) if k in truth and torch.isfinite(truth[k]).any()]
    if observations:
        count = torch.isfinite(labels).any(dim=1).sum()
        observed = sum(observation_loss(spec, s, pred, truth[k], k, stats, options) for k in observations)
        supervised = (count * supervised + observed) / (count + len(observations))
    # Spatial autograd can bypass the output tensor in the backward graph.
    # Unit factors leave the field and its derivatives unchanged and expose
    # sensitivity to each unobserved channel through that path as well.
    factors = {}
    if deriv:
        for k in unobserved:
            factors[k] = torch.ones_like(pred[k], requires_grad=True)
            pred[k] = pred[k] * factors[k]
    penalty, _ = evaluate_sample(terms, pred, s, spec, coordinates=coords, training=True)
    if unobserved and penalty.requires_grad:
        checks = [(k, pred[k]) for k in unobserved] + list(factors.items())
        gradients = torch.autograd.grad(
            penalty, [tensor for _, tensor in checks], retain_graph=True, allow_unused=True
        )
        for (k, _), g in zip(checks, gradients):
            if g is not None and torch.isfinite(g).all() and g.any():
                unobserved.discard(k)
    if not observations and not penalty.requires_grad and not torch.isfinite(labels).any():
        raise ValueError(f"{s.id}: no observations or differentiable physics terms")
    return supervised + penalty


def _static_batches(model, training, stats, spec, options, scales):
    """Precompute independent frame inputs on the host. Only the current batch needs VRAM."""
    param = next(model.parameters())
    first = training[0][0]
    w = teacher_weights(spec, first, options, param.device)
    scales = scales.to(param.device)
    affine = {key: stats[key].to(param.device) for key in ("offset", "scale", "fit_scale") if key in stats}
    frames = []
    for s, truth in training:
        args, _ = frame_inputs(model, s, stats)
        labels = target_fields(s, truth, spec["targets"])
        if not torch.isfinite(labels).any():
            raise ValueError(f"{s.id}: no observations or differentiable physics terms")
        frames.append((*[z.to(param.dtype) for z in args], labels))

    def loss(indices):
        *args, labels = zip(*(frames[i] for i in indices))
        z = forward_frames(model, prepare_frames(model, [torch.cat(x) for x in args]))
        pred = fit_fields(z, affine).flatten(2)
        truth = torch.stack(labels).to(param.device)
        return teacher_loss(pred, truth, w, scales, options, getattr(model, "inventory", ()))

    return loss


def _validation(model, data, stats, experiment):
    spec = experiment.spec
    selection = experiment.config.get("selection", {})
    model.eval()
    per_case = {}
    for s, truth in data:
        fields, report = evaluate_case(model, s, spec, stats, spec["physics"])
        clock = s.t.tolist() if report and s.requested.start else None
        s = s.at_outputs()
        active, refs = experiment.scoring[s.id]
        entry = compare_case(spec, s, fields, truth, selection.get("observations"), references=refs)
        entry["physics"] = report
        if clock:
            entry["physics_times"] = clock
        if active:
            entry["selection_errors"] = {**entry["errors"], **errors(spec, s, fields, truth, regions=active)}
        per_case[s.id] = entry
    return _selection(per_case, experiment.comparison, selection), per_case


def _selection(per_case, comparison, selection):
    """Apply eligibility limits independently of the field score used to rank candidates."""
    unmet = []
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
    metrics = summarize(v["errors"] for v in per_case.values())
    chosen = summarize(v["selection_errors"] for v in per_case.values()) if selection.get("masks") else metrics
    for k, limit in selection.get("max_rmse", {}).items():
        if chosen[k]["rmse"] > limit:
            unmet.append(f"rmse {k}")
    score = sum(chosen[k]["rmse"] / scale for k, scale in comparison.items()) / len(comparison)
    if not math.isfinite(score):
        raise ValueError("nonfinite validation score")
    result = {"score": score, "selection_scales": comparison, "metrics": metrics, "unmet": unmet}
    if selection.get("masks"):
        result["selection_metrics"] = chosen
    if selection.get("observations"):
        result["observation_errors"] = summarize_observations(
            entry["observation_errors"] for entry in per_case.values()
        )
    return result


def _rank(validation):
    return bool(validation["unmet"]), validation["score"]


def _fit_fields(model, training, stats, spec, terms):
    options = model.options
    spec = dict(spec, targets=model.output_units)
    observed = {spec.get("teachers", {}).get(k, {}).get("field", k)
                for _, y in training for k, v in y.items() if torch.isfinite(v).any()}
    unobserved = model.output_units.keys() - observed
    # A surface sampled after physical decoding needs its physical scale and full forward path.
    trace = hasattr(model, "volume_axes")
    scales = loss_scales({"scale": stats["scale"]} if trace else stats, spec, options)
    n = len(training)
    # A trajectory, a derivative stencil and a recurrent state never cross cases.
    if (("batch_size" in options or "microbatch" in options)
            and not trace and not spec.get("teachers") and not terms and not unobserved
            and not training[0][0].signature["timed"] and all(s.query_grid is None for s, _ in training)):
        loss_for = _static_batches(model, training, stats, spec, options, scales)
        micro = options.get("microbatch", n)
    else:
        micro = 1

        def loss_for(indices):
            return _loss(model, training[indices[0]], stats, spec, options, terms, unobserved, scales)

    def backward(indices, current):
        return accumulate(loss_for, indices, micro, n, current)

    for progress in gradient_epochs(model, n, backward):
        if unobserved:
            raise ValueError(f"no observations or physics gradient for {sorted(unobserved)}")
        yield progress


def _checkpoints(model, method, training, stats, spec, terms):
    if method == "direct":
        yield dict(loss=model.fit(training, stats))
        return
    options = model.options
    model.to(options.get("device", "cpu"))
    if method == "coefficients":
        epochs = model.fit_coefficients(training, stats)
    else:
        epochs = _fit_fields(model, training, stats, spec, terms)
    for progress in epochs:
        epoch = progress["epoch"]
        if epoch == 1 or epoch == options["epochs"] or epoch % options.get("every", 5) == 0:
            yield progress


def _fit_model(candidate, experiment, shape, folder):
    options, data, stats, method, terms = candidate
    spec = experiment.spec
    model = build(options, shape, spec=spec, signature=data["train"][0][0].signature,
                  training=data["train"], stats=stats)
    history, best = [], None
    for progress in _checkpoints(model, method, data["train"], stats, spec, terms):
        validation, cases = _validation(model, data["val"], stats, experiment)
        history.append(dict(progress, score=validation["score"], eligible=not validation["unmet"]))
        if best is None or _rank(validation) < _rank(best):
            best = dict(kind=options["kind"], features=options["features"], training=method, **validation)
            if "volume_grid" in options:
                best["volume_grid"] = options["volume_grid"]
            if "epoch" in progress:
                best["epoch"] = progress["epoch"]
            weights = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
            selected_cases = cases
    folder.mkdir()
    write_npz(folder / "weights.npz", weights)
    save(
        folder / "validation.json",
        {"options": options, "history": history, "cases": selected_cases},
    )
    return best


def fit_files(info, *, validation=False):
    """Relative files for all candidates, given model.json or the fit summary."""
    models = info["models"]
    if not isinstance(models, dict) or not models or (
        info["selected"] is not None and info["selected"] not in models
    ):
        raise ValueError("invalid model selection")
    require_names(models, "model labels")
    root, detail = (
        ("summary.json", "validation.json") if validation else ("model.json", "weights.npz")
    )
    return [root, *(f"{label}/{detail}" for label in models)]


def fit(config_path, out):
    experiment = _prepare_experiment(config_path)
    cfg, spec, split = experiment.config, experiment.spec, experiment.split
    identity = split_identity(cfg, Path(config_path).parent)
    folder = output_dir(out)
    selection = cfg.get("selection", {})
    results, params, inputs = {}, {}, {}
    for name, candidate in _prepared(experiment):
        options, data, stats, _, _ = candidate
        torch.manual_seed(cfg.get("seed", 0))
        sample = data["train"][0][0]
        shape = [len(stats["in_mean"]), len(stats["scale"]), *sample.shape[1:]]
        try:
            results[name] = _fit_model(candidate, experiment, shape, folder / name)
        except FloatingPointError as exc:
            raise FloatingPointError(f"{name}: {exc}") from exc
        params[name] = restoration_options(options)
        inputs[name] = {
            "shape": shape,
            "signature": sample.signature,
            "stats": {k: v.tolist() for k, v in stats.items()},
        }
        del candidate, data, stats
    reference = min(results, key=lambda k: _rank(results[k]))
    selected = None if results[reference]["unmet"] else reference
    summary = {
        "stage": "validation",
        "selected": selected,
        "reference": reference,
        "selection": selection,
        "models": results,
        "features": results[reference]["features"],
        "counts": {k: len(v) for k, v in split.items()},
    }
    state = {
        "spec": spec,
        "target_order": list(spec["targets"]),
        "label_paths": label_paths(cfg),
        "weights": {
            name: file_digest(folder / name / "weights.npz")
            for name in results
        },
        "identity": identity,
        "inputs": inputs,
        "models": params,
        "seed": cfg.get("seed", 0),
        "selected": selected,
        "reference": reference,
        "selection": selection,
        "splits": {k: [r["id"] for r in v] for k, v in split.items()},
    }
    save(folder / "summary.json", summary)
    save(folder / "model.json", state)
    return summary
