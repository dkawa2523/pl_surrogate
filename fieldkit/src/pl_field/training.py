"""Fit and compare models with a validation-only selection boundary."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .data import (
    arrays,
    case_data,
    check_keys,
    check_scales,
    feature_names,
    file_digest,
    label_paths,
    output_dir,
    partitions,
    require_names,
    save,
    spec_from,
    split_identity,
    truth_fields,
)
from .inference import evaluate_case
from .losses import loss_scales, target_fields, teacher_loss, teacher_weights, validate_teacher_loss
from .metrics import (check_observations, errors, observation_errors, reference_observations,
                      summarize, summarize_observations)
from .models import (build, forward_frames, input_form, model_inputs, needs_coordinates,
                     network_fields, prepare_options)
from .physics import evaluate_physics, validate_physics
from .table import read_task
from .transforms import fit_fields, input_names, statistics, transform_training


def prepare(config, root):
    spec = spec_from(config)
    split = partitions(config, root)
    selection = config.get("selection", {})
    masks = _check_selection(selection, spec)
    rules = selection.get("observations", {})
    regions = {v["truth"] for v in masks.values() if isinstance(v, dict)}
    scoring = {}
    covered = set()
    data = {}
    signature = None
    for part in ("train", "val"):
        examples = []
        for row in split[part]:
            s = case_data(spec, row, root)
            validate_physics(spec, s)
            # Check physical inputs here. Each candidate selects its derived channels below.
            schema = {k: v for k, v in s.signature.items() if k not in ("available", "features")}
            if signature is not None and signature != schema:
                raise ValueError(f"{s.id}: different feature, time or channel definition. Expected {signature}")
            signature = schema
            values = arrays(row.get("truth", {}), root)
            labels = values
            if part == "val" and regions:
                labels = {k: v for k, v in values.items() if k not in regions}
            truth = truth_fields(s, spec, labels)
            examples.append((s, truth))
            if part == "val":
                active = _selection_truth(s, truth, masks, values)
                observed = {k for k, v in active.items() if torch.isfinite(v).any()}
                if not observed or not masks.keys() <= observed:
                    raise ValueError(f"{s.id}: no validation observations for the requested selection")
                covered.update(observed)
                scoring[s.id] = active, reference_observations(spec, s, truth, rules)
        data[part] = examples
    if covered != spec["targets"].keys():
        raise ValueError("validation must cover all selection targets")
    return spec, split, data, scoring


def _selection_truth(s, truth, masks, values):
    """Keep validation-only regions out of model inputs and full-field errors."""
    restricted = dict(truth)
    for k, source in masks.items():
        if isinstance(source, dict):
            name = source["truth"]
            a = np.asarray(values.get(name), dtype=np.float64)
            if a.shape not in (s.shape, s.shape[1:]):
                raise ValueError(f"{s.id}: expected selection mask {name} with shape {s.shape} or {s.shape[1:]}")
            mask = torch.from_numpy(a)
        else:
            name = source
            mask = s.raw.get(name)
        if mask is None or not ((mask == 1) | (mask == 0)).all():
            raise ValueError(f"{s.id}: expected binary selection mask {name}")
        if k in truth:
            restricted[k] = truth[k].masked_fill(mask == 0, float("nan"))
    return restricted


def _check_selection(selection, spec):
    check_keys(selection, {"scales", "masks", "max_rmse", "max_residual", "observations"}, "selection")
    check_observations(spec, selection.get("observations", {}), selection=True)
    targets = spec["targets"]
    masks = selection.get("masks", {})
    check_keys(masks, targets, "selection.masks")
    for source in masks.values():
        if isinstance(source, str) and source:
            continue
        check_keys(source, {"truth"}, "selection mask")
        name = source.get("truth")
        if not isinstance(name, str) or not name.strip() or name in targets:
            raise ValueError("selection mask requires a truth key distinct from targets")
    check_scales(selection.get("scales", {}), targets, "selection.scales")
    check_scales(selection.get("max_rmse", {}), targets, "selection.max_rmse", allow_zero=True)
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
    return active


def _candidate(opt, data, spec):
    if not isinstance(opt, dict):
        raise TypeError("model options must be an object")
    sample = data["train"][0][0]
    names = feature_names(opt.get("features", sample.names), sample.raw)
    signature = {k: v for k, v in sample.signature.items() if k != "available"}
    signature["features"] = names
    # Projections share raw arrays with the original case. No feature is recomputed.
    view = {}
    for part, pairs in data.items():
        view[part] = []
        for s, y in pairs:
            if "features" not in opt and s.names != names:
                raise ValueError(f"{s.id}: different generated columns, select common features")
            if missing := set(names) - s.raw.keys():
                raise ValueError(f"{s.id}: unavailable features {sorted(missing)}")
            view[part].append((replace(s, names=names, signature=signature), y))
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
    validate_teacher_loss(opt, spec["targets"])
    options, method = prepare_options(opt, view, spec)
    terms = _training_terms(options, method, spec, sample)
    stats = statistics(
        view["train"], spec["targets"], spec.get("physical_scales", {}),
        options=options, masks=spec.get("masks"),
    )
    if method != "direct":
        view["train"] = transform_training(view["train"], options, spec["targets"], stats)
    return options, view, stats, method, terms


def _prepare_experiment(path):
    cfg = read_task(path)
    spec, split, data, scoring = prepare(cfg, Path(path).parent)
    if not isinstance(cfg.get("models"), dict):
        raise TypeError("models must map labels to model options")
    if type(cfg.get("seed", 0)) is not int:
        raise ValueError("seed must be an integer")
    require_names(cfg["models"], "model labels")
    if not cfg["models"]:
        raise ValueError("models is empty")
    candidates = {}
    for name, opt in cfg["models"].items():
        try:
            candidates[name] = _candidate(opt, data, spec)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"model {name!r}: {exc}") from exc
    return cfg, spec, split, candidates, scoring


def audit(config_path):
    _, spec, split, candidates, _ = _prepare_experiment(config_path)
    reports = {}
    for name, (options, data, stats, method, _) in candidates.items():
        sample = data["train"][0][0]
        reports[name] = {
            "kind": options["kind"],
            "signature": sample.signature,
            "input_form": input_form(options),
            "training": method,
            "projected": options["spatial"] if method == "coefficients" else options.get("projected", []),
            "range_order": input_names(sample),
            "training_min": stats["low"].tolist(),
            "training_max": stats["high"].tolist(),
        }
    return {
        "counts": {k: len(v) for k, v in split.items()},
        "targets": spec["targets"],
        "shape_yx": list(sample.shape[1:]),
        "test_truth_used": False,
        "models": reports,
    }


def _loss(model, example, stats, spec, options, terms, unobserved, scales):
    s, truth = example
    targets = spec["targets"]
    deriv = needs_coordinates(model.input_form, terms)
    native, pred, coords = network_fields(model, s, targets, stats, derivatives=deriv)
    total = teacher_weights(spec, s, options)
    labels = target_fields(s, truth, targets)
    fields = native.movedim(1, 0).flatten(1)
    supervised = teacher_loss(
        fields[None], labels[None], total, scales, options, getattr(model, "inventory", ())
    )
    # Spatial autograd can bypass the output tensor in the backward graph.
    # Unit factors leave the field and its derivatives unchanged and expose
    # sensitivity to each unobserved channel through that path as well.
    factors = {}
    if deriv:
        for k in unobserved:
            factors[k] = torch.ones_like(pred[k], requires_grad=True)
            pred[k] = pred[k] * factors[k]
    penalty, _ = evaluate_physics(
        terms, pred, s.raw, s.x, s.y, s.t, coordinates=coords, training=True,
        grid=spec["grid"], masks=spec.get("masks")
    )
    if unobserved and penalty.requires_grad:
        checks = [(k, pred[k]) for k in unobserved] + list(factors.items())
        gradients = torch.autograd.grad(
            penalty, [tensor for _, tensor in checks], retain_graph=True, allow_unused=True
        )
        for (k, _), g in zip(checks, gradients):
            if g is not None and torch.isfinite(g).all() and g.any():
                unobserved.discard(k)
    if not penalty.requires_grad and not torch.isfinite(labels).any():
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
        args, _ = model_inputs(model, s, stats)
        labels = target_fields(s, truth, spec["targets"])
        if not torch.isfinite(labels).any():
            raise ValueError(f"{s.id}: no observations or differentiable physics terms")
        frames.append((*[z.to(param.dtype) for z in args], labels))

    def loss(indices):
        *args, labels = zip(*(frames[i] for i in indices))
        z = forward_frames(model, [torch.cat(x) for x in args])
        pred = fit_fields(z, affine).flatten(2)
        truth = torch.stack(labels).to(param.device)
        return teacher_loss(pred, truth, w, scales, options, getattr(model, "inventory", ()))

    return loss


def _validation(model, data, stats, spec, selection, scoring):
    model.eval()
    per_case = {}
    for s, truth in data:
        fields, report = evaluate_case(model, s, spec, stats, spec["physics"])
        entry = {"errors": errors(spec, s, fields, truth), "physics": report}
        active, refs = scoring[s.id]
        if selection.get("masks"):
            entry["selection_errors"] = errors(spec, s, fields, active)
        if rules := selection.get("observations"):
            entry["observation_errors"] = observation_errors(spec, s, fields, refs, rules)
        per_case[s.id] = entry
    return _selection(per_case, stats, spec, selection), per_case


def _selection(per_case, stats, spec, selection):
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
    scales = {
        k: selection.get("scales", {}).get(k, float(stats["scale"][i]))
        for i, k in enumerate(spec["targets"])
    }
    score = sum(chosen[k]["rmse"] / scales[k] for k in scales) / len(chosen)
    if not math.isfinite(score):
        raise ValueError("nonfinite validation score")
    result = {"score": score, "selection_scales": scales, "metrics": metrics, "unmet": unmet}
    if selection.get("masks"):
        result["selection_metrics"] = chosen
    if selection.get("observations"):
        result["observation_errors"] = summarize_observations(
            entry["observation_errors"] for entry in per_case.values()
        )
    return result


def _rank(validation):
    return bool(validation["unmet"]), validation["score"]


def _fit_model(name, candidate, spec, shape, selection, scoring, folder):
    options, data, stats, method, terms = candidate
    model = build(options, shape, spec=spec, training=data["train"], stats=stats)
    if method == "direct":
        loss = model.fit(data["train"], stats)
        validation, cases = _validation(model, data["val"], stats, spec, selection, scoring)
        history = [
            dict(epoch=1, updates=1, loss=loss, score=validation["score"], eligible=not validation["unmet"])
        ]
        _save_fit(folder, options, model.state_dict(), history, cases)
        return dict(epoch=1, kind=options["kind"], features=options["features"], **validation)
    model.to(options.get("device", "cpu"))
    optimizer = torch.optim.AdamW if options.get("optimizer") == "adamw" else torch.optim.Adam
    opt = optimizer(
        model.parameters(), lr=options.get("lr", 0.003), weight_decay=options.get("weight_decay", 0)
    )
    epochs = options.get("epochs", 100)
    schedule = None
    if options.get("schedule") == "cosine":
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    training = data["train"]
    n = len(training)
    batch = options.get("batch_size", n)
    rng = torch.Generator().manual_seed(torch.initial_seed())
    unobserved = {
        k
        for k in spec["targets"]
        if not any(k in y and torch.isfinite(y[k]).any() for _, y in data["train"])
    }
    best = None
    history = []
    updates = 0
    micro = options.get("microbatch", batch)
    paired_loss = update_readout = None
    if method == "coefficients":
        loss_for, paired_loss, update_readout = model.coefficient_objective(training, stats)
    else:
        scales = loss_scales(stats, spec, options)
        # A trajectory, a derivative stencil and a recurrent state never cross cases.
        static = (
            ("batch_size" in options or "microbatch" in options)
            and not terms
            and not unobserved
            and not training[0][0].signature["timed"]
        )
        if static:
            loss_for = _static_batches(model, training, stats, spec, options, scales)
        else:
            micro = 1

            def loss_for(indices):
                return _loss(model, training[indices[0]], stats, spec, options, terms, unobserved, scales)

    for epoch in range(1, epochs + 1):
        model.train()
        current = 0.0
        order = torch.randperm(n, generator=rng).tolist() if batch < n else range(n)
        for start in range(0, n, batch):
            indices = order[start : start + batch]
            opt.zero_grad(set_to_none=True)
            if paired_loss is not None:
                # Pairs span cases. Sample once per update, independent of
                # how the coefficient batch is split for memory.
                paired = paired_loss()
                if not torch.isfinite(paired):
                    raise FloatingPointError(f"{name}: nonfinite profile loss at epoch {epoch}")
                paired.backward()
                current += paired.item() * len(indices) / n
            for i in range(0, len(indices), micro):
                chunk = indices[i : i + micro]
                loss = loss_for(chunk)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name}: nonfinite training loss at epoch {epoch}")
                (loss * (len(chunk) / len(indices))).backward()
                current += loss.item() * len(chunk) / n
            finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
            if finite and not torch.stack(finite).all():
                raise FloatingPointError(f"{name}: nonfinite gradient at epoch {epoch}")
            opt.step()
            updates += 1
        if unobserved:
            raise ValueError(f"no observations or physics gradient for {sorted(unobserved)}")
        if schedule is not None:
            schedule.step()
        if update_readout is not None:
            update_readout(epoch == epochs)
        if epoch % options.get("every", 5) == 0 or epoch == 1 or epoch == epochs:
            validation, cases = _validation(model, data["val"], stats, spec, selection, scoring)
            history.append(
                {
                    "epoch": epoch,
                    "updates": updates,
                    "loss": current,
                    "score": validation["score"],
                    "eligible": not validation["unmet"],
                }
            )
            if best is None or _rank(validation) < _rank(best):
                best = dict(
                    epoch=epoch,
                    kind=options["kind"],
                    features=options["features"],
                    **validation,
                )
                weights = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
                selected_cases = cases
    _save_fit(folder, options, weights, history, selected_cases)
    return best


def _save_fit(folder, options, weights, history, selected_cases):
    folder.mkdir()
    np.savez(folder / "weights.npz", **{k: v.numpy() for k, v in weights.items()})
    save(
        folder / "validation.json",
        {"options": options, "history": history, "cases": selected_cases},
    )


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
    cfg, spec, split, candidates, scoring = _prepare_experiment(config_path)
    identity = split_identity(cfg, Path(config_path).parent)
    folder = output_dir(out)
    selection = cfg.get("selection", {})
    results, params, inputs = {}, {}, {}
    for name, candidate in candidates.items():
        options, data, stats, _, _ = candidate
        torch.manual_seed(cfg.get("seed", 0))
        sample = data["train"][0][0]
        shape = [len(stats["in_mean"]), len(spec["targets"]), *sample.shape[1:]]
        results[name] = _fit_model(name, candidate, spec, shape, selection, scoring, folder / name)
        params[name] = options
        inputs[name] = {
            "shape": shape,
            "signature": sample.signature,
            "stats": {k: v.tolist() for k, v in stats.items()},
        }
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
