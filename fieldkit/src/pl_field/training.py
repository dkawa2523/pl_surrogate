"""Fit and compare models with a validation-only selection boundary."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import (
    case_data,
    check_keys,
    file_digest,
    label_paths,
    output_dir,
    partitions,
    read_truth,
    require_names,
    save,
    spec_from,
    split_identity,
)
from .grid import space_widths, widths
from .metrics import errors, summarize
from .models import build, forward_frames, model_inputs, network_fields, predict_fields, prepare_options
from .physics import evaluate_physics
from .table import read_task
from .transforms import input_names, statistics, transform_training


def prepare(config, root):
    spec = spec_from(config)
    split = partitions(config, root)
    data = {}
    signature = None
    for part in ("train", "val"):
        examples = []
        for row in split[part]:
            s = case_data(spec, row, root, signature)
            signature = {k: v for k, v in s.signature.items() if k != "available"}
            examples.append((s, read_truth(s, spec, row.get("truth", {}), root)))
        data[part] = examples
    return spec, split, data


def _scales(mapping, allowed, label, *, allow_zero=False):
    check_keys(mapping, allowed, label)
    for key, val in mapping.items():
        if (
            type(val) not in (float, int)
            or not math.isfinite(val)
            or val < 0
            or (val == 0 and not allow_zero)
        ):
            raise ValueError(
                f"{label}.{key}: expected a {'nonnegative' if allow_zero else 'positive'} number"
            )


def _selection_truth(s, truth, masks):
    restricted = dict(truth)
    for k, name in masks.items():
        if name not in s.raw or not ((s.raw[name] == 1) | (s.raw[name] == 0)).all():
            raise ValueError(f"{s.id}: expected binary selection mask {name}")
        if k in truth:
            restricted[k] = truth[k].masked_fill(s.raw[name] == 0, float("nan"))
    return restricted


def _check_selection(selection, spec, validation):
    check_keys(selection, {"scales", "masks", "max_rmse", "max_residual"}, "selection")
    targets = spec["targets"]
    masks = selection.get("masks", {})
    check_keys(masks, targets, "selection.masks")
    _scales(selection.get("scales", {}), targets, "selection.scales")
    _scales(selection.get("max_rmse", {}), targets, "selection.max_rmse", allow_zero=True)
    _scales(
        selection.get("max_residual", {}),
        {t["name"] for t in spec["physics"]},
        "selection.max_residual",
        allow_zero=True,
    )
    covered = set()
    for s, truth in validation:
        active = _selection_truth(s, truth, masks)
        observed = {k for k, v in active.items() if torch.isfinite(v).any()}
        if not observed or not masks.keys() <= observed:
            raise ValueError(f"{s.id}: no validation observations for the requested selection")
        covered.update(observed)
    if covered != targets.keys():
        raise ValueError("validation must cover all selection targets")


def _candidate(opt, data, spec):
    if not isinstance(opt, dict):
        raise TypeError("model options must be an object")
    sample = data["train"][0][0]
    names = opt.get("features", sample.names)
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) for n in names)
        or len(names) != len(set(names))
        or any(set(names) - s.raw.keys() for part in data.values() for s, _ in part)
    ):
        raise ValueError(f"select nonempty unique features from {sorted(sample.raw)}")
    signature = {k: v for k, v in sample.signature.items() if k != "available"}
    signature["features"] = names
    # Projections share raw arrays with the original case. No feature is recomputed.
    view = {
        part: [(replace(s, names=names, signature=signature), y) for s, y in pairs]
        for part, pairs in data.items()
    }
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
    _scales({"weight_decay": opt.get("weight_decay", 0)}, {"weight_decay"}, "model", allow_zero=True)
    _scales({"lr": opt.get("lr", 0.003)}, {"lr"}, "model")
    if opt.get("loss", "mse") not in {"mse", "mae", "huber"}:
        raise ValueError("loss must be mse, mae or huber")
    _scales(opt.get("loss_scales", {}), spec["targets"], "loss_scales")
    _scales(opt.get("gradient_length", {}), spec["targets"], "gradient_length")
    _scales(
        opt.get("physics_weights", {}),
        {t["name"] for t in spec["physics"]},
        "physics_weights",
        allow_zero=True,
    )
    options = prepare_options(opt, view, spec)
    stats = statistics(
        view["train"], spec["targets"], spec.get("physical_scales", {}),
        options=options, masks=spec.get("masks"),
    )
    if options["kind"] != "rbf" and (options.get("log_targets") or options.get("asinh_targets")):
        view["train"] = transform_training(view["train"], options, spec["targets"], stats)
    return options, view, stats


def _prepare_experiment(path):
    cfg = read_task(path)
    spec, split, data = prepare(cfg, Path(path).parent)
    if not isinstance(cfg.get("models"), dict):
        raise TypeError("models must map labels to model options")
    if type(cfg.get("seed", 0)) is not int:
        raise ValueError("seed must be an integer")
    require_names(cfg["models"], "model labels")
    if not cfg["models"]:
        raise ValueError("models is empty")
    _check_selection(cfg.get("selection", {}), spec, data["val"])
    candidates = {}
    for name, opt in cfg["models"].items():
        try:
            candidates[name] = _candidate(opt, data, spec)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"model {name!r}: {exc}") from exc
    return cfg, spec, split, candidates


def audit(config_path):
    _, spec, split, candidates = _prepare_experiment(config_path)
    reports = {}
    for name, (options, data, stats) in candidates.items():
        sample = data["train"][0][0]
        reports[name] = {
            "kind": options["kind"],
            "signature": sample.signature,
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


def _penalty(residual, loss):
    if loss == "huber":
        return F.huber_loss(residual, torch.zeros_like(residual), reduction="none")
    return residual.abs() if loss == "mae" else residual.square()


def _teacher_weights(spec, sample, options, device="cpu"):
    x, y = sample.x, sample.y
    dt = widths(sample.t)[:, None, None]
    wx, wy = space_widths(spec, x, y)
    points = options.get("loss_measure") == "points"
    area = x.new_ones(sample.shape[1:]) if points else wy[:, None] * wx
    slopes = []
    if lengths := options.get("gradient_length"):
        length = x.new_tensor([lengths.get(k, 0) for k in spec["targets"]])[:, None, None, None]
        # Integrate slopes between sample locations, not across the exterior
        # half cells. The transverse and temporal measures are unchanged.
        dx = torch.pi * x.square().diff() if spec.get("measure") == "axisymmetric" else x.diff()
        for dim, step, area_pair in (
            (-1, x.diff(), wy[:, None] * dx),
            (-2, y.diff()[:, None], y.diff()[:, None] * wx),
        ):
            weight = dt if points else dt * area_pair
            slopes.append((dim, (length / step).to(device), weight.to(device)))
    return (dt * area).to(device), slopes


def _teacher_loss(pred, truth, quadrature, scales, options, inventory=()):
    """Mean over observed targets per case, then over cases."""
    weights, slopes = quadrature
    valid = torch.isfinite(truth)
    w = weights.flatten() * valid
    mass = w.sum(dim=-1)
    residual = (pred - torch.where(valid, truth, pred.detach())) / scales
    loss = options.get("loss", "mse")
    if inventory:
        # The decoder and the loss integrate over the same physical support.
        idx = list(inventory)
        measure = w[:, idx] / mass[:, idx, None]
        p = torch.where(valid[:, idx], pred[:, idx], 0.0)
        t = torch.where(valid[:, idx], truth[:, idx], 0.0)
        pm = (p * measure).sum(-1, keepdim=True)
        tm = (t * measure).sum(-1, keepdim=True)
        residual[:, idx] = p / pm - t / tm
    observed = mass > 0
    errors = (w * _penalty(residual, loss)).sum(dim=-1) / mass.masked_fill(~observed, 1)
    if inventory:
        errors[:, idx] += _penalty(2 * (pm - tm) / (pm + tm), loss)[..., 0]
    if slopes:
        r = residual.unflatten(-1, weights.shape)
        mask = valid.unflatten(-1, weights.shape)
        for dim, factor, weight in slopes:
            pair = mask.unfold(dim, 2, 1).all(-1)
            w = pair * weight
            mass = w.sum((-3, -2, -1))
            cost = _penalty(r.diff(dim=dim) * factor, loss)
            errors = errors + (w * cost).sum((-3, -2, -1)) / mass.masked_fill(mass == 0, 1)
    return (errors.sum(dim=1) / observed.sum(dim=1).clamp_min(1)).mean()


def _labels(sample, truth, targets):
    return torch.stack([
        truth[k] if k in truth else sample.x.new_full(sample.shape, float("nan"))
        for k in targets
    ]).flatten(1)


def _loss(model, example, stats, spec, options, terms, unobserved, scales):
    s, truth = example
    targets = spec["targets"]
    deriv = any(t.get("method") == "autograd" and t.get("weight", 0) > 0 for t in terms)
    native, pred, coords = network_fields(model, s, targets, stats, derivatives=deriv)
    total = _teacher_weights(spec, s, options)
    labels = _labels(s, truth, targets)
    fields = native.movedim(1, 0).flatten(1)
    supervised = _teacher_loss(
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
        terms, pred, s.raw, s.x, s.y, s.t, coordinates=coords, training=True, grid=spec["grid"]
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
    w = _teacher_weights(spec, first, options, param.device)
    scales = scales.to(param.device)
    offset = stats["offset"].to(param.device)[:, None]
    scale = stats.get("fit_scale", stats["scale"]).to(param.device)[:, None]
    frames = []
    for s, truth in training:
        args, _ = model_inputs(model, s, stats)
        labels = _labels(s, truth, spec["targets"])
        if not torch.isfinite(labels).any():
            raise ValueError(f"{s.id}: no observations or differentiable physics terms")
        frames.append((*[z.to(param.dtype) for z in args], labels))

    def loss(indices):
        *args, labels = zip(*(frames[i] for i in indices))
        z = forward_frames(model, [torch.cat(x) for x in args]).flatten(2)
        pred = z * scale + offset
        truth = torch.stack(labels).to(param.device)
        return _teacher_loss(pred, truth, w, scales, options, getattr(model, "inventory", ()))

    return loss


def _validation(model, data, stats, spec, selection):
    model.eval()
    per_case = {}
    masks = selection.get("masks", {})
    terms, targets = spec["physics"], spec["targets"]
    derivative = any(t.get("method") == "autograd" for t in terms)
    unmet = []
    for s, truth in data:
        with torch.set_grad_enabled(derivative):
            pred, coords = predict_fields(model, s, targets, stats, derivatives=derivative)
            _, report = evaluate_physics(
                terms, pred, s.raw, s.x, s.y, s.t, coordinates=coords, grid=spec["grid"]
            )
        fields = {k: v.detach() for k, v in pred.items()}
        entry = {"errors": errors(spec, s, fields, truth), "physics": report}
        if masks:
            entry["selection_errors"] = errors(spec, s, fields, _selection_truth(s, truth, masks))
        for name, limit in selection.get("max_residual", {}).items():
            term = report[name]
            if not term["count"] or term["max_abs"] > limit:
                unmet.append(f"{s.id}: residual {name}")
        per_case[s.id] = entry
    metrics = summarize(v["errors"] for v in per_case.values())
    chosen = summarize(v["selection_errors"] for v in per_case.values()) if masks else metrics
    for k, limit in selection.get("max_rmse", {}).items():
        if chosen[k]["rmse"] > limit:
            unmet.append(f"rmse {k}")
    score = sum(
        chosen[k]["rmse"] / selection.get("scales", {}).get(k, float(stats["scale"][i]))
        for i, k in enumerate(targets)
    ) / len(chosen)
    if not math.isfinite(score):
        raise ValueError("nonfinite validation score")
    result = {"score": score, "metrics": metrics, "unmet": unmet}
    if masks:
        result["selection_metrics"] = chosen
    return result, per_case


def _rank(validation):
    return bool(validation["unmet"]), validation["score"]


def _fit_model(name, options, data, spec, stats, shape, selection, folder):
    model = build(options, shape, spec=spec, training=data["train"], stats=stats)
    if options["kind"] == "rbf":
        loss = model.fit(data["train"], stats)
        validation, cases = _validation(model, data["val"], stats, spec, selection)
        history = [
            dict(epoch=1, updates=1, loss=loss, score=validation["score"], eligible=not validation["unmet"])
        ]
        _save_fit(folder, options, model.state_dict(), history, cases)
        return dict(epoch=1, kind="rbf", features=options["features"], **validation)
    model.to(options.get("device", "cpu"))
    terms = spec["physics"]
    if "physics_weights" in options:
        terms = [{**t, "weight": options["physics_weights"].get(t["name"], 0)} for t in terms]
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
    scales = stats.get("fit_scale", stats["scale"]).clone()
    for i, key in enumerate(spec["targets"]):
        if key in options.get("loss_scales", {}):
            scales[i] = options["loss_scales"][key]
    scales = scales[:, None]
    unobserved = {
        k
        for k in spec["targets"]
        if not any(k in y and torch.isfinite(y[k]).any() for _, y in data["train"])
    }
    best = None
    history = []
    updates = 0
    # A trajectory, a derivative stencil and a recurrent state never cross case boundaries.
    static = (
        ("batch_size" in options or "microbatch" in options)
        and not any(t.get("weight", 0) for t in terms)
        and not unobserved
        and not training[0][0].signature["timed"]
    )
    reduced = model.input_form == "reduced"
    project = options.get("variable_projection", False)
    if reduced:
        x = torch.stack([model.encode(s, stats) for s, _ in training])
        y = model.coefficients.to(x)
        if project:
            # Minimize over the linear parameters before differentiating the
            # reduced objective. Only the hidden layers take optimizer steps.
            model.readout.requires_grad_(False)
            model.refit(x, y, options["ridge"])
        micro = options.get("microbatch", batch)

        def loss_for(indices):
            ids = list(indices)
            return F.mse_loss(model(x[ids]), y[ids])
    elif static:
        loss_for = _static_batches(model, training, stats, spec, options, scales)
        micro = options.get("microbatch", batch)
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
            if reduced and model.step is not None:
                # Pairs span cases. Sample once per update, independent of
                # how the coefficient batch is split for memory.
                paired = model.step.loss()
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
        if project or (epoch == epochs and reduced and "ridge" in options):
            model.refit(x, y, options["ridge"])
        if epoch % options.get("every", 5) == 0 or epoch == 1 or epoch == epochs:
            validation, cases = _validation(model, data["val"], stats, spec, selection)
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


def fit(config_path, out):
    cfg, spec, split, candidates = _prepare_experiment(config_path)
    identity = split_identity(cfg, Path(config_path).parent)
    folder = output_dir(out)
    selection = cfg.get("selection", {})
    results, params, inputs = {}, {}, {}
    for name, (options, data, stats) in candidates.items():
        torch.manual_seed(cfg.get("seed", 0))
        sample = data["train"][0][0]
        shape = [len(stats["in_mean"]), len(spec["targets"]), *sample.shape[1:]]
        results[name] = _fit_model(
            name, options, data, spec, stats, shape, selection, folder / name
        )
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
