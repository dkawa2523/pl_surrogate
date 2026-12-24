"""Fit and compare models with a validation-only selection boundary."""

import math
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import (
    case_data,
    check_keys,
    output_dir,
    partitions,
    read_truth,
    require_names,
    save,
    spec_from,
    split_identity,
)
from .grid import space_weights, widths
from .metrics import errors, summarize
from .models import build, predict_fields, prepare_options
from .physics import evaluate_physics
from .table import read_task
from .transforms import input_names, statistics


def prepare(config, root):
    spec = spec_from(config)
    split = partitions(config)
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
    for k in ("every", "epochs"):
        if type(opt.get(k, 1)) is not int or opt.get(k, 1) <= 0:
            raise ValueError(f"{k}: positive integer required")
    _scales({"lr": opt.get("lr", 0.003)}, {"lr"}, "model")
    if opt.get("loss", "mse") not in {"mse", "mae", "huber"}:
        raise ValueError("loss must be mse, mae or huber")
    _scales(opt.get("loss_scales", {}), spec["targets"], "loss_scales")
    _scales(
        opt.get("physics_weights", {}),
        {t["name"] for t in spec["physics"]},
        "physics_weights",
        allow_zero=True,
    )
    options = prepare_options(opt, view, spec)
    stats = statistics(view["train"], spec["targets"], spec.get("physical_scales", {}))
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


def _loss(model, example, stats, spec, options, terms, unobserved):
    s, truth = example
    targets = spec["targets"]
    loss = options.get("loss", "mse")
    deriv = any(t.get("method") == "autograd" and t.get("weight", 0) > 0 for t in terms)
    pred, coords = predict_fields(model, s, targets, stats, derivatives=deriv)
    total = widths(s.t)[:, None, None] * space_weights(spec, s.x, s.y)
    values = []
    for i, k in enumerate(targets):
        if k not in truth:
            continue
        valid = torch.isfinite(truth[k])
        if not valid.any():
            continue
        d = (pred[k][valid] - truth[k][valid]) / options.get("loss_scales", {}).get(
            k, stats["scale"][i]
        )
        if loss == "huber":
            point = F.huber_loss(d, torch.zeros_like(d), reduction="none")
        else:
            point = d.abs() if loss == "mae" else d.square()
        values.append((total[valid] * point).sum() / total[valid].sum())
    penalty, _ = evaluate_physics(
        terms, pred, s.raw, s.x, s.y, s.t, coordinates=coords, training=True
    )
    if unobserved and penalty.requires_grad:
        keys = list(unobserved)
        gradients = torch.autograd.grad(
            penalty, [pred[k] for k in keys], retain_graph=True, allow_unused=True
        )
        unobserved.difference_update(k for k, g in zip(keys, gradients) if g is not None)
    if not values and not penalty.requires_grad:
        raise ValueError(f"{s.id}: no observations or differentiable physics terms")
    return sum(values) / max(1, len(values)) + penalty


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
            _, report = evaluate_physics(terms, pred, s.raw, s.x, s.y, s.t, coordinates=coords)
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
    terms = spec["physics"]
    if "physics_weights" in options:
        terms = [{**t, "weight": options["physics_weights"].get(t["name"], 0)} for t in terms]
    opt = torch.optim.Adam(model.parameters(), lr=options.get("lr", 0.003))
    epochs = options.get("epochs", 100)
    unobserved = {
        k
        for k in spec["targets"]
        if not any(k in y and torch.isfinite(y[k]).any() for _, y in data["train"])
    }
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        current = 0.0
        for pair in data["train"]:
            loss = _loss(model, pair, stats, spec, options, terms, unobserved) / len(data["train"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name}: nonfinite training loss at epoch {epoch}")
            loss.backward()
            current += loss.item()
        if unobserved:
            raise ValueError(f"no observations or physics gradient for {sorted(unobserved)}")
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError(f"{name}: nonfinite gradient at epoch {epoch}")
        opt.step()
        if epoch % options.get("every", 5) == 0 or epoch == 1 or epoch == epochs:
            validation, cases = _validation(model, data["val"], stats, spec, selection)
            history.append(
                {
                    "epoch": epoch,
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
                weights = deepcopy(model.state_dict())
                selected_cases = cases
    folder.mkdir()
    np.savez(folder / "weights.npz", **{k: v.numpy() for k, v in weights.items()})
    save(
        folder / "validation.json",
        {"options": options, "history": history, "cases": selected_cases},
    )
    return best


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
        "weights": {
            name: sha256((folder / name / "weights.npz").read_bytes()).hexdigest()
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
