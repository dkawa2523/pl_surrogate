"""Fit and compare models with a validation-only selection boundary."""

import math
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import (
    case_data,
    output_dir,
    partitions,
    read_truth,
    require_names,
    save,
    space_weights,
    spec_from,
    split_identity,
    widths,
)
from .metrics import errors, summarize
from .models import build, predict_fields, statistics, validate
from .physics import evaluate_physics
from .table import read_task


def prepare(config, root):
    spec = spec_from(config)
    split = partitions(config)
    data = {}
    signature = None
    for part in ("train", "val"):
        examples = []
        for row in split[part]:
            s = case_data(spec, row, root, signature)
            signature = s.signature
            examples.append((s, read_truth(s, spec, row.get("truth", {}), root)))
        data[part] = examples
    return spec, split, data


def audit(config_path):
    cfg = read_task(config_path)
    spec, split, data = prepare(cfg, Path(config_path).parent)
    for opt in cfg["models"].values():
        validate(opt)
    sample = data["train"][0][0]
    stats = statistics(data["train"], spec["targets"], spec.get("physical_scales", {}))
    return {
        "counts": {k: len(v) for k, v in split.items()},
        "signature": sample.signature,
        "targets": spec["targets"],
        "range_order": sample.names + (["t"] if sample.signature["timed"] else []),
        "training_min": stats["low"].tolist(),
        "training_max": stats["high"].tolist(),
        "shape_yx": list(sample.shape[1:]),
        "test_truth_used": False,
    }


def _loss(model, example, stats, spec, loss, unobserved):
    s, truth = example
    targets = spec["targets"]
    terms = spec.get("physics", [])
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
        d = (pred[k][valid] - truth[k][valid]) / stats["scale"][i]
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


@torch.no_grad()
def _validation(model, data, stats, spec):
    model.eval()
    per_case = {}
    for s, truth in data:
        fields, _ = predict_fields(model, s, spec["targets"], stats)
        per_case[s.id] = errors(spec, s, fields, truth)
        if not per_case[s.id]:
            raise ValueError(f"{s.id}: no validation observations")
    metrics = summarize(per_case.values())
    if metrics.keys() != spec["targets"].keys():
        raise ValueError("validation must cover all selection targets")
    score = sum(
        metrics[k]["rmse"] / float(stats["scale"][i]) for i, k in enumerate(spec["targets"])
    ) / len(metrics)
    if not math.isfinite(score):
        raise ValueError("nonfinite validation score")
    return score, metrics, per_case


def _fit_model(name, options, data, spec, stats, shape, folder):
    options = dict(options)
    if options["kind"] == "pod":
        n_frames = sum(len(s.t) for s, _ in data["train"])
        size = math.prod(shape[1:])
        options["rank"] = min(options.get("rank", 16), n_frames, size)
    model = build(options, shape)
    if options["kind"] == "pod":
        if any(y.keys() != spec["targets"].keys() for _, y in data["train"]):
            raise ValueError("POD requires complete training fields")
        truth = torch.cat(
            [torch.stack([vals[k] for k in spec["targets"]], dim=1) for _, vals in data["train"]]
        )
        model.fit_basis((truth - stats["offset"][:, None, None]) / stats["scale"][:, None, None])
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
            loss = _loss(model, pair, stats, spec, options.get("loss", "mse"), unobserved) / len(
                data["train"]
            )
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
            score, metrics, cases = _validation(model, data["val"], stats, spec)
            history.append(dict(epoch=epoch, loss=current, score=score))
            if best is None or score < best["score"]:
                best = dict(score=score, epoch=epoch, kind=options["kind"], metrics=metrics)
                weights = deepcopy(model.state_dict())
                selected_cases = cases
    model.load_state_dict(weights)
    model.eval()
    for s, _ in data["val"]:
        terms = spec.get("physics", [])
        if terms:
            deriv = any(t.get("method") == "autograd" for t in terms)
            with torch.set_grad_enabled(deriv):
                fields, coords = predict_fields(model, s, spec["targets"], stats, derivatives=deriv)
                _, report = evaluate_physics(
                    terms, fields, s.raw, s.x, s.y, s.t, coordinates=coords
                )
            selected_cases[s.id] = {"errors": selected_cases[s.id], "physics": report}
        else:
            selected_cases[s.id] = {"errors": selected_cases[s.id], "physics": {}}
    folder.mkdir()
    np.savez(folder / "weights.npz", **{k: v.numpy() for k, v in weights.items()})
    save(
        folder / "validation.json",
        {"options": options, "history": history, "cases": selected_cases},
    )
    return best, options


def fit(config_path, out):
    cfg = read_task(config_path)
    spec, split, data = prepare(cfg, Path(config_path).parent)
    identity = split_identity(cfg, Path(config_path).parent)
    require_names(cfg["models"], "model labels")
    if not cfg["models"]:
        raise ValueError("models is empty")
    for options in cfg["models"].values():
        validate(options)
        if options["kind"] != "coordinate" and any(
            t.get("method") == "autograd" for t in spec.get("physics", [])
        ):
            raise ValueError("autograd terms need a coordinate model")
    stats = statistics(data["train"], spec["targets"], spec.get("physical_scales", {}))
    sample = data["train"][0][0]
    shape = [len(stats["in_mean"]), len(spec["targets"]), *sample.shape[1:]]
    if "fno" in [o["kind"] for o in cfg["models"].values()]:
        for axis in (sample.x, sample.y):
            if not torch.allclose(axis.diff(), axis.diff()[0].expand(len(axis) - 1), atol=1e-14):
                raise ValueError("FNO requires a uniform grid")
    folder = output_dir(out)
    results, params = {}, {}
    for name, options in cfg["models"].items():
        torch.manual_seed(cfg.get("seed", 0))
        results[name], params[name] = _fit_model(
            name, options, data, spec, stats, shape, folder / name
        )
    selected = min(results, key=lambda k: results[k]["score"])
    summary = dict(
        stage="validation",
        selected=selected,
        models=results,
        features=sample.names,
        counts={k: len(v) for k, v in split.items()},
    )
    state = dict(
        spec=spec,
        weights={
            name: sha256((folder / name / "weights.npz").read_bytes()).hexdigest()
            for name in results
        },
        identity=identity,
        shape=shape,
        signature=sample.signature,
        models=params,
        seed=cfg.get("seed", 0),
        selected=selected,
        stats={k: v.tolist() for k, v in stats.items()},
        splits={k: [r["id"] for r in v] for k, v in split.items()},
    )
    save(folder / "summary.json", summary)
    save(folder / "model.json", state)
    return summary
