"""Residuals in physical coordinates for one trajectory of scalar fields."""

import ast
import math
import operator

import torch

from .data import binary_mask, check_keys, domain_fields
from .equations import operators
from .grid import space_widths
from .losses import point_loss, validate_loss


def _number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _support(term, inputs, x, y, t, grid, *, check_only):
    """Select residual samples separately from the stencil used to compute them."""
    region = term.get("region", "all")
    measure = term.get("measure", "cartesian")
    if measure not in ("cartesian", "axisymmetric", "samples"):
        raise ValueError(f"unknown measure {measure}")
    if measure == "axisymmetric" and x[0] < 0:
        raise ValueError("radius must be nonnegative")
    boundaries = {
        "left": (2, 0),
        "right": (2, -1),
        "bottom": (1, 0),
        "top": (1, -1),
        "initial": (0, 0),
        "final": (0, -1),
    }
    if region not in boundaries and region not in ("all", "interior", "axis_interior"):
        raise ValueError(f"unknown region {region}")
    if region in boundaries and boundaries[region][0] and "x_edges" in grid:
        raise ValueError("cell centers do not sample spatial boundaries")
    if region == "axis_interior" and x[0] != 0:
        raise ValueError("axis_interior requires x[0] = 0")
    if "time" in term:
        start, end = (_number(v, "time") for v in term["time"])
        if start > end:
            raise ValueError("time requires start <= end")
    if "mask" in term:
        mask = binary_mask(inputs, term["mask"])
    if check_only:
        return None, None

    keep = torch.ones((len(t), len(y), len(x)), device=x.device, dtype=torch.bool)
    if region in boundaries:
        dim, index = boundaries[region]
        keep.fill_(False)
        keep.select(dim, index).fill_(True)
    elif region in ("interior", "axis_interior"):
        keep[:, [0, -1], :] = False
        keep[:, :, -1] = False
        if region == "interior":
            keep[:, :, 0] = False

    if "time" in term:
        keep &= ((start <= t) & (t <= end))[:, None, None]
    if "mask" in term:
        keep &= mask
    if not keep.any():
        if term.get("optional", False):
            return None, None
        raise ValueError("no applicable points")
    if measure == "samples":
        return keep, torch.ones_like(keep[keep], dtype=x.dtype)
    # Integrate the spatial total only over adjacent, applicable frames.
    time = keep.any(dim=(1, 2))
    wt = torch.zeros_like(t)
    if time.sum() == 1:
        wt[time] = 1
    else:
        half = t.diff() * (time[1:] & time[:-1]) / 2
        wt[1:] += half
        wt[:-1] += half
        if (wt[time] == 0).any():
            raise ValueError("isolated times require separate terms or measure=samples")
    wx, wy = space_widths({"measure": measure, "grid": grid}, x, y)
    if region in ("left", "right"):
        wx = 2 * math.pi * x if measure == "axisymmetric" else torch.ones_like(x)
    elif region in ("bottom", "top"):
        wy = torch.ones_like(y)
    w = (wt[:, None, None] * (wy[:, None] * wx))[keep]
    if not torch.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("nonfinite or zero measure")
    return keep, w


def _residual(term, fields, inputs, x, y, t, coordinates, keep, cells):
    method = term.get("method", "grid")
    if method not in ("grid", "autograd"):
        raise ValueError(f"unknown method {method}")
    auto = method == "autograd"
    if auto and keep is not None and (coordinates is None or not torch.is_grad_enabled()):
        raise ValueError("autograd requires a pointwise model with coordinate gradients")
    tt, yy, xx = torch.meshgrid(t, y, x, indexing="ij")
    mesh = coordinates if auto and coordinates is not None else {"t": tt, "x": xx, "y": yy}
    expression = term["expr"]
    if len(expression) > 1024:
        raise ValueError("expr must be a short residual expression")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 200:
        raise ValueError("expression too large")
    apply = operators(term, x, y, t, coordinates, cells=cells)
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def read(node, active, spatial_diff=False):
        # With no support, resolve every name and operation without sampling a value.
        def pointwise(fn, *args):
            parts = [read(arg, active, spatial_diff) for arg in args]
            return fn(*parts) if active is not None else None

        def sample(value):
            if active is None:
                return None
            if auto and spatial_diff and not value.requires_grad:
                # A time difference can require frames outside the scoring interval.
                frames = value[active.any((1, 2))]
                if not torch.equal(frames, frames[:, :1, :1].expand_as(frames)):
                    raise ValueError("detached spatially varying coefficient in autograd derivative")
            return value[active]

        if isinstance(node, ast.Constant):
            constant = _number(node.value, "constant")
            value = torch.full_like(xx[active], constant) if active is not None else None
        elif isinstance(node, ast.Name):
            matches = [src[node.id] for src in (mesh, inputs, fields) if node.id in src]
            if len(matches) != 1:
                raise ValueError(f"unknown or ambiguous quantity {node.id}")
            value = sample(matches[0])
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            sign = operator.neg if isinstance(node.op, ast.USub) else operator.pos
            value = pointwise(sign, node.operand)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            try:
                exponent = _number(ast.literal_eval(node.right), "power")
            except ValueError as exc:
                raise ValueError("power must be a finite numeric literal") from exc
            value = pointwise(lambda v: v.pow(exponent), node.left)
        elif isinstance(node, ast.BinOp) and type(node.op) in ops:
            value = pointwise(ops[type(node.op)], node.left, node.right)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in ("field", "input") and len(node.args) == 1:
                key = getattr(node.args[0], "value", None)
                if not isinstance(key, str):
                    raise ValueError(f"{name} requires a quoted name")
                source = fields if name == "field" else inputs
                if key not in source:
                    raise ValueError(f"unknown {name} {key!r}")
                value = sample(source[key])
            elif name == "abs" and len(node.args) == 1:
                value = pointwise(torch.abs, node.args[0])
            else:
                value = apply(name, node.args, active, spatial_diff, read)
        else:
            raise ValueError("unsupported expression syntax")
        if active is not None and not torch.isfinite(value).all():
            raise ValueError("nonfinite operand or residual")
        return value

    return read(tree.body, keep)


_KEYS = {
    "name",
    "expr",
    "unit",
    "method",
    "mask",
    "region",
    "time",
    "measure",
    "scale",
    "weight",
    "loss",
    "delta",
    "tolerance",
    "relation",
    "optional",
}


def validate_physics(spec, sample):
    """Check settings and references without predictions or probe values."""
    if not spec["physics"]:
        return
    try:
        _evaluate(
            spec["physics"], spec["targets"], sample.raw, sample.x, sample.y, sample.t,
            grid=spec["grid"], check_only=True,
        )
    except ValueError as exc:
        raise ValueError(f"{sample.id}: {exc}") from exc


def evaluate_physics(terms, fields, inputs, x, y, t, *, coordinates=None, training=False, grid=None, masks=None):
    """Return a differentiable weighted loss and per-term physical diagnostics."""
    if not terms:
        return x.new_zeros(()), {}
    for axis in (x, y, t):
        if (
            axis.ndim != 1
            or not len(axis)
            or not torch.isfinite(axis).all()
            or not (axis.diff() > 0).all()
        ):
            raise ValueError("physics axes must be finite, nonempty and strictly increasing")
    shape = (len(t), len(y), len(x))
    for source in (fields, inputs, coordinates or {}):
        for key, value in source.items():
            if value.shape != shape:
                raise ValueError(f"{key} requires shape {shape}")
    if masks is not None:
        # Each operator checks only the samples its operands actually need.
        check_keys(masks, fields, "target masks")
        fields = domain_fields(fields, inputs, masks)
    return _evaluate(
        terms, fields, inputs, x, y, t, grid=grid or {}, coordinates=coordinates, training=training
    )


def _evaluate(terms, fields, inputs, x, y, t, *, grid, coordinates=None, training=False, check_only=False):
    total = x.new_zeros(())
    reports = {}
    names = set()
    for term in terms:
        if not isinstance(term, dict) or not isinstance(term.get("name"), str):
            raise ValueError("each physics term requires a name")
        name = term["name"]
        try:
            if not name.strip() or name in names:
                raise ValueError("empty or duplicate name")
            names.add(name)
            if extra := set(term) - _KEYS:
                raise ValueError(f"unknown option(s) {sorted(extra)}")
            unit = term["unit"]
            if not isinstance(unit, str) or not unit.strip():
                raise ValueError("residual unit is required")
            if not isinstance(term.get("optional", False), bool):
                raise ValueError("optional must be boolean")
            if not isinstance(term.get("expr"), str) or not term["expr"].strip():
                raise ValueError("expr is required")
            weight = _number(term.get("weight", 0), "weight")
            scale = _number(term.get("scale", 1), "scale")
            if weight < 0 or scale <= 0:
                raise ValueError("need weight >= 0 and scale > 0")
            relation = term.get("relation", "eq")
            if relation not in ("eq", "le", "ge"):
                raise ValueError(f"unknown relation {relation}")
            kind = term.get("loss", "mse")
            if "delta" in term and kind != "huber":
                raise ValueError("delta requires huber")
            delta = _number(term.get("delta", 1), "delta")
            validate_loss(kind, delta)
            if "tolerance" in term:
                tol = _number(term["tolerance"], "tolerance")
                if tol < 0:
                    raise ValueError("tolerance must be nonnegative")

            skip = check_only or (training and weight == 0)
            keep, w = _support(term, inputs, x, y, t, grid, check_only=skip)
            r = _residual(term, fields, inputs, x, y, t, coordinates, keep, "x_edges" in grid)
            if skip:
                continue
            if w is None:
                reports[name] = {
                    "unit": unit,
                    "count": 0,
                    "status": "not_applicable",
                    "reason": "empty_support",
                }
                continue
            if relation == "le":
                r = r.relu()
            elif relation == "ge":
                r = -(-r).relu()
            penalty = point_loss(r.double() / scale, kind, delta=delta)
            p = w / w.sum()
            loss = (penalty * p).sum()
            total = total + weight * loss
            if not torch.isfinite(loss) or not torch.isfinite(total):
                raise ValueError("nonfinite physics loss")
            if training:
                continue
            value = r.detach().double()
            pos = keep.nonzero()[value.abs().argmax()].tolist()
            info = {
                "unit": unit,
                "status": "evaluated",
                "count": value.numel(),
                "loss": float(loss.detach()),
                "weight": weight,
                "relation": relation,
                "scale": scale,
                "rms": float((value.square() * p).sum().sqrt()),
                "mae": float((value.abs() * p).sum()),
                "max_abs": float(value.abs().max()),
                "worst_index_tyx": pos,
                "signed_integral": float((value * w).sum()),
                "measure_total": float(w.sum()),
            }
            if "tolerance" in term:
                info["violation_fraction"] = float(p[value.abs() > tol].sum())
            reports[name] = info
        except (SyntaxError, TypeError, KeyError, ValueError, OverflowError) as exc:
            raise ValueError(f"physics term {name!r}: {exc}") from exc
    return total, reports
