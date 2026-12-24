"""Residuals in physical coordinates for one trajectory of scalar fields."""

import ast
import math
import operator

import torch

from .grid import diffusion, flux_balance, gradient, space_widths


def _number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _support(term, inputs, x, y, t, grid):
    """Select residual samples separately from the stencil used to compute them."""
    region = term.get("region", "all")
    measure = term.get("measure", "cartesian")
    if measure not in ("cartesian", "axisymmetric", "samples"):
        raise ValueError(f"unknown measure {measure}")
    if measure == "axisymmetric" and x[0] < 0:
        raise ValueError("radius must be nonnegative")
    keep = torch.ones((len(t), len(y), len(x)), device=x.device, dtype=torch.bool)
    boundaries = {
        "left": (2, 0),
        "right": (2, -1),
        "bottom": (1, 0),
        "top": (1, -1),
        "initial": (0, 0),
        "final": (0, -1),
    }
    if region in boundaries:
        dim, index = boundaries[region]
        if dim and "x_edges" in grid:
            raise ValueError("cell centers do not sample spatial boundaries")
        keep.fill_(False)
        keep.select(dim, index).fill_(True)
    elif region in ("interior", "axis_interior"):
        keep[:, [0, -1], :] = False
        keep[:, :, -1] = False
        if region == "interior":
            keep[:, :, 0] = False
        elif x[0] != 0:
            raise ValueError("axis_interior requires x[0] = 0")
    elif region != "all":
        raise ValueError(f"unknown region {region}")

    if "time" in term:
        start, end = (_number(v, "time") for v in term["time"])
        keep &= ((start <= t) & (t <= end))[:, None, None]
    if "mask" in term:
        mask = inputs[term["mask"]]
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("mask must contain only 0 and 1")
        keep &= mask.bool()
    if not keep.any():
        if term.get("optional", False):
            return keep, None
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


def _residual(term, fields, inputs, x, y, t, coordinates, keep, training, cells):
    method = term.get("method", "grid")
    if method not in ("grid", "autograd"):
        raise ValueError(f"unknown method {method}")
    auto = method == "autograd"
    if auto and (coordinates is None or not torch.is_grad_enabled()):
        raise ValueError("autograd requires a pointwise model with coordinate gradients")
    tt, yy, xx = torch.meshgrid(t, y, x, indexing="ij")
    mesh = coordinates if auto else {"t": tt, "x": xx, "y": yy}
    axes = {"t": (0, t), "y": (1, y), "x": (2, x)}
    expression = term["expr"]
    if not isinstance(expression, str) or not expression or len(expression) > 1024:
        raise ValueError("expr must be a short residual expression")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 200:
        raise ValueError("expression too large")
    # For pointwise expressions exclude inactive values before any arithmetic.
    derivatives = any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id not in ("field", "input", "abs")
        for n in ast.walk(tree)
    )
    select = ... if derivatives else keep

    def derivative(value, key):
        if auto and key != "t":
            coord = mesh[key]
            if not coord.requires_grad:
                raise ValueError(f"{key} is detached")
            if not value.requires_grad:
                return torch.zeros_like(value)
            grad = torch.autograd.grad(
                value,
                coord,
                torch.ones_like(value),
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )[0]
            return torch.zeros_like(value) if grad is None else grad
        dim, axis = axes[key]
        return gradient(value, axis, dim)

    def second(value, key):
        if auto:
            return derivative(derivative(value, key), key)
        dim, axis = axes[key]
        return diffusion(value, torch.ones_like(value), axis, dim)

    def poisson(v, eps, rho, radial=False):
        if (eps <= 0).any():
            raise ValueError("poisson requires positive absolute permittivity")
        if auto:
            if radial:
                raise ValueError("poisson_rz requires grid")
            if not torch.equal(eps, eps[:, :1, :1].expand_as(eps)):
                raise ValueError("spatially varying permittivity requires grid")
            return -eps * (second(v, "x") + second(v, "y")) - rho
        at_axis = radial and x[0] == 0
        if (
            keep[:, [0, -1], :].any()
            or keep[:, :, -1].any()
            or (not at_axis and keep[:, :, 0].any())
        ):
            raise ValueError(
                "poisson needs interior nodes, specify region=interior or axis_interior"
            )
        if radial and x[0] < 0:
            raise ValueError("radius must be nonnegative")
        return -diffusion(v, eps, x, 2, radial) - diffusion(v, eps, y, 1) - rho

    def cylindrical(jr, jz):
        if auto:
            raise ValueError("cylindrical finite-volume flux requires grid")
        if cells and (keep[:, [0, -1], :].any() or keep[:, :, [0, -1]].any()):
            raise ValueError("cell-centered flux requires interior support, boundary flux unknown")
        return flux_balance(jr, x, 2, True) + flux_balance(jz, y, 1)

    def continuity(n, jx, jy, source):
        if term.get("measure") == "axisymmetric":
            raise ValueError("choose continuity_rz or explicitly set measure=cartesian")
        return derivative(n, "t") + derivative(jx, "x") + derivative(jy, "y") - source

    funcs = {
        "abs": torch.abs,
        "dx": lambda v: derivative(v, "x"),
        "dy": lambda v: derivative(v, "y"),
        "dt": lambda v: derivative(v, "t"),
        "dxx": lambda v: second(v, "x"),
        "dyy": lambda v: second(v, "y"),
        "laplace": lambda v: second(v, "x") + second(v, "y"),
        "poisson": lambda v, eps, rho: poisson(v, eps, rho),
        "poisson_rz": lambda v, eps, rho: poisson(v, eps, rho, True),
        "continuity": continuity,
        "div_rz": cylindrical,
        "continuity_rz": lambda n, jr, jz, source: (
            derivative(n, "t") + cylindrical(jr, jz) - source
        ),
    }
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def read(node, spatial_diff=False):
        if isinstance(node, ast.Constant):
            value = torch.full_like(xx[select], _number(node.value, "constant"))
        elif isinstance(node, ast.Name):
            matches = [src[node.id] for src in (mesh, inputs, fields) if node.id in src]
            if len(matches) != 1:
                raise ValueError(f"unknown or ambiguous quantity {node.id}")
            value = matches[0][select]
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            val = read(node.operand, spatial_diff)
            value = -val if isinstance(node.op, ast.USub) else val
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exponent = _number(ast.literal_eval(node.right), "power")
            value = read(node.left, spatial_diff).pow(exponent)
        elif isinstance(node, ast.BinOp) and type(node.op) in ops:
            value = ops[type(node.op)](
                read(node.left, spatial_diff), read(node.right, spatial_diff)
            )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in ("field", "input") and len(node.args) == 1:
                key = ast.literal_eval(node.args[0])
                value = (fields if name == "field" else inputs)[key][select]
            elif name in funcs:
                if auto and spatial_diff and name in ("dt", "continuity"):
                    raise ValueError("take spatial derivatives before time differences")
                # A spatially varying *source* is valid, even when PINN
                # differentiation of the detached source would be invalid.
                diff_args = {
                    "poisson": (0,),
                    "continuity": (1, 2),
                    "dt": (),
                    "abs": (),
                }.get(name, (0,))
                value = funcs[name](
                    *(read(arg, spatial_diff or i in diff_args) for i, arg in enumerate(node.args))
                )
            else:
                raise ValueError(f"unsupported function {name}")
        else:
            raise ValueError("unsupported expression syntax")
        if (
            auto
            and spatial_diff
            and not value.requires_grad
            and not torch.equal(value, value[:, :1, :1].expand_as(value))
        ):
            raise ValueError("detached spatially varying coefficient in autograd derivative")
        if not torch.isfinite(value).all():
            # Missing external samples propagate through grid stencils. Never
            # drop a requested residual or pass a NaN through backpropagation.
            if (
                training
                or auto
                or not derivatives
                or torch.isinf(value).any()
                or not torch.isfinite(value[keep]).all()
            ):
                raise ValueError("nonfinite operand or residual")
        return value

    result = read(tree.body)
    return result[keep] if derivatives else result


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


def evaluate_physics(terms, fields, inputs, x, y, t, *, coordinates=None, training=False, grid=None):
    """Return a differentiable weighted loss and per-term physical diagnostics."""
    total = x.new_zeros(())
    reports = {}
    if not terms:
        return total, reports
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
            if training and weight == 0:
                continue
            keep, w = _support(term, inputs, x, y, t, grid or {})
            if w is None:
                reports[name] = {
                    "unit": unit,
                    "count": 0,
                    "status": "not_applicable",
                    "reason": "empty_support",
                }
                continue
            r = _residual(
                term, fields, inputs, x, y, t, coordinates, keep, training,
                cells=bool(grid and "x_edges" in grid),
            )
            relation = term.get("relation", "eq")
            if relation == "le":
                r = r.relu()
            elif relation == "ge":
                r = -(-r).relu()
            elif relation != "eq":
                raise ValueError(f"unknown relation {relation}")
            norm = r.double() / scale
            kind = term.get("loss", "mse")
            if kind == "mse":
                penalty = norm.square()
            elif kind == "mae":
                penalty = norm.abs()
            elif kind == "huber":
                delta = _number(term.get("delta", 1), "delta")
                if delta <= 0:
                    raise ValueError("need positive delta")
                penalty = torch.nn.functional.huber_loss(
                    norm, torch.zeros_like(norm), reduction="none", delta=delta
                )
            else:
                raise ValueError(f"unknown loss {kind}")
            if "delta" in term and kind != "huber":
                raise ValueError("delta requires huber")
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
                tol = _number(term["tolerance"], "tolerance")
                if tol < 0:
                    raise ValueError("tolerance must be nonnegative")
                info["violation_fraction"] = float(p[value.abs() > tol].sum())
            reports[name] = info
        except (SyntaxError, TypeError, KeyError, ValueError, OverflowError) as exc:
            raise ValueError(f"physics term {name!r}: {exc}") from exc
    return total, reports
