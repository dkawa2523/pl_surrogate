"""Residuals in physical coordinates for one trajectory of scalar fields."""

import ast
import keyword
import math
import operator
from functools import lru_cache

import torch

from .data import _grid_axes, _permutation, binary_mask, check_keys, input_unit
from .equations import on_grid, operators
from .grid import absolute_peak, interface_pair, masked_values, space_widths, tensor_weights
from .losses import point_loss, validate_loss
from .units import measure_unit, valid_unit


def _number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


_BOUNDARIES = {
    "left": ("x", 0), "right": ("x", -1),
    "bottom": ("y", 0), "top": ("y", -1),
    "front": ("z", 0), "back": ("z", -1),
    "initial": ("t", 0), "final": ("t", -1),
}


def _coefficients(term, inputs, fields, layout, realized):
    """Check declarations even on an optional, empty support. Values are sampled later."""
    definitions = term.get("coefficients", {})
    if not isinstance(definitions, dict):
        raise ValueError("coefficients must be an object")

    def require_unit(name, key, required):
        # An explicit input can share a name with an external field.
        if key in inputs:
            unit = input_unit(layout, key, realized)
        elif key in fields:
            unit = layout.get("targets", {}).get(key)
        elif key in definitions:
            unit = definitions[key]["unit"]
        else:
            raise ValueError(f"{name}: unknown quantity {key}")
        # Bare tensors carry no declaration unless supplied by a waveform.
        if ("targets" in layout or unit is not None) and unit != required:
            raise ValueError(f"{name}: coefficient requires {key} in {required}, got {unit or 'unspecified'}")

    for name, spec in definitions.items():
        if (not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name)
                or name in {"x", "y", "z", "t"} or name in fields or name in inputs):
            raise ValueError(f"invalid or ambiguous coefficient {name}")
        if not isinstance(spec, dict) or len({"value", "input", "table"} & spec.keys()) != 1:
            raise ValueError(f"{name}: choose one coefficient value, input or table")
        table = "table" in spec
        keys = {"argument", "argument_unit", "table"} if table else {"value", "input", "range"}
        check_keys(spec, keys | {"unit", "source"}, name)
        labels = ("unit", "source", "argument_unit") if table else ("unit", "source")
        for key in labels:
            value = spec.get(key)
            valid = isinstance(value, str) and value.strip() if key == "source" else valid_unit(value)
            if not valid:
                raise ValueError(f"{name}: coefficient requires {key}")
        if table:
            arg, rows = spec.get("argument"), spec["table"]
            if not isinstance(arg, str) or (arg in inputs) == (arg in fields):
                raise ValueError(f"{name}: unknown or ambiguous table argument {arg}")
            if (not isinstance(rows, list) or len(rows) < 2
                    or any(not isinstance(row, (tuple, list)) or len(row) != 2 for row in rows)):
                raise ValueError(f"{name}: table needs at least two [argument, value] pairs")
            previous = -math.inf
            for x, y in rows:
                if _number(x, name) <= previous:
                    raise ValueError(f"{name}: table arguments must increase")
                _number(y, name)
                previous = x
        else:
            if "input" in spec and (not isinstance(spec["input"], str) or spec["input"] not in inputs):
                raise ValueError(f"{name}: unknown input {spec['input']}")
            if "value" in spec:
                _number(spec["value"], name)
            if "range" in spec:
                lo, hi = (_number(v, name) for v in spec["range"])
                if lo > hi or ("value" in spec and not lo <= spec["value"] <= hi):
                    raise ValueError(f"{name}: invalid coefficient range or value")
        if table or "input" in spec:
            key = spec["argument" if table else "input"]
            require_unit(name, key, spec["argument_unit" if table else "unit"])
    resistance = term.get("interface", {}).get("resistance")
    if isinstance(resistance, str):
        require_unit("interface resistance", resistance, "m2 K/W")
    return definitions


def _interface(term, axes):
    if "interface" not in term:
        return None
    face = term["interface"]
    check_keys(face, {"axis", "position", "resistance"}, "interface")
    axis = face["axis"]
    if axis not in axes or term.get("method", "grid") != "grid":
        raise ValueError("interface requires an existing axis and grid differences")
    pos = _number(face["position"], "interface position")
    return axis, interface_pair(axes[axis], pos), pos


def _support(term, mask, axes, t, grid, *, check_only, timed, origin, interface, frames_only=False):
    """Select residual samples separately from the stencil used to compute them."""
    region = term.get("region", "all")
    measure = term.get("measure", "cartesian")
    if measure not in ("cartesian", "axisymmetric", "samples"):
        raise ValueError(f"unknown measure {measure}")
    x = axes["x"]
    if measure == "axisymmetric" and (len(axes) != 2 or x[0] < 0):
        raise ValueError("axisymmetric measure requires 2D with nonnegative radius")
    boundary = _BOUNDARIES.get(region)
    if region == "interface":
        if interface is None:
            raise ValueError("region=interface requires a paired interface")
        boundary = interface[:2]
        key, index = boundary
    elif boundary:
        key, index = boundary
        if key == "t":
            if not timed:
                raise ValueError(f"{region} needs an explicit time axis")
            if region == "initial" and origin is not None and t[0] != origin:
                raise ValueError("initial condition requires a sample at origin_time")
        elif key not in axes:
            raise ValueError(f"{region} requires axis {key}")
        elif f"{key}_edges" in grid:
            raise ValueError("cell centers do not sample spatial boundaries")
    elif region not in ("all", "interior", "axis_interior"):
        raise ValueError(f"unknown region {region}")
    if region == "axis_interior" and (len(axes) != 2 or x[0] != 0):
        raise ValueError("axis_interior requires 2D with x[0] = 0")
    if "time" in term:
        start, end = (_number(v, "time") for v in term["time"])
        if start > end:
            raise ValueError("time requires start <= end")
    shape = (len(t), *map(len, reversed(axes.values())))
    if mask is not None:
        on_grid(mask, term["mask"], shape)
    if check_only:
        return None, None, None

    keep = torch.ones(shape, device=x.device, dtype=torch.bool)
    if boundary:
        dim = 0 if key == "t" else -1 - list(axes).index(key)
        keep.fill_(False)
        keep.select(dim, index).fill_(True)
    elif region in ("interior", "axis_interior"):
        for i, axis in enumerate(axes, 1):
            keep.select(-i, -1).fill_(False)
            if region == "interior" or axis != "x":
                keep.select(-i, 0).fill_(False)
    if "time" in term:
        keep &= ((start <= t) & (t <= end)).reshape(-1, *(1,) * len(axes))
    if mask is not None:
        keep &= mask
    if not keep.any():
        if term.get("optional", False):
            return None, None, None
        raise ValueError("no applicable points")
    if frames_only:
        return keep.flatten(1).any(1), None, None
    if measure == "samples":
        return keep, None, "1"
    # Promote the axes before forming differences and products. The stencil
    # still uses the original coordinates and their differentiation graph.
    t = t.double()
    axes = {k: v.double() for k, v in axes.items()}
    # Integrate the spatial total only over adjacent, applicable frames.
    time = keep.flatten(1).any(dim=1)
    wt = torch.zeros_like(t)
    single_time = bool(time.sum() == 1)
    if single_time:
        wt[time] = 1
    else:
        half = t.diff() * (time[1:] & time[:-1]) / 2
        wt[1:] += half
        wt[:-1] += half
        if (wt[time] == 0).any():
            raise ValueError("isolated times require separate terms or measure=samples")
    spatial = list(space_widths({"measure": measure, "grid": grid}, *axes.values()))
    dimension = len(axes) + (measure == "axisymmetric")
    if boundary and key != "t":
        dimension -= 1
        # Integrate along the face. A radial wall carries circumference instead of area.
        area = torch.ones_like(axes[key])
        if key == "x" and measure == "axisymmetric":
            area = 2 * math.pi * (area * interface[2] if region == "interface" else axes["x"])
        spatial[list(axes).index(key)] = area
    w = masked_values(tensor_weights(*spatial, wt), keep)
    return keep, w, measure_unit(dimension, over_time=not single_time)


@lru_cache(maxsize=128)
def _expression(source):
    """The dependency check and every evaluation read the same immutable syntax tree."""
    if len(source) > 1024:
        raise ValueError("expr must be a short residual expression")
    tree = ast.parse(source, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 200:
        raise ValueError("expression too large")
    return tree


def physics_inputs(terms):
    """Keep all inputs used by an equation, including those outside the expression."""
    names = set()
    for term in terms:
        try:
            tree = _expression(term["expr"])
            names.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
            names.update(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))
            if "mask" in term:
                names.add(term["mask"])
            resistance = term.get("interface", {}).get("resistance")
            if isinstance(resistance, str):
                names.add(resistance)
            for name, value in term.get("coefficients", {}).items():
                names.add(name)  # A declared coefficient cannot shadow a supplied channel.
                names.update(value[k] for k in ("input", "argument") if k in value)
        except (KeyError, TypeError, AttributeError, SyntaxError) as exc:
            raise ValueError("invalid physics expression or coefficient declaration") from exc
    return names


def _residual(term, fields, inputs, axes, t, coordinates, keep, *, coefficients,
              layout, field_domain, field_frames, check_only, realized, cropped, pointwise, interface):
    method = term.get("method", "grid")
    if method not in ("grid", "autograd"):
        raise ValueError(f"unknown method {method}")
    auto = method == "autograd"
    if auto and not check_only and keep is not None and (coordinates is None or not torch.is_grad_enabled()):
        raise ValueError("autograd requires physical coordinate gradients")
    grid_axes = {"t": t, **dict(reversed(axes.items()))}
    values = torch.meshgrid(*grid_axes.values(), indexing="ij")
    mesh = dict(zip(grid_axes, values))
    shape = values[0].shape
    field_shape = shape if field_frames is None else (len(t[field_frames]), *shape[1:])
    needs_origin = False

    def coordinate(key):
        # Check only coordinates used by the term, and keep their original graph.
        if key not in coordinates:
            raise ValueError(f"missing physical coordinate {key} for autograd")
        coord = on_grid(coordinates[key], key, shape)
        if coord is not mesh[key]:
            if coord.device != mesh[key].device or not torch.equal(coord, mesh[key]):
                raise ValueError(f"{key}: gradients require physical coordinates")
            mesh[key] = coord
        return coord

    tree = _expression(term["expr"])
    region = term.get("region")
    if interface is not None:
        required = ("face_flux",) if region == "interface" else ("conduction", "conduction_rz")
        if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in required
                   for n in ast.walk(tree)):
            raise ValueError("interface requires " + " or ".join(required))
    apply = operators(term, axes, t, coordinate, layout=layout, realized=realized, cropped=cropped,
                      pointwise=pointwise, interface=interface, boundary=_BOUNDARIES.get(region))
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }

    def check_connection(key, value, selected, spatial_diff, field):
        # A connected factor in a product can hide a detached operand.
        samples = value[selected.flatten(1).any(1)]
        varying = [coordinate(k) for i, k in enumerate(axes, 1) if k in spatial_diff
                   and not torch.equal(samples, samples.narrow(-i, 0, 1).expand_as(samples))]
        if varying:
            if (not value.requires_grad or not all(c.requires_grad for c in varying)
                    or any(g is None for g in torch.autograd.grad(
                        value.sum(), varying, retain_graph=True, allow_unused=True))):
                raise ValueError(f"{key}: spatially varying operand disconnected from coordinates, use grid")
        elif field and not pointwise:
            # Equal samples need not imply a constant function. Dependence on
            # another physical coordinate alone permits a zero partial derivative.
            candidates = {k: c for k, c in coordinates.items()
                          if k in mesh and isinstance(c, torch.Tensor) and c.requires_grad}
            if value.requires_grad and candidates:
                grads = torch.autograd.grad(value.sum(), tuple(candidates.values()), retain_graph=True, allow_unused=True)
                for k, grad in zip(candidates, grads):
                    if grad is not None:
                        coordinate(k)
                        return
            raise ValueError(f"{key}: field disconnected from coordinates, use grid or supply constants as inputs")

    def read(node, active, spatial_diff=(), *, on_face=False, frames=None):
        # With no support, resolve every name and operation without sampling a value.
        def pointwise(fn, *args):
            parts = [read(arg, active, spatial_diff, on_face=on_face, frames=frames) for arg in args]
            return fn(*parts) if active is not None else None

        def sample(key, value, *, field):
            nonlocal needs_origin
            if check_only:  # During audit, field entries are unit names.
                if field and frames is not None and frames[0]:
                    needs_origin = True
                return None
            on_grid(value, key, field_shape if field else shape)
            if field and field_domain is not None and (domain := field_domain(key)) is not None:
                on_grid(domain, key, shape)
                if active is not None and not masked_values(domain, active).all():
                    raise ValueError(f"nonfinite operand: required samples outside the domain of {key}")
            if active is None:
                return None
            if not value.is_floating_point():
                raise ValueError(f"{key} requires floating-point values")
            selected = active
            if field and field_frames is not None:
                if active[0].any():
                    raise ValueError(f"{key} requires a prediction at origin_time")
                selected = active[field_frames]
            if auto and spatial_diff:
                check_connection(key, value, selected, spatial_diff, field)
            return masked_values(value, selected)

        if isinstance(node, ast.Constant):
            constant = _number(node.value, "constant")
            value = t.new_full((int(active.count_nonzero()),), constant) if active is not None else None
        elif isinstance(node, ast.Name) and node.id in coefficients:
            spec = coefficients[node.id]
            if active is None:
                if frames is not None and (name := spec.get("argument")) in fields:
                    sample(name, fields[name], field=True)
                return None
            if "value" in spec:
                value = t.new_full((int(active.count_nonzero()),), spec["value"])
            elif "input" in spec:
                name = spec["input"]
                value = sample(name, inputs[name], field=False)
                if "range" in spec and not ((spec["range"][0] <= value) & (value <= spec["range"][1])).all():
                    raise ValueError(f"{node.id}: coefficient input outside range")
            else:
                name = spec["argument"]
                arg = sample(name, fields[name] if name in fields else inputs[name], field=name in fields)
                x, y = torch.tensor(spec["table"], device=t.device, dtype=torch.float64).T.contiguous()
                # Compare at the argument's resolution, then interpolate in double precision.
                if arg.dtype != x.dtype:
                    x = x.to(arg.dtype).double()
                    if not torch.isfinite(x).all() or not (x.diff() > 0).all():
                        raise ValueError(f"{node.id}: insufficient precision for table arguments")
                arg = arg.double()
                if not ((x[0] <= arg) & (arg <= x[-1])).all():
                    raise ValueError(f"{node.id}: table argument outside range")
                # At a knot take the left slope, except at the first knot.
                hi = torch.searchsorted(x, arg).clamp_min(1)
                lo = hi - 1
                f = (arg - x[lo]) / (x[hi] - x[lo])
                value = y[lo] + f * (y[hi] - y[lo])
        elif isinstance(node, ast.Name):
            if auto and active is not None and node.id in mesh and node.id in coordinates:
                coordinate(node.id)
            matches = [src[node.id] for src in (mesh, inputs, fields) if node.id in src]
            if len(matches) != 1:
                raise ValueError(f"unknown or ambiguous quantity {node.id}")
            value = sample(node.id, matches[0], field=node.id in fields)
            if on_face and node.id == interface[0] and active is not None:
                value = torch.full_like(value, interface[2])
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
                value = sample(key, source[key], field=name == "field")
            elif name == "abs" and len(node.args) == 1:
                value = pointwise(torch.abs, node.args[0])
            else:
                value = apply(name, node.args, active, spatial_diff, read, frames, on_face)
        else:
            raise ValueError("unsupported expression syntax")
        if active is not None and not torch.isfinite(value).all():
            raise ValueError("nonfinite operand or residual")
        return value

    if check_only:
        read(tree.body, None, frames=keep)
        return needs_origin
    return read(tree.body, keep, on_face=region == "interface")


_KEYS = {
    "coefficients",
    "interface",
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


def _equation_inputs(sample):
    # Shape equality cannot certify co-location of a separately supplied map.
    if sample.map_axes.keys().isdisjoint(sample.raw):
        return sample.raw
    return {key: sample.raw[key] for key in sample.raw if key not in sample.map_axes}


def has_support(term, sample, spec):
    """Check applicability on the original equation clock, without computing a residual."""
    sample = sample.physics_sample or sample
    try:
        mask = binary_mask(_equation_inputs(sample), term["mask"], spec, sample.realized) if "mask" in term else None
        frames, _, _ = _support(
            term, mask, sample.axes, sample.t, spec["grid"], check_only=False, frames_only=True,
            timed=sample.signature["timed"], origin=sample.origin_time, interface=_interface(term, sample.axes),
        )
        return frames is not None
    except ValueError as exc:
        raise ValueError(f"{sample.id}: {term['name']}: {exc}") from exc


def validate_physics(spec, sample, *, check_origin=False):
    """Check declarations and, if requested, trace the frames needed from predicted fields."""
    if not spec["physics"]:
        return False
    try:
        return _evaluate(
            spec["physics"], spec["targets"], _equation_inputs(sample), sample.axes, sample.t,
            layout=spec, check_only=True, check_origin=check_origin, timed=sample.signature["timed"],
            origin=sample.origin_time, realized=sample.realized,
        )
    except ValueError as exc:
        raise ValueError(f"{sample.id}: {exc}") from exc


def evaluate_sample(terms, fields, sample, spec, *, training=False, coordinates=None, external=False, cropped=False):
    """Evaluate with the same physical layout in training, prediction and replay."""
    if not terms:
        return sample.x.new_zeros(()), {}
    # Keep the original time axis for stencils, integration and report indices.
    # Only the predicted fields may be shorter than the known inputs.
    field_frames = None
    if sample.physics_sample is not None:
        sample = sample.physics_sample
        field_frames = sample.requested
    return _evaluate(
        terms, fields, _equation_inputs(sample), sample.axes, sample.t, timed=sample.signature["timed"],
        origin=sample.origin_time, realized=sample.realized, layout=spec, field_frames=field_frames,
        coordinates=coordinates, training=training, field_domain=None if external else sample.domains.get, cropped=cropped,
        pointwise=True,  # Only the independent coordinate decoder supplies a live graph here.
    )


def evaluate_physics(terms, fields, inputs, x=None, y=None, t=None, *, axes=None, timed=True,
                     origin=None, realized=None, coordinates=None, training=False, grid=None, masks=None):
    """Evaluate physical residuals on [t, ..., x]. The original x, y, t call remains valid."""
    if axes is None:
        axes = {"x": x, "y": y}
    elif x is not None or y is not None:
        raise ValueError("pass axes or x and y separately")
    if not isinstance(axes, dict) or set(axes) not in (set("x"), set("xy"), set("xyz")):
        raise ValueError("physics needs regular Cartesian axes x, x/y or x/y/z")
    axes = {k: axes[k] for k in "xyz" if k in axes}
    if not terms:
        return axes["x"].new_zeros(()), {}
    for name, axis in (*axes.items(), ("t", t)):
        if (
            not isinstance(axis, torch.Tensor)
            or not axis.is_floating_point()
            or axis.ndim != 1
            or len(axis) < (1 if name == "t" else 2)
            or not torch.isfinite(axis).all()
            or not (axis.diff() > 0).all()
        ):
            raise ValueError("physics requires increasing, finite axes with two spatial samples or more")
    if any(a.device != t.device or a.dtype != t.dtype for a in axes.values()):
        raise ValueError("physics axes need a common floating point type and device")
    if grid is not None:
        # File and tensor inputs share the same rules for placement and cell faces.
        if not isinstance(grid, dict):
            raise ValueError("grid: expected object")
        if _permutation(axes, grid) is not None:
            order = "".join(reversed(axes))
            raise ValueError(f"evaluate_physics requires grid.order='{order}'. "
                             f"Arrange fields, inputs and coordinate tensors as [t,{','.join(order)}]")
        grid = {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in {**axes, **grid}.items()}
        layout = _grid_axes({"grid": grid})
        if layout.keys() != axes.keys() or any(not torch.equal(layout[k].to(a), a) for k, a in axes.items()):
            raise ValueError("grid coordinates must match the physical axes")
    if not timed and len(t) != 1:
        raise ValueError("steady physics requires one frame")
    layout = {"grid": grid or {}}
    if masks is not None:
        check_keys(masks, fields, "target masks")

    def field_domain(key):
        # Unused fields may live on other meshes and need no mask here.
        if masks and key in masks:
            return binary_mask(inputs, masks[key], layout, realized)

    return _evaluate(
        terms, fields, inputs, axes, t, layout=layout, coordinates=coordinates, training=training,
        field_domain=field_domain, timed=timed, origin=origin, realized=realized,
    )


def _evaluate(terms, fields, inputs, axes, t, *, layout, timed, origin, realized,
              coordinates=None, training=False, check_only=False, check_origin=False,
              field_domain=None, field_frames=None, cropped=False, pointwise=False):
    grid = layout["grid"]
    total = axes["x"].new_zeros(())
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
            if not valid_unit(unit):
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
            interface = _interface(term, axes)
            mask = binary_mask(inputs, term["mask"], layout, realized) if "mask" in term else None
            keep, w, support_unit = _support(
                term, mask, axes, t, grid, check_only=skip and not check_origin, frames_only=check_origin,
                timed=timed, origin=origin, interface=interface,
            )
            r = _residual(
                term, fields, inputs, axes, t, coordinates, keep, realized=realized, interface=interface,
                coefficients=_coefficients(term, inputs, fields, layout, realized),
                layout=layout, field_domain=field_domain, field_frames=field_frames, check_only=check_only,
                cropped=cropped, pointwise=pointwise,
            )
            if check_only and r:
                return True
            if skip:
                continue
            if keep is None:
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
            if w is None:  # Counting measure needs no array of ones.
                w = penalty.new_ones(())
                mass = r.numel()
            else:
                mass = w.sum()
                if not torch.isfinite(mass) or mass <= 0:
                    raise ValueError("nonfinite or zero measure")
            p = (w / mass).expand_as(r)
            loss = (penalty * p).sum()
            total = total + weight * loss
            if not torch.isfinite(loss) or not torch.isfinite(total):
                raise ValueError("nonfinite physics loss")
            if training:
                continue
            value = r.detach().double()
            peak, pos = absolute_peak(value, keep)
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
                "max_abs": peak,
                "worst_index_t" + "".join(reversed(axes)): pos,
                "signed_integral": float((value * w).sum()),
                "measure_total": float(mass),
                "measure_unit": support_unit,
            }
            if "tolerance" in term:
                info["violation_fraction"] = float(p[value.abs() > tol].sum())
            reports[name] = info
        except (SyntaxError, TypeError, KeyError, ValueError, OverflowError) as exc:
            raise ValueError(f"physics term {name!r}: {exc}") from exc
    return False if check_only else (total, reports)
