"""Residuals in physical coordinates for one trajectory of scalar fields."""

import ast
import keyword
import math
import operator
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from functools import lru_cache, partial
from typing import NamedTuple

import torch

from .data import axis_permutation, binary_mask, check_keys, grid_axes, input_unit
from .equations import CONDUCTION, FACE_FLUX, TIME_DERIVATIVES, on_grid, operators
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


def _support(term, mask, axes, t, grid, *, check_only, timed, origin, interface):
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
    elif boundary:
        key = boundary[0]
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
    window = None
    if "time" in term:
        start, end = (_number(v, "time") for v in term["time"])
        if start > end:
            raise ValueError("time requires start <= end")
        window = start, end
    shape = (len(t), *map(len, reversed(axes.values())))
    if mask is not None:
        on_grid(mask, term["mask"], shape)
    if check_only:
        return None, None, None

    region_slices = [slice(None)] * len(shape)
    if boundary:
        key, index = boundary
        dim = 0 if key == "t" else -1 - list(axes).index(key)
        start = index if index >= 0 else shape[dim] + index
        region_slices[dim] = slice(start, start + 1)
    elif region in ("interior", "axis_interior"):
        for i, axis in enumerate(axes, 1):
            region_slices[-i] = slice(0 if region == "axis_interior" and axis == "x" else 1, -1)

    # Resolve the scored frames on the original clock, even for disjoint masks.
    active = tuple(region_slices)
    time = torch.zeros(len(t), device=x.device, dtype=torch.bool)
    if mask is None:
        time[active[0]] = all(len(axis[active[-i]]) for i, axis in enumerate(axes.values(), 1))
    else:
        time[active[0]] = mask[active].any(dim=tuple(range(1, len(shape))))
    if window is not None:
        start, end = window
        time &= (start <= t) & (t <= end)
    if not time.any():
        if term.get("optional", False):
            return None, None, None
        raise ValueError("no applicable points")
    return time, active[1:], boundary


def _quadrature(term, axes, t, grid, time, boundary, interface):
    """Resolve integration once, on the complete physical clock."""
    measure = term.get("measure", "cartesian")
    if measure == "samples":
        return None, None, "1"
    # Promote the axes before forming differences and products. The stencil
    # still uses the original coordinates and their differentiation graph.
    t = t.double()
    axes = {k: v.double() for k, v in axes.items()}
    # Integrate the spatial total only over adjacent, applicable frames.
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
    if boundary and boundary[0] != "t":
        key = boundary[0]
        dimension -= 1
        # Integrate along the face. A radial wall carries circumference instead of area.
        area = torch.ones_like(axes[key])
        if key == "x" and measure == "axisymmetric":
            area = 2 * math.pi * (area * interface[2] if term.get("region") == "interface" else axes["x"])
        spatial[list(axes).index(key)] = area
    return tensor_weights(*spatial), wt, measure_unit(dimension, over_time=not single_time)


def _samples(time, region_slices, mask, axes, quadrature, frames, score=None):
    """Build the mask and weights only for the frames needed by this evaluation."""
    area, wt, _ = quadrature
    selected = time if frames is None else time[frames]
    shape = (len(selected), *map(len, reversed(axes.values())))
    keep = time.new_zeros(shape)
    active = (slice(None), *region_slices)
    scored = selected.reshape(-1, *(1,) * len(axes))
    if mask is not None:
        scored = scored & (mask[active] if frames is None else mask[active][frames])
    keep[active] = scored
    if score is not None:
        keep[:score.start - frames.start] = False
        keep[score.stop - frames.start:] = False
    if wt is None:
        return keep, None
    weights = tensor_weights(area, wt if frames is None else wt[frames])
    return keep, masked_values(weights, keep)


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
            # A channel can share an operator's spelling: dx(u) + dx.
            calls = {n.func for n in ast.walk(tree) if isinstance(n, ast.Call)}
            names.update(n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n not in calls)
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


def _check_connection(key, value, selected, spatial_diff, axes, coordinates, coordinate, *, external_field):
    # A connected factor in a product can hide a detached operand.
    samples = value[selected.flatten(1).any(1)]
    varying = [coordinate(k) for i, k in enumerate(axes, 1) if k in spatial_diff
               and not torch.equal(samples, samples.narrow(-i, 0, 1).expand_as(samples))]
    if varying:
        if (not value.requires_grad or not all(c.requires_grad for c in varying)
                or any(g is None for g in torch.autograd.grad(
                    value.sum(), varying, retain_graph=True, allow_unused=True))):
            raise ValueError(f"{key}: spatially varying operand disconnected from coordinates, use grid")
    elif external_field:
        # Equal samples need not imply a constant function. Dependence on
        # another physical coordinate alone permits a zero partial derivative.
        candidates = {k: c for k, c in coordinates.items()
                      if (k == "t" or k in axes) and isinstance(c, torch.Tensor) and c.requires_grad}
        if value.requires_grad and candidates:
            grads = torch.autograd.grad(value.sum(), tuple(candidates.values()), retain_graph=True, allow_unused=True)
            for k, grad in zip(candidates, grads):
                if grad is not None:
                    coordinate(k)
                    return
        raise ValueError(f"{key}: field disconnected from coordinates, use grid or supply constants as inputs")


def _interpolate(name, rows, arg: torch.Tensor, t):
    x, y = torch.tensor(rows, device=t.device, dtype=torch.float64).T.contiguous()
    # Compare at the argument's resolution, then interpolate in double precision.
    if arg.dtype != x.dtype:
        x = x.to(arg.dtype).double()
        if not torch.isfinite(x).all() or not (x.diff() > 0).all():
            raise ValueError(f"{name}: insufficient precision for table arguments")
    arg = arg.double()
    if not ((x[0] <= arg) & (arg <= x[-1])).all():
        raise ValueError(f"{name}: table argument outside range")
    # At a knot take the left slope, except at the first knot.
    hi = torch.searchsorted(x, arg).clamp_min(1)
    lo = hi - 1
    f = (arg - x[lo]) / (x[hi] - x[lo])
    return y[lo] + f * (y[hi] - y[lo])


_BINARY: dict[type[ast.operator], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
}


def _operand(key, value, active, shape, frames, *, field_start, field_domain):
    """Align a full-clock mask with one operand, which may lack the auxiliary origin."""
    expected = (shape[0] - field_start, *shape[1:]) if field_start else shape
    on_grid(value, key, expected)
    if field_domain is not None and (domain := field_domain(key)) is not None:
        on_grid(domain, key, shape)
        if frames is not None:
            domain = domain[frames]
        if active is not None and not masked_values(domain, active).all():
            raise ValueError(f"nonfinite operand: required samples outside the domain of {key}")
    if active is None:
        return value, None
    if not value.is_floating_point():
        raise ValueError(f"{key} requires floating-point values")
    if field_start:
        # An input-only stencil may still read the origin.
        available = slice(field_start, None) if frames is None else frames >= field_start
        selected = active[available]
        if len(selected) < len(active) and active[0].any():
            raise ValueError(f"{key} requires a prediction at origin_time")
        active = selected
        if frames is not None:
            frames = frames[available] - field_start
    return (value if frames is None else value[frames]), active


def _read(resolve, apply, node, requested, spatial_diff=("", ""), *, on_face=False):
    """Walk the syntax without retaining a recursive closure over the field graph."""
    read = partial(_read, resolve, apply)

    def at_points(fn, *args):
        # On empty support all operands still need to be checked.
        parts = [read(arg, requested, spatial_diff, on_face=on_face) for arg in args]
        return None if parts[0] is None else fn(*parts)

    match node:
        case ast.Constant(value=literal):
            value = resolve(_number(literal, "constant"), requested, spatial_diff)
        case ast.Name(id=key) | str(key):
            value = resolve(key, requested, spatial_diff, on_face=on_face)
        case ast.UnaryOp(op=ast.USub(), operand=arg):
            value = at_points(operator.neg, arg)
        case ast.UnaryOp(op=ast.UAdd(), operand=arg):
            value = at_points(operator.pos, arg)
        case ast.BinOp(left=arg, op=ast.Pow(), right=power):
            try:
                exponent = _number(ast.literal_eval(power), "power")
            except ValueError as exc:
                raise ValueError("power must be a finite numeric literal") from exc
            value = at_points(lambda v: v.pow(exponent), arg)
        case ast.BinOp(left=a, op=op, right=b) if (fn := _BINARY.get(type(op))) is not None:
            value = at_points(fn, a, b)
        case ast.Call(func=ast.Name(id="abs"), args=[arg], keywords=[]):
            value = at_points(torch.abs, arg)
        case ast.Call(func=ast.Name(id=("field" | "input") as name), args=[arg], keywords=[]):
            key = getattr(arg, "value", None)
            if not isinstance(key, str):
                raise ValueError(f"{name} requires a quoted name")
            value = resolve(key, requested, spatial_diff, source=name)
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
            value = apply(name, args, requested, spatial_diff, read, on_face)
        case _:
            raise ValueError("unsupported expression syntax")
    if value is not None and not torch.isfinite(value).all():
        raise ValueError("nonfinite operand or residual")
    return value


def _residual(term, fields, inputs, axes, t, coordinates, keep, *, coefficients,
              layout, field_domain, field_start, realized, cropped, pointwise, interface,
              trace=None, frames=None):
    check_only = trace is not None
    method = term.get("method", "grid")
    if method not in ("grid", "autograd"):
        raise ValueError(f"unknown method {method}")
    auto = method == "autograd"
    if auto and not check_only and keep is not None and (coordinates is None or not torch.is_grad_enabled()):
        raise ValueError("autograd requires physical coordinate gradients")
    ordered_axes = {"t": t, **dict(reversed(axes.items()))}
    values = torch.meshgrid(*ordered_axes.values(), indexing="ij")
    mesh = dict(zip(ordered_axes, values))
    shape = values[0].shape
    required_frames = torch.zeros_like(keep) if check_only and keep is not None else None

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
        required = (FACE_FLUX,) if region == "interface" else CONDUCTION
        if not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in required
                   for n in ast.walk(tree)):
            raise ValueError("interface requires " + " or ".join(required))
    apply = operators(term, axes, t, coordinate, layout=layout, realized=realized, cropped=cropped,
                      pointwise=pointwise, interface=interface, boundary=_BOUNDARIES.get(region),
                      check_only=check_only, frames=frames)

    def sample(key, source, active, spatial_diff, *, field):
        if check_only:  # During audit, field entries are unit names.
            if trace == "fields" and field and active is not None and required_frames is not None:
                required_frames.logical_or_(active)
            return None
        value, selected = _operand(
            key, source[key], active, shape, frames,
            field_start=field_start if field else 0, field_domain=field_domain if field else None,
        )
        if selected is None:
            return None
        derivatives, constancy = spatial_diff
        if field:
            derivatives += constancy
        if auto and derivatives:
            _check_connection(key, value, selected, derivatives, axes, coordinates, coordinate,
                              external_field=field and not pointwise)
        return masked_values(value, selected)

    def resolve(key, requested, spatial_diff, *, source=None, on_face=False):
        # Include all inputs, coordinates and literals when tracing stencils.
        if trace == "stencil" and requested is not None and required_frames is not None:
            required_frames.logical_or_(requested)
        active = None if check_only else requested
        if source is not None:
            values = fields if source == "field" else inputs
            if key not in values:
                raise ValueError(f"unknown {source} {key!r}")
            return sample(key, values, requested, spatial_diff, field=source == "field")
        if isinstance(key, float):
            return t.new_full((int(active.count_nonzero()),), key) if active is not None else None
        if key in coefficients:
            spec = coefficients[key]
            if requested is None:
                return None
            if "value" in spec:
                return t.new_full((int(requested.count_nonzero()),), spec["value"]) if not check_only else None
            arg = spec.get("argument", spec.get("input"))
            field = "argument" in spec and arg in fields
            value = sample(arg, fields if field else inputs, requested, spatial_diff, field=field)
            if value is None:
                return None
            if "table" in spec:
                return _interpolate(key, spec["table"], value, t)
            if "range" in spec and not ((spec["range"][0] <= value) & (value <= spec["range"][1])).all():
                raise ValueError(f"{key}: coefficient input outside range")
            return value
        if auto and active is not None and key in mesh and key in coordinates:
            coordinate(key)
        matches = [src for src in (mesh, inputs, fields) if key in src]
        if len(matches) != 1:
            raise ValueError(f"unknown or ambiguous quantity {key}")
        value = sample(key, matches[0], requested, spatial_diff, field=key in fields)
        if on_face and key == interface[0] and value is not None:
            return torch.full_like(value, interface[2])
        return value

    result = _read(resolve, apply, tree.body, keep, on_face=region == "interface" and not check_only)
    return required_frames if check_only else result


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


def physics_support(terms, sample, spec, *, trace=True):
    """Trace which field frames each applicable equation reads, including time stencils."""
    if not terms:
        return {}
    sample = sample.physics_sample or sample
    try:
        _, required = _evaluate(
            terms, spec["targets"], _equation_inputs(sample), sample.axes, sample.t,
            layout=spec, purpose="frames" if trace else "check", timed=sample.signature["timed"],
            origin=sample.origin_time, realized=sample.realized,
        )
        return required
    except ValueError as exc:
        raise ValueError(f"{sample.id}: {exc}") from exc


def evaluate_sample(terms, fields, sample, spec, *, training=False, coordinates=None, external=False, cropped=False):
    """Evaluate with the same physical layout in training, prediction and replay."""
    if not terms:
        return sample.x.new_zeros(()), {}
    # Keep the original time axis for stencils, integration and report indices.
    # Only the predicted fields may be shorter than the known inputs.
    field_start = 0
    if sample.physics_sample is not None:
        sample = sample.physics_sample
        field_start = sample.requested.start or 0
    return _evaluate(
        terms, fields, _equation_inputs(sample), sample.axes, sample.t, timed=sample.signature["timed"],
        origin=sample.origin_time, realized=sample.realized, layout=spec, field_start=field_start,
        coordinates=coordinates, purpose="training" if training else "report",
        field_domain=None if external else sample.domains.get, cropped=cropped,
        pointwise=True,  # Only the independent coordinate decoder supplies a live graph here.
    )


def _physical_axes(axes, x, y):
    if axes is None:
        axes = {"x": x, "y": y}
    elif x is not None or y is not None:
        raise ValueError("pass axes or x and y separately")
    if not isinstance(axes, dict) or set(axes) not in (set("x"), set("xy"), set("xyz")):
        raise ValueError("physics needs regular Cartesian axes x, x/y or x/y/z")
    return axes


def _validated_axis(name, axis) -> torch.Tensor:
    if (
        not isinstance(axis, torch.Tensor)
        or not axis.is_floating_point()
        or axis.ndim != 1
        or len(axis) < (1 if name == "t" else 2)
        or not torch.isfinite(axis).all()
        or not (axis.diff() > 0).all()
    ):
        raise ValueError("physics requires increasing, finite axes with two spatial samples or more")
    return axis


def evaluate_physics(
    terms, fields: Mapping[str, torch.Tensor], inputs, x=None, y=None, t=None, *, axes=None, timed=True,
    origin=None, realized=None, coordinates=None, training=False, grid=None, masks=None,
):
    """Evaluate physical residuals on [t, ..., x]. The original x, y, t call remains valid."""
    axes = _physical_axes(axes, x, y)
    if not terms:
        return axes["x"].new_zeros(()), {}
    axes = {k: _validated_axis(k, axes[k]) for k in "xyz" if k in axes}
    t = _validated_axis("t", t)
    if any(a.device != t.device or a.dtype != t.dtype for a in axes.values()):
        raise ValueError("physics axes need a common floating point type and device")
    if grid is not None:
        # File and tensor inputs share the same rules for placement and cell faces.
        if not isinstance(grid, dict):
            raise ValueError("grid: expected object")
        if axis_permutation(axes, grid) is not None:
            order = "".join(reversed(axes))
            raise ValueError(f"evaluate_physics requires grid.order='{order}'. "
                             f"Arrange fields, inputs and coordinate tensors as [t,{','.join(order)}]")
        grid = {k: v.tolist() if isinstance(v, torch.Tensor) else v for k, v in {**axes, **grid}.items()}
        layout = grid_axes({"grid": grid})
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
        terms, fields, inputs, axes, t, layout=layout, coordinates=coordinates,
        purpose="training" if training else "report",
        field_domain=field_domain, timed=timed, origin=origin, realized=realized,
    )


class _Options(NamedTuple):
    unit: str
    weight: float
    scale: float
    relation: str
    kind: str
    delta: float
    tolerance: float | None


def _options(term):
    """Validate each declaration even if this case has no applicable samples."""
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
    tol = None
    if "tolerance" in term:
        tol = _number(term["tolerance"], "tolerance")
        if tol < 0:
            raise ValueError("tolerance must be nonnegative")
    return _Options(unit, weight, scale, relation, kind, delta, tol)


@torch.no_grad()
def _report(options, r, keep, axes, loss, w, mass, p, support_unit, frames):
    """Report violations on their physical measure, before loss scaling."""
    value = r.detach().double()
    peak, pos = absolute_peak(value, keep)
    if frames is not None:
        pos[0] = int(frames[pos[0]])
    info = {
        "unit": options.unit,
        "status": "evaluated",
        "count": value.numel(),
        "loss": float(loss.detach()),
        "weight": options.weight,
        "relation": options.relation,
        "scale": options.scale,
        "rms": float((value.square() * p).sum().sqrt()),
        "mae": float((value.abs() * p).sum()),
        "max_abs": peak,
        "worst_index_t" + "".join(reversed(axes)): pos,
        "signed_integral": float((value * w).sum()),
        "measure_total": float(mass),
        "measure_unit": support_unit,
    }
    if options.tolerance is not None:
        info["violation_fraction"] = float(p[value.abs() > options.tolerance].sum())
    return info


@contextmanager
def _term_errors(name):
    try:
        yield
    except (SyntaxError, TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError(f"physics term {name!r}: {exc}") from exc


def _prepare_term(term, fields, inputs, axes, t, layout, timed, origin, realized, *, check_only, masks=None):
    """Resolve names and applicability before restricting the computation to a stencil."""
    interface = _interface(term, axes)
    mask = None
    if "mask" in term:
        key = term["mask"]
        if masks is None:
            masks = {}
        if key not in masks:
            masks[key] = binary_mask(inputs, key, layout, realized)
        mask = masks[key]
    time, region, boundary = _support(
        term, mask, axes, t, layout["grid"], check_only=check_only,
        timed=timed, origin=origin, interface=interface,
    )
    residual = partial(_residual, term, realized=realized, interface=interface, layout=layout,
                       coefficients=_coefficients(term, inputs, fields, layout, realized))
    return residual, time, region, mask, boundary, interface


def _penalty(r, options):
    if options.relation == "le":
        r = r.relu()
    elif options.relation == "ge":
        r = -(-r).relu()
    return r, point_loss(r.double() / options.scale, options.kind, delta=options.delta)


def _time_radius(node):
    """Each nested time derivative expands the interior stencil by one frame."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in TIME_DERIVATIVES:
        return max(1 + _time_radius(node.args[0]), *(_time_radius(a) for a in node.args[1:]), 0)
    return max((_time_radius(child) for child in ast.iter_child_nodes(node)), default=0)


def history_penalty(terms, sample, spec, block):
    """Use complete-clock support and normalization, even for disjoint masks."""
    t, axes = sample.t, sample.axes
    prepared = []
    radius = 0
    inputs = _equation_inputs(sample)
    masks = {}
    for term in terms:
        name = term["name"]
        with _term_errors(name):
            options = _options(term)
            residual, time, region, mask, boundary, interface = _prepare_term(
                term, spec["targets"], inputs, axes, t, spec, sample.signature["timed"],
                sample.origin_time, sample.realized, check_only=False, masks=masks,
            )
            if time is None or region is None:
                continue  # Optional, already checked during preparation.
            radius = max(radius, _time_radius(_expression(term["expr"]).body))
            # Sum the original measure without allocating a space-time weight tensor.
            quadrature = _quadrature(term, axes, t, spec["grid"], time, boundary, interface)
            area, dt, _ = quadrature
            if mask is None:
                if area is None or dt is None:
                    sites = math.prod(len(a[s]) for a, s in zip(reversed(axes.values()), region))
                    mass = sites * int(time.sum())
                else:
                    mass = area[region].sum() * dt.sum()
            else:
                mass = t.new_zeros((), dtype=torch.float64)
                for i in range(0, len(t), block):
                    keep, w = _samples(time, region, mask, axes, quadrature, slice(i, i + block))
                    mass = mass + (keep.sum() if w is None else w.sum())
            if not math.isfinite(mass) or mass <= 0:
                raise ValueError("nonfinite or zero measure")
            prepared.append((name, residual, options, time, region, mask, quadrature, mass))

    def evaluate(fields, window, score):
        # Only the centre is scored. Both margins participate in differentiation.
        view = sample.frame_slice(window)
        inputs = _equation_inputs(view)
        total = t.new_zeros(())
        for name, residual, options, time, region, mask, quadrature, mass in prepared:
            if not time[score].any():
                continue
            with _term_errors(name):
                keep, w = _samples(time, region, mask, axes, quadrature, window, score)
                r = residual(fields, inputs, axes, view.t, None, keep, field_domain=view.domains.get,
                             field_start=0, cropped=False, pointwise=True)
                _, cost = _penalty(r, options)
                loss = (cost * ((1 if w is None else w) / mass)).sum()
                total = total + options.weight * loss
                if not torch.isfinite(total):
                    raise ValueError("nonfinite physics loss")
        return total

    return radius, evaluate


def _evaluate(terms, fields, inputs, axes, t, *, layout, timed, origin, realized, purpose,
              coordinates=None, field_domain=None, field_start=0, cropped=False, pointwise=False):
    check_only = purpose in ("check", "frames")
    training = purpose == "training"
    # Gradients of shared axes sum over samples. Keep the original reduction
    # order when those coordinates themselves are differentiated.
    axis_grad = any(axis.requires_grad for axis in (t, *axes.values()))
    total = axes["x"].new_zeros(())
    reports = {}
    names = set()
    for term in terms:
        if not isinstance(term, dict) or not isinstance(term.get("name"), str):
            raise ValueError("each physics term requires a name")
        name = term["name"]
        with _term_errors(name):
            if not name.strip() or name in names:
                raise ValueError("empty or duplicate name")
            names.add(name)
            options = _options(term)
            skip = training and options.weight == 0
            equation, time, region, mask, boundary, interface = _prepare_term(
                term, fields, inputs, axes, t, layout, timed, origin, realized,
                check_only=skip or purpose == "check",
            )
            residual = partial(equation, fields, inputs, axes, t, coordinates,
                               field_domain=field_domain, field_start=field_start, cropped=cropped, pointwise=pointwise)
            if check_only:
                required = residual(time, trace="fields")
                if required is not None:
                    reports[name] = required
                continue
            if time is None:
                residual(None)  # Validate references and shapes even on empty support.
                if not skip:
                    reports[name] = {
                        "unit": options.unit,
                        "count": 0,
                        "status": "not_applicable",
                        "reason": "empty_support",
                    }
                continue
            frames = None
            if not axis_grad and term.get("method", "grid") == "grid" and not time.all():
                required = residual(time, trace="stencil")
                # An artificial gap between disjoint stencils must not overflow
                # the clock dtype. Even an unused slope could poison backward.
                if required is not None and not required.all() and torch.isfinite(t[-1] - t[0]):
                    frames = required.nonzero().flatten()
            quadrature = _quadrature(term, axes, t, layout["grid"], time, boundary, interface)
            keep, w = _samples(time, region, mask, axes, quadrature, frames)
            r, penalty = _penalty(residual(keep, frames=frames), options)
            if w is None:  # Counting measure needs no array of ones.
                w = penalty.new_ones(())
                mass = r.numel()
            else:
                mass = w.sum()
                if not torch.isfinite(mass) or mass <= 0:
                    raise ValueError("nonfinite or zero measure")
            p = (w / mass).expand_as(r)
            loss = (penalty * p).sum()
            total = total + options.weight * loss
            if not torch.isfinite(loss) or not torch.isfinite(total):
                raise ValueError("nonfinite physics loss")
            if not training:
                reports[name] = _report(options, r, keep, axes, loss, w, mass, p, quadrature[2], frames)
    return total, reports
