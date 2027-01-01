"""Resolve a predictor's column layout and assemble its inputs on the physical clock."""

from dataclasses import dataclass

import torch

from . import evolution, grid_networks
from .grid import check_extent, read_point_layout
from .point_inputs import scaled_layout
from .projection import project_maps
from .transforms import input_names, standardized_channel


def scalar_names(signature):
    return set(signature["conditions"]).union(signature.get("signal_features", ()))


def scalar_inputs(options, form, signature, ndim, layouts):
    """Resolve frame columns from fitted source types, never from one map's values."""
    if form not in {"dense", "points"}:
        return None
    names = options["features"]
    if "projected" in options:
        # Saved projections fix the exact split, including older projected signals.
        return [k for k in names if k not in options["projected"]]
    if options.get("compact"):
        return names  # Explicitly require even maps to be constant in space.
    if "scalar_inputs" in options:
        return options["scalar_inputs"]
    external = set(names) & layouts.keys()
    # Old archives without scalar_inputs must keep their fitted encoder widths.
    if ("signal_features" in signature and options.get("compact", True)
            and (form == "points" or ndim != 2 or external)):
        scalar = scalar_names(signature)
        return [k for k in names if k in scalar]
    return [k for k in names if k in signature["conditions"]] if external else None


def condition_names(options, form):
    """The same columns must be spatially constant during fitting and prediction."""
    if form == "vector" or options.get("compact"):
        return options["features"]
    trend = options.get("center_field")
    return trend if isinstance(trend, list) else options.get("condition", ())


def check_constant(sample, names):
    for k in names:
        v = sample.raw[k]
        if not torch.equal(v, v[(slice(None),) + (slice(0, 1),) * (v.ndim - 1)].expand_as(v)):
            raise ValueError(f"{sample.id}: {k} must be spatially constant")


@dataclass(frozen=True)
class FrameColumns:
    """Indices are in source order, except controls which address the direct branch."""
    scalars: list[str] | None
    order: list[int]
    maps: list[int]
    controls: list[int]
    constant: list[str] | tuple
    point_groups: dict[str, list[int]]


def frame_columns(options, form, signature, shape, layouts, groups):
    """Resolve the same column order for construction, restoration and comparison."""
    names = options["features"]
    scalars = scalar_inputs(options, form, signature, len(shape) - 2, layouts)
    maps = [names.index(k) for k in options.get("projected", ())]
    if options["kind"] == "cnn_deeponet":
        if scalars is None:
            raise ValueError("cnn_deeponet requires fitted scalar columns")
        maps = [i for i, name in enumerate(names) if name not in scalars]
    order = list(range(shape[0]))
    controls = options.get("interacting", [])
    if scalars is not None and (maps or "projected" in options):
        # Dense projections and convolutional encoders put clocks before maps.
        direct = [i for i in order if i not in maps]
        order = direct + maps
        controls = [direct.index(i) for i in controls]
    return FrameColumns(scalars, order, maps, controls, condition_names(options, form), groups)


def _position(axis, values=None):
    if values is None:
        values = axis
    return 2 * (values - axis[0]) / (axis[-1] - axis[0]) - 1


def _grid_resolution(sample, source, grid):
    """Compare only the map channels replaced by a coarser input grid."""
    scalar = scalar_names(sample.signature)
    maps = [i for i, name in enumerate(sample.names) if name not in scalar]
    if not maps:
        return None
    exact = [i for i in range(grid.size(1)) if i not in maps]
    values = grid[:, maps]
    width = grid_networks.resize_radius(source[:, maps], values)
    return grid[:, exact], values.flatten(1), width.flatten(1)


def _flat_columns(columns, clock):
    if not columns:
        return clock.new_empty(len(clock), 0)
    if len(columns) == 1:
        return columns[0].flatten(1)
    return torch.cat([v.flatten(1) for v in columns], 1)


def _frame_features(model, sample, stats):
    """Keep map columns separate from the clock until a fitted projection is applied."""
    form = model.input_form
    layout = model.frame_columns
    scalars = model.options["features"] if form == "vector" else layout.scalars or ()
    keys = input_names(sample)
    columns = [
        standardized_channel(sample, stats, model.options, i, keys[i],
                             vector=i >= len(sample.names) or keys[i] in scalars)
        for i in layout.order
    ]
    if layout.point_groups:
        clouds = {}
        param = next(model.parameters())
        for key, indices in layout.point_groups.items():
            support = scaled_layout(sample.map_axes[key], model.options["point_frames"][key])
            values = torch.stack([columns[i] for i in indices], -1)
            clouds[key] = support, values.to(param)
        fixed = [v for size, v in zip(model.sizes, columns, strict=True) if size]
        return _flat_columns(fixed, sample.t).to(param), clouds
    if layout.scalars is not None:
        if "projected" not in model.options:
            return (_flat_columns(columns, sample.t),)
        n = len(columns) - len(layout.maps)
        direct = _flat_columns(columns[:n], sample.t)
        maps = columns[n:]
        if all(v.stride(0) == 0 for v in maps):
            maps = [v[:1] for v in maps]
        return direct, _flat_columns(maps, sample.t)
    if form in {"grid", "history"}:
        # Stack coordinates with the features once, without copying the full space-time input.
        positions = [_position(x) for x in sample.axes.values()]
        columns.extend(torch.meshgrid(*reversed(positions), indexing="ij")[::-1])
    shape = (len(sample.t), *(1,) * len(sample.axes)) if form == "vector" else sample.shape
    return (torch.stack([v.expand(shape) for v in columns], dim=1),)


def frame_inputs(model, sample, stats, *, resolution=None):
    """Unbatched host data. Only independent frames may be stacked across cases."""
    check_constant(sample, model.frame_columns.constant)
    form = model.input_form
    if model.options["kind"] in evolution.STEPS:
        return evolution.frames(sample, stats, model.options)
    features = _frame_features(model, sample, stats)
    if form not in {"grid", "history"}:
        return features
    z, = features
    if form == "history":
        # The normalized clock is already a spatially constant input.
        tau = z[:, input_names(sample).index("t")].flatten(1)[:, 0]
        return z, tau
    if not hasattr(model, "output_size"):
        return features
    grid = grid_networks.resize(z, model.options["latent_grid"], antialias=True)
    if resolution is not None and grid.shape != z.shape:
        grid = grid.to(next(model.parameters()))
        # Extra coefficients derived from this grid carry no independent input.
        parts = _grid_resolution(sample, z, grid)
        if parts is not None:
            resolution.append(parts)
    return (grid,)


def query_inputs(model, sample, stats, *, derivatives=False, points=None):
    """Coordinates for independent point decoders, shared on a fixed steady grid."""
    if model.input_form != "points":
        return (), None
    axes = getattr(model, "volume_axes", sample.axes)
    # Differentiate on the equation clock, even if only the requested
    # coordinates are passed through the pointwise decoder.
    support = sample.physics_sample if derivatives else None
    if points is not None:
        q = read_point_layout({"points": points})["points"]
        if q.shape[1] != len(axes):
            raise ValueError("specify physical positions [N, d] in m")
        for axis, v in zip(axes.values(), q.unbind(1)):
            check_extent(axis, v)
    else:
        q = getattr(model, "volume_nodes", None)

    # Normalize shared axes before broadcasting. For spatial autograd each
    # query needs its own independent physical coordinates instead.
    space = list(axes.values()) if q is None else q.unbind(1)
    if not derivatives:
        space = [_position(axis, v) for axis, v in zip(axes.values(), space)]
    if q is None:
        space = torch.meshgrid(*reversed(space), indexing="ij")[::-1]
    t = (support or sample).t.reshape(-1, *(1,) * space[0].ndim)
    coords = None
    if derivatives:
        grid = torch.broadcast_tensors(*space, t)
        coords = {k: v.clone().requires_grad_() for k, v in zip((*axes, "t"), grid)}
        xyz = coords if support is None else {k: v[support.requested] for k, v in coords.items()}
        t = xyz["t"]
        space = [_position(axis, xyz[k]) for k, axis in axes.items()]
    if sample.signature["timed"]:
        i = input_names(sample).index("t")
        tau = (t - stats["in_mean"][i]) / stats["in_std"][i]
    else:
        tau = t * 0
    return (torch.stack(torch.broadcast_tensors(*space, tau), dim=-1),), coords


def prepare_frames(model, inputs, resolution=None):
    """Apply the predictor's precision and fixed projection before comparison or execution."""
    if model.frame_columns.point_groups:
        return inputs
    param = next(model.parameters())
    args = tuple(x.to(param) for x in inputs)
    if "projected" not in model.options:
        return args
    if model.frame_columns.scalars is not None:
        direct, maps, *rest = args
        controls = direct[:, model.frame_columns.controls] if model.coupling is not None else None
        code = project_maps(model, maps, controls, resolution, direct=direct)
        return (torch.cat((direct, code), 1), *rest)
    x, *rest = args
    # Grid projections augment the retained channels. A coarser grid already
    # recorded which of those channels are distinguishable after resampling.
    if resolution is not None and not resolution:
        resolution.append((x, None, None))
    controls = x[:, model.frame_columns.controls].flatten(2)[..., 0] if model.coupling is not None else None
    code = project_maps(model, x[:, model.frame_columns.maps].flatten(1), controls)
    grid = code.view(*code.shape, *(1,) * (x.ndim - 2)).expand(-1, -1, *x.shape[2:])
    return (torch.cat((x, grid), 1), *rest)


def assemble(model, sample, stats, *, derivatives=False, points=None, resolution=None):
    if model.input_form == "fixed":
        if resolution is not None and hasattr(model, "projection"):
            return (model.encode(sample, stats, resolution),), None
        return (model.encode(sample, stats),), None
    inputs = frame_inputs(model, sample, stats, resolution=resolution)
    queries, coords = query_inputs(model, sample, stats, derivatives=derivatives, points=points)
    return prepare_frames(model, (*inputs, *queries), resolution), coords
