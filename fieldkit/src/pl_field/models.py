"""Field predictors and the data each architecture requires."""

import math
from itertools import product

import torch
from torch import nn
from torch.nn import functional as F

from .cell import CellCNN, prepare_cell, validate_cell
from .data import check_keys, check_scales, point_layout, require_names, vector
from .grid import bracket, interpolate, section_grid, tensor_weights
from .pod import build_branch, field_basis, prepare_pod, validate_pod
from .projection import map_modes, project_maps
from .rbf import RBF, prepare_rbf, validate_rbf
from .transforms import (fit_fields, fit_reference, input_measure, input_names, physical_fields,
                         standardized, standardized_channel, validate_transforms)
from .units import valid_unit

# Names sharing input preparation and grid constraints use the same family.
# Preserve this choice for saved predictors even if the description is retired.
_ARCHITECTURES = {
    "mlp": ("dense", "Dense frame regression on a fixed grid. Small grids and table inputs. 1D/2D/3D."),
    "vector": ("vector", "Scalar conditions and drive features directly to a fixed field. 1D/2D/3D."),
    "rbf": ("rbf", "Gaussian kernel ridge regression on fixed steady supports, optionally in a POD basis. 1D/2D/3D."),
    "pod": ("pod", "Training-only POD and coefficient regression. Optional physical quadrature. 1D/2D/3D."),
    "unet": ("local", "Two-resolution convolution and skip connection. Local spatial inputs. 1D/2D/3D."),
    "cell_cnn": ("cell", "Multiscale cell-centred CNN with optional positive integral and shape outputs. 2D only."),
    "film_unet": ("conditioned", "Residual U-Net conditioned by spatially constant feature channels. 1D/2D/3D."),
    "fno": ("fourier", "Fourier neural operator with pointwise path. Grid residuals (PINO). 1D/2D/3D."),
    "uno": ("fourier", "U-shaped operator with fine and coarse Fourier layers and a skip connection. 1D/2D/3D."),
    "coordinate": ("points", "Global input encoding + smooth pointwise decoder. PINN spatial derivatives. 1D/2D/3D."),
    "gru": ("history", "Convolution and causal GRU over the requested trajectory, reset per case. 1D/2D/3D."),
    "conv_rnn": ("history", "Causal recurrence exchanging state with grid neighbours at each step. 1D/2D/3D."),
}

MODELS = {kind: text for kind, (_, text) in _ARCHITECTURES.items() if text}

# Keep fit settings in training or validation reports. Older model.json files also contain them.
UPDATE_OPTIONS = {
    "epochs", "lr", "loss", "loss_measure", "every", "loss_scales", "gradient_length",
    "physics_weights", "physics_methods", "batch_size", "microbatch", "optimizer", "weight_decay",
    "schedule", "device", "loss_space", "loss_average",
}


def _family(options):
    kind = options["kind"]
    if kind not in _ARCHITECTURES:
        raise ValueError(f"unknown predictor {kind!r}")
    return _ARCHITECTURES[kind][0]


def input_form(options, method="field"):
    family = _family(options)
    if family == "pod":
        return "fixed" if method == "coefficients" else "dense"
    if family == "rbf":
        return "fixed"
    if family in {"local", "conditioned", "cell", "fourier"}:
        return "grid"
    return family


def _option_names(options, method="field"):
    """Return the accepted training keys and the keys needed to reconstruct the predictor."""
    family = _family(options)
    common = {"kind", "features", "log_features", "log_targets"}
    fitted = set()
    if family == "rbf":
        common.update({"rank", "length_scale"})
        fitted.update({"matrix_shape", "spatial"})
        if options.get("spatial"):
            fitted.add("weighted")  # Map distances are evaluated at prediction too.
        return common | {"weighted", "ridge", "physics_weights"}, common | fitted
    common.update({"width", "asinh_targets", "precision", "internal_targets"})
    training = UPDATE_OPTIONS | {"internal_physics"}
    if input_form(options, method) == "dense" and "projected" not in options:
        fitted.add("scalar_inputs")
    if family == "pod":
        common.update({"rank", "linear_axis", "feature_weights", "profile_step"})
        training.update({"weighted", "ridge", "variable_projection"})
        fitted.update({"active", "levels", "spatial"})
    elif family == "cell":
        common.update({"positive", "inventory", "pair_scale"})
        training.add("unscaled")
    elif family == "fourier":
        common.update({"modes", "padding", "center_field", "latent_grid", "even_x"})
    elif family == "conditioned":
        common.add("condition")
    elif family == "points":
        common.update({"compact", "volume_grid"})
    if family in {"dense", "points", "local", "fourier", "pod"}:
        common.add("input_rank")
        if options.get("input_basis") in ("response", "variance"):
            training.add("input_basis")
        else:
            common.add("input_basis")
        if options.get("input_basis") == "interaction":
            fitted.update({"map_rank", "interacting"})
        if family != "pod" and "input_rank" in options:
            fitted.add("projected")
    return common | training, common | fitted


def restoration_options(options, method):
    training, keys = _option_names(options, method)
    check_keys(options, keys | training, "saved model")
    saved = {k: v for k, v in options.items() if k in keys}
    if "internal_targets" in saved:
        saved["internal_targets"] = {k: {"unit": v["unit"]} for k, v in saved["internal_targets"].items()}
    return saved


def needs_basis_labels(options):
    """Model construction can require transformed labels independently of the loss."""
    return (_family(options) == "pod" or bool(options.get("center_field"))
            or options.get("input_basis") in ("response", "interaction"))


def output_units(spec, options, *, fitting=True):
    """The candidate can solve additional fields without publishing them."""
    targets = spec["targets"]
    internal = options.get("internal_targets", {})
    if not isinstance(internal, dict):
        raise ValueError("internal_targets must map names to unit and scale")
    require_names(internal, "internal targets")
    result = dict(targets)
    for k, entry in sorted(internal.items()):
        check_keys(entry, {"unit", "scale"}, "internal target")
        if (k in targets or k in spec.get("teachers", {}) or k in spec.get("units", {})
                or not valid_unit(entry.get("unit"))):
            raise ValueError(f"{k}: expected a distinct internal field with a unit")
        if fitting:
            check_scales({k: entry.get("scale")}, internal, "internal targets")
        result[k] = entry["unit"]
    return result


def needs_coordinates(form, terms):
    required = any(t.get("method") == "autograd" for t in terms)
    if required and form != "points":
        raise ValueError("autograd terms need a coordinate model; for mixed comparisons use grid "
                         "evaluation and physics_methods for coordinate training")
    return required


def _volume_output(options, spec):
    """Fix P in world coordinates before fitting any branch of the comparison."""
    methods = options.get("physics_methods", {})
    if isinstance(methods, dict) and "autograd" in methods.values():
        raise ValueError("autograd on a volume cannot serve as a surface derivative")
    if not isinstance(options["volume_grid"], str):
        raise ValueError("volume_grid needs the name of a 3D source grid")
    group = spec.get("map_grids", {}).get(options["volume_grid"], {})
    grid = group.get("grid", {})
    if ("surface" not in spec or "z" not in grid or options.get("internal_targets")
            or any(t.get("method") == "autograd" for t in spec.get("physics", []))):
        raise ValueError("volume_grid requires a 3D source and a surface without auxiliary or autograd terms")
    axes = {k: vector(grid[k], k, 2) for k in "xyz"}
    local = [vector(spec["grid"][k], k, 2) for k in "xy"]
    plane = spec["surface"]
    points, _, _ = section_grid(plane["origin"], plane["basis"], local, axes)
    for axis, q in zip(axes.values(), points.unbind(-1)):
        bracket(axis, q)
    return axes, points


def validate(options, spec, layouts, *, built=False, validation=()):
    """Also used on restoration; reject unsupported domains rather than resampling."""
    kind = options["kind"]
    if not built and kind not in MODELS:
        raise ValueError(f"select model kind from {list(MODELS)}")
    family = _family(options)
    ndim = sum(k in spec["grid"] for k in "xyz")
    external = set(options["features"]) & layouts.keys()
    if external and (family not in {"points", "dense"} or options.get("compact")):
        raise ValueError(f"{kind}: separate map grids require coordinate or mlp without compact")
    if not built:
        training, _ = _option_names(options)
        check_keys(options, training, "model")
        if "volume_grid" in options:
            _volume_output(options, spec)
    transformed = validate_transforms(options, spec["targets"], validation)
    if family == "rbf":
        validate_rbf(options)
    elif family == "cell":
        validate_cell(options, spec, transformed)
    elif family == "fourier":
        axes = "xyz"[:ndim][::-1]
        size = options.get("latent_grid")
        if "latent_grid" in options and not (
            isinstance(size, list) and len(size) == ndim and all(
                type(n) is int and 2 <= n <= len(spec["grid"][axis]) for n, axis in zip(size, axes)
            )
        ):
            raise ValueError(f"latent_grid needs sizes in {axes} order within the original grid")
        if type(options.get("even_x", False)) is not bool:
            raise ValueError("even_x must be boolean")
        if (size or options.get("even_x")) and "x_edges" not in spec["grid"]:
            raise ValueError("latent_grid and even_x require uniform cell centers and explicit faces")
        if not isinstance(options.get("center_field", False), (bool, list)):
            raise ValueError("center_field must be boolean or a list of scalar features")
        modes = options.get("modes", 6)
        if not (
            type(modes) is int
            and modes > 0
            or isinstance(modes, list)
            and len(modes) == ndim
            and all(type(m) is int and m > 0 for m in modes)
        ):
            raise ValueError(f"modes needs a positive integer or positive integers in {axes} order")
        p = options.get("padding", 0)
        if type(p) is not int or p < 0:
            raise ValueError("padding must be a nonnegative integer")
        # Explicit faces already require uniform cells and centered samples.
        if "x_edges" not in spec["grid"]:
            for key in axes:
                spacing = torch.tensor(spec["grid"][key], dtype=torch.float64).diff()
                if not torch.allclose(spacing, spacing[0].expand_as(spacing), atol=0):
                    raise ValueError(f"{kind.upper()} requires a uniform grid")
    elif family == "pod":
        validate_pod(options, spec)
    if type(options.get("compact", False)) is not bool:
        raise ValueError("compact must be boolean")
    bases = ("variance", "response", "interaction")
    if "input_basis" in options and (
        "input_rank" not in options or options["input_basis"] not in bases
    ):
        raise ValueError(f"input_basis requires input_rank and must be one of {bases}")
    if options.get("compact") and "input_rank" in options:
        raise ValueError("compact input cannot project maps")
    if family == "conditioned" or isinstance(options.get("center_field"), list):
        names = options.get("condition") if family == "conditioned" else options["center_field"]
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("conditioning needs a nonempty list of distinct feature names")
        if set(names) - set(options["features"]):
            raise ValueError("condition must be among selected features")
    if type(options.get("weighted", False)) is not bool:
        raise ValueError("weighted must be a boolean")
    for k in ("width", "rank", "input_rank"):
        if type(options.get(k, 1)) is not int or options.get(k, 1) <= 0:
            raise ValueError(f"{k}: positive integer required")


def _scalar_names(signature):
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
        scalar = _scalar_names(signature)
        return [k for k in names if k in scalar]
    return signature["conditions"] if external else None


def check_query(options, sample, scalars):
    if sample.query_grid is None:
        return
    family = _family(options)
    if family == "local" and "input_rank" not in options:
        return
    # A fixed encoder grid is fine if it is independent of the requested grid.
    if family == "points" and "volume_grid" not in options and scalars is not None:
        if set(options["features"]) <= set(scalars) | sample.map_axes.keys():
            return
    raise ValueError(f"{sample.id}: use unprojected unet or grid-independent coordinate inputs for a case grid")


def _condition_names(options, form):
    """The same columns must be spatially constant during fitting and prediction."""
    if form == "vector" or options.get("compact"):
        return options["features"]
    trend = options.get("center_field")
    return trend if isinstance(trend, list) else options.get("condition", ())


def _check_constant(sample, names):
    for k in names:
        v = sample.raw[k]
        if not torch.equal(v, v[(slice(None),) + (slice(0, 1),) * (v.ndim - 1)].expand_as(v)):
            raise ValueError(f"{sample.id}: {k} must be spatially constant")


def prepare_options(options, data, spec, *, validation):
    """Resolve how to fit a candidate independently of its input layout."""
    sample = data["train"][0][0]
    features = options["features"]
    validate(options, spec, sample.map_axes, validation=validation)
    family = _family(options)
    method = "field"
    if options.get("input_basis", "variance") != "variance":
        if sample.signature["timed"] or any(y.keys() != spec["targets"].keys() for _, y in data["train"]):
            raise ValueError("response projection needs steady cases with each training target")
        if any(s.query_grid is not None for s, _ in data["train"]):
            raise ValueError("response projection needs a common training target grid")
    if options.get("input_basis") == "interaction":
        options["interacting"] = [j for j, k in enumerate(features) if k in sample.signature["conditions"]]
        if not options["interacting"] or "linear_axis" in options or options.get("feature_weights"):
            raise ValueError("interaction requires scalar conditions and no linear_axis or feature_weights")
    if family == "pod":
        method = prepare_pod(options, data, spec)
    elif family == "rbf":
        prepare_rbf(options, data, spec)
        method = "direct"
    elif family == "cell":
        prepare_cell(options, data, spec)
    form = input_form(options, method)
    if "input_rank" in options and form != "fixed":
        # Dense encoders replace spatial inputs. Grid encoders also keep a
        # local path, so invariant maps need not enter their global code.
        scalar = _scalar_names(sample.signature)
        names = [k for k in features if k not in scalar]
        if form == "grid":
            names = [k for k in names if any(
                not torch.equal(s.raw[k], sample.raw[k][:1].expand_as(s.raw[k])) for s, _ in data["train"]
            )]
        options["projected"] = names
        if not options["projected"]:
            raise ValueError("input_rank requires a varying input map")
    trend = options.get("center_field")
    if trend:
        for key in spec["targets"]:
            if not any(key in y and torch.isfinite(y[key]).any() for _, y in data["train"]):
                raise ValueError(f"{key}: center_field needs grid observations")
    if form == "history" and (
        not sample.signature["timed"] or not any(len(s.t) > 1 for s, _ in data["train"])
    ):
        raise ValueError(f"{options['kind']} requires at least one multi-frame training trajectory")
    if form == "dense" and "projected" not in options:
        scalar = _scalar_names(sample.signature)
        options["scalar_inputs"] = [k for k in features if k in scalar]
    scalars = scalar_inputs(options, form, sample.signature, len(sample.axes), sample.map_axes)
    constant = _condition_names(options, form)
    for pairs in data.values():
        for s, _ in pairs:
            _check_constant(s, constant)
            check_query(options, s, scalars)
    return method


class FullGrid(nn.Module):
    def __init__(self, inputs, k, spatial, width, rank):
        super().__init__()
        self.shape = (k, *spatial)
        d = math.prod(self.shape)
        self.fit = nn.Sequential(
            nn.Flatten(),
            nn.Linear(inputs, width),
            nn.Tanh(),
            nn.Linear(width, rank or d),
        )
        self.register_buffer("basis", torch.zeros(rank, d))
        self.register_buffer("center", torch.zeros(d))

    def forward(self, z):
        result = self.fit(z)
        if len(self.basis):
            result = self.center + result @ self.basis
        return result.reshape(-1, *self.shape)


class Coordinate(nn.Module):
    def __init__(self, inputs, k, ndim, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Flatten(), nn.Linear(inputs, width), nn.Tanh())
        self.decode = nn.Sequential(
            nn.Linear(width + ndim + 1, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, k),
        )

    def forward(self, z, points):
        condition = self.encode(z).reshape(len(z), *(1,) * (points.ndim - 2), -1).expand(*points.shape[:-1], -1)
        return self.decode(torch.cat([condition, points], dim=-1)).movedim(-1, 1)


_CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)


def _pool(z):
    pool = (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d)[z.ndim - 3]
    return pool(z, 2, ceil_mode=True)


def _resize(z, size, *, antialias=False):
    if antialias and len(size) != 2:
        # PyTorch's antialiased linear kernel is 2D. Apply it separably
        # to rows along each spatial axis, leaving batch and channels intact.
        for i, n in enumerate(reversed(size), 1):
            rows = z.movedim(-i, -1)
            if rows.size(-1) != n:
                flat = rows.reshape(-1, 1, 1, rows.size(-1))
                small = F.interpolate(flat, size=(1, n), mode="bilinear", align_corners=False, antialias=True)
                z = small.reshape(*rows.shape[:-1], n).movedim(-1, -i)
        return z
    mode = ("linear", "bilinear", "trilinear")[len(size) - 1]
    return F.interpolate(z, size=size, mode=mode, align_corners=False, antialias=antialias)


class UNet(nn.Module):
    def __init__(self, c, k, width, ndim):
        super().__init__()

        conv = _CONV[ndim - 1]

        def block(i):
            return nn.Sequential(
                conv(i, width, 3, padding=1),
                nn.GELU(),
                conv(width, width, 3, padding=1),
                nn.GELU(),
            )

        self.local = block(c)
        self.coarse = block(width)
        self.out = nn.Sequential(block(width * 2), conv(width, k, 1))

    def forward(self, z):
        fine = self.local(z)
        low = self.coarse(_pool(fine))
        up = _resize(low, fine.shape[2:])
        return self.out(torch.cat([fine, up], dim=1))


class FourierLayer(nn.Module):
    def __init__(self, width, modes, shape):
        super().__init__()
        # rfftn stores only nonnegative x frequencies. On each other axis
        # retain [0, m) and [-m, 0) in disjoint blocks, even at Nyquist.
        signed = [min(m, n // 2) for m, n in zip(modes[:-1], shape[:-1])]
        mx = min(modes[-1], shape[-1] // 2 + 1)
        blocks = product(*[(slice(0, m), slice(-m, None)) for m in signed])
        self.regions = [(Ellipsis, *axes, slice(0, mx)) for axes in blocks]
        self.weights = nn.Parameter(torch.randn(len(self.regions), width, width, *signed, mx, 2) / width)
        self.skip = _CONV[len(shape) - 1](width, width, 1)

    def forward(self, z):
        spectrum = torch.fft.rfftn(z, dim=tuple(range(2, z.ndim)))
        out = torch.zeros_like(spectrum)
        for region, weight in zip(self.regions, torch.view_as_complex(self.weights)):
            out[region] = torch.einsum("bi...,io...->bo...", spectrum[region], weight)
        return F.gelu(self.skip(z) + torch.fft.irfftn(out, s=z.shape[2:]))


class FiLMUNet(nn.Module):
    """Spatial encoding plus feature-wise affine conditioning at two resolutions."""

    def __init__(self, c, k, width, indices, ndim):
        super().__init__()
        conv = _CONV[ndim - 1]
        self.indices = indices
        self.spatial = [i for i in range(c) if i not in indices]
        self.project = conv(len(self.spatial), width, 1)
        self.modulate = nn.Sequential(
            nn.Linear(len(indices), width), nn.SiLU(), nn.Linear(width, 4 * width)
        )
        self.local = conv(width, width, 3, padding=1)
        self.coarse = conv(width, width, 3, padding=1)
        self.out = nn.Sequential(
            conv(2 * width, width, 3, padding=1), nn.GELU(), conv(width, k, 1)
        )

    def forward(self, z):
        factors = self.modulate(z.flatten(2)[:, self.indices, 0])
        a, b, c, d = factors.reshape(*factors.shape, *(1,) * (z.ndim - 2)).chunk(4, dim=1)
        x = self.project(z[:, self.spatial])
        fine = x + F.gelu((1 + a) * self.local(x) + b)
        low = _pool(fine)
        low = low + F.gelu((1 + c) * self.coarse(low) + d)
        up = _resize(low, fine.shape[2:])
        return self.out(torch.cat((fine, up), dim=1))


class GridGRU(nn.Module):
    """Reset at each trajectory. Recur in time, sharing weights across grid locations."""

    def __init__(self, c, k, width, ndim):
        super().__init__()
        conv = _CONV[ndim - 1]
        self.encode = conv(c, width, 3, padding=1)
        self.gru = nn.GRU(width + 1, width)
        self.decode = conv(width, k, 3, padding=1)

    def forward(self, z, tau):
        x = F.gelu(self.encode(z)).movedim(1, -1)
        seq = x.flatten(1, -2)
        dt = tau.diff(prepend=tau[:1])[:, None, None].expand(-1, seq.size(1), 1)
        states, _ = self.gru(torch.cat((seq, dt), dim=2))
        return self.decode(states.reshape(x.shape).movedim(-1, 1))


class ConvRNN(nn.Module):
    """Causal grid state. Each update carries past inputs one cell farther per axis."""

    def __init__(self, c, k, width, ndim):
        super().__init__()
        conv = _CONV[ndim - 1]
        self.drive = conv(c + 1, width, 1)
        self.recurrent = conv(width, width, 3, padding=1, bias=False)
        self.decode = conv(width, k, 3, padding=1)

    def forward(self, z, tau):
        dt = tau.diff(prepend=tau[:1]).view(-1, 1, *([1] * (z.ndim - 2)))
        drive = self.drive(torch.cat((z, dt.expand_as(z[:, :1])), 1))
        state = torch.zeros_like(drive[:1])
        outputs = []
        for frame in drive.split(1):
            state = F.gelu(frame + self.recurrent(state))
            outputs.append(self.decode(state))
        return torch.cat(outputs)


class UNO(nn.Module):
    """Two-resolution neural operator with a fine-scale skip path."""

    def __init__(self, c, k, width, shape, layer):
        super().__init__()
        conv = _CONV[len(shape) - 1]
        self.size = tuple(max(2, (n + 1) // 2) for n in shape)
        self.project = conv(c, width, 1)
        self.fine = layer(shape)
        self.low = layer(self.size)
        self.fusion = nn.Sequential(
            conv(2 * width, width, 1),
            layer(shape),
            conv(width, k, 1),
        )

    def forward(self, z):
        fine = self.fine(self.project(z))
        low = _resize(fine, self.size, antialias=True)
        up = _resize(self.low(low), z.shape[2:])
        return self.fusion(torch.cat((fine, up), dim=1))


def _operator_grid(z, options):
    if "latent_grid" in options:
        return _resize(z, options["latent_grid"], antialias=True)
    return z


def _map_size(axes, spatial):
    if axes is None:
        return math.prod(spatial)
    if "points" in axes:
        return len(axes["points"])
    return math.prod(map(len, axes.values()))


def _columns(sample, stats, options, order, scalars=()):
    keys = input_names(sample)
    return [
        standardized_channel(sample, stats, options, i, keys[i],
                             vector=i >= len(sample.names) or keys[i] in scalars)
        for i in order
    ]


def _flat_columns(columns):
    return torch.cat([v.flatten(1) for v in columns], 1)


def _map_projection(options, spec, training, stats, indices, pixels):
    maps = measure = None
    if training is not None:
        first = training[0][0]
        blocks = []
        for sample, _ in training:
            columns = _columns(sample, stats, options, indices)
            # Collapse broadcast time before stacking, flattening or resampling.
            # A single time-varying channel needs the full joint trajectory.
            if len(sample.t) > 1 and all(v.stride(0) == 0 for v in columns):
                columns = [v[:1] for v in columns]
            if "latent_grid" in options:
                blocks.append(_operator_grid(torch.stack(columns, 1), options).flatten(1))
            else:
                blocks.append(_flat_columns(columns))
        counts = [len(block) for block in blocks]
        maps = torch.cat(blocks)
        del blocks
        if "latent_grid" in options:
            # Uniform latent cells have equal volume except along a radius.
            nx = options["latent_grid"][-1]
            wx = maps.new_ones(nx)
            if spec.get("measure") == "axisymmetric":
                edges = spec["grid"]["x_edges"]
                faces = torch.linspace(edges[0], edges[-1], nx + 1, dtype=maps.dtype)
                wx = faces[1:] + faces[:-1]
            space = wx.repeat(pixels // nx)
            space /= space.sum()
        else:
            weights = [tensor_weights(*input_measure(first, spec, k)).flatten()
                       for k in options["projected"]]
            space = torch.cat([w / w.sum() for w in weights]) / len(weights)
        measure = space, counts
    weighted = options.get("loss_measure") != "points"
    return map_modes(maps, training, options, spec, stats, pixels, weighted=weighted, measure=measure)


def build(options, shape, *, spec, signature, layouts, training=None, stats=None, method=None):
    """Restoration uses saved construction options and weights without training fields."""
    spec = dict(spec, targets=output_units(spec, options, fitting=training is not None))
    family = _family(options)
    if training is None:  # Fitting already checked user options in prepare_options.
        # Only saved POD decoders need the fitted support to distinguish their input.
        if family == "pod" and "spatial" in options:
            method = "coefficients"
        options = restoration_options(options, method)
        validate(options, spec, layouts, built=True)
    c, k, *spatial = shape
    ndim = len(spatial)
    width = options.get("width", 24)
    kind = options["kind"]
    form = input_form(options, method)
    scalar_names = scalar_inputs(options, form, signature, ndim, layouts)
    inputs = c if form == "vector" else c * math.prod(spatial)
    order = range(c)
    if "projected" in options:
        indices = [options["features"].index(k) for k in options["projected"]]
        size = options.get("latent_grid", spatial)
        pixels = sum(_map_size(layouts.get(k), size) for k in options["projected"])
        mean, map_basis, coupling = _map_projection(options, spec, training, stats, indices, pixels)
        if scalar_names is not None:
            scalars = [i for i in range(c) if i not in indices]
            order = scalars + indices
            inputs = len(scalars) + options["input_rank"]
        else:
            c += options["input_rank"]
    elif scalar_names is not None:
        inputs = c + sum(_map_size(layouts.get(k), spatial) - 1 for k in options["features"]
                         if k not in scalar_names)
    center = options.get("center_field")
    if center:
        reference = fit_reference(options, spec, shape[1:], training, stats)
    if kind == "pod" and method == "coefficients":
        model = build_branch(options, shape, spec, training, stats)
    elif kind in {"mlp", "vector", "pod"}:
        rank = options.get("rank", 0)
        fitting_basis = family == "pod" and training is not None
        if fitting_basis:
            field_center, basis = field_basis(training, spec, stats, options.get("weighted", False), rank)
            rank = options["rank"] = len(basis)
        model = FullGrid(inputs, k, spatial, width, rank)
        if fitting_basis:
            model.center = field_center
            model.basis = basis
    elif kind == "rbf":
        model = RBF(options, shape, spec)
    elif kind == "coordinate":
        model = Coordinate(inputs, k, 3 if "volume_grid" in options else ndim, width)
    elif kind == "unet":
        model = UNet(c + ndim, k, width, ndim)
    elif kind == "cell_cnn":
        model = CellCNN(c + 2, k, width, options, spec, stats)
    elif kind == "film_unet":
        controls = [options["features"].index(name) for name in options["condition"]]
        model = FiLMUNet(c + ndim, k, width, controls, ndim)
    elif kind == "gru":
        model = GridGRU(c + ndim, k, width, ndim)
    elif kind == "conv_rnn":
        model = ConvRNN(c + ndim, k, width, ndim)
    elif family == "fourier":
        conv = _CONV[ndim - 1]
        pad = options.get("padding", 0)
        modes = options.get("modes", 6)
        if isinstance(modes, int):
            modes = [modes] * ndim
        dims = list(options.get("latent_grid", spatial))
        if options.get("even_x"):
            dims[-1] *= 2
        size = tuple(n + 2 * pad for n in dims)

        def layer(resolution):
            return FourierLayer(width, modes, resolution)

        if kind == "fno":
            model = nn.Sequential(
                conv(c + ndim, width, 1), layer(size), layer(size), conv(width, k, 1),
            )
        elif kind == "uno":
            model = UNO(c + ndim, k, width, size, layer)
        else:
            raise ValueError(f"unsupported Fourier model {kind!r}")
    else:
        raise ValueError(f"missing predictor construction for {kind!r}")
    if "projected" in options:
        model.map_indices = indices
        if scalar_names is not None:
            model.scalar_count = len(scalars)
            model.controls = [scalars.index(i) for i in options.get("interacting", ())]
        model.register_buffer("map_mean", mean)
        model.register_buffer("projection", map_basis)
        model.register_buffer("coupling", coupling)
    model.output_units = spec["targets"]
    model.input_form = form
    model.scalar_inputs = scalar_names
    model.frame_order = order
    if "volume_grid" in options:
        model.volume_axes, model.surface_points = _volume_output(options, spec)
    model.options = options
    if "latent_grid" in options:
        model.output_size = tuple(spatial)
    model.condition_names = _condition_names(options, form)
    model = model.float() if options.get("precision") == "float32" else model.double()
    if center:
        for key, value in reference.items():
            model.register_buffer(key, value)
        if isinstance(center, list):
            model.controls = [options["features"].index(key) for key in center]
    return model


def _position(axis, values=None):
    if values is None:
        values = axis
    return 2 * (values - axis[0]) / (axis[-1] - axis[0]) - 1


def _resize_radius(source, actual):
    """Include both weight placement and reduction error, only during search."""
    # A floating-point cell centre can move a tap across the edge of the
    # kernel. Locate its support in integer half-cell units instead. Apply
    # the same triangular kernel to the signed and absolute contributions.
    ref = torch.stack((source, source.abs()))
    steps = 0
    for axis, m in enumerate(reversed(actual.shape[2:]), 1):
        n = ref.size(-axis)
        if n == m:
            continue
        taps = (2 * n + m - 1) // m
        center = (2 * torch.arange(m)[:, None] + 1) * n
        idx = (center - m - 2 * n) // (2 * m) + 1 + torch.arange(taps)
        weight = (2 * n - (center - (2 * idx + 1) * m).abs()).clamp_min(0)
        weight[(idx < 0) | (idx >= n)] = 0
        weight = weight.to(ref)
        weight /= weight.sum(-1, keepdim=True)
        rows = ref.movedim(-axis, -1)
        ref = (rows[..., idx.clamp(0, n - 1)] * weight).sum(-1).movedim(-1, -axis)
        steps += taps + 1
    # The measured difference also covers casting to the predictor dtype.
    return (actual.to(source) - ref[0]).abs() + ref[1] * (steps * torch.finfo(source.dtype).eps)


def _grid_resolution(sample, source, grid):
    """Compare only the map channels replaced by a coarser input grid."""
    scalar = _scalar_names(sample.signature)
    maps = [i for i, name in enumerate(sample.names) if name not in scalar]
    if not maps:
        return None
    exact = [i for i in range(grid.size(1)) if i not in maps]
    values = grid[:, maps]
    width = _resize_radius(source[:, maps], values)
    return grid[:, exact], values.flatten(1), width.flatten(1)


def frame_inputs(model, sample, stats, *, derivatives=False, points=None, resolution=None):
    """Unbatched host data. Only independent frames may be stacked across cases."""
    _check_constant(sample, model.condition_names)
    form = model.input_form
    if model.scalar_inputs is not None:
        z = _flat_columns(_columns(sample, stats, model.options, model.frame_order, model.scalar_inputs))
    else:
        z = standardized(sample, stats, model.options, vector=form == "vector")
    if form in {"vector", "dense"}:
        return (z,), None
    if form in {"grid", "history"}:
        # Spatial axes are shared by all frames. Broadcast directly into the
        # final channels, without materializing a space-time grid per axis.
        positions = [_position(x) for x in sample.axes.values()]
        grid = torch.meshgrid(*reversed(positions), indexing="ij")
        z = torch.cat([z, *(x.expand_as(z[:, :1]) for x in reversed(grid))], dim=1)
        if form == "history":
            # The normalized clock is already a spatially constant input.
            tau = z[:, input_names(sample).index("t")].flatten(1)[:, 0]
            return (z, tau), None
        grid = _operator_grid(z, model.options)
        if resolution is not None and grid.shape != z.shape:
            grid = grid.to(next(model.parameters()))
            # Extra coefficients derived from this grid carry no independent input.
            parts = _grid_resolution(sample, z, grid)
            if parts is not None:
                resolution.append(parts)
        return (grid,), None

    axes = getattr(model, "volume_axes", sample.axes)
    # Differentiate on the equation clock, even if only the requested
    # coordinates are passed through the pointwise decoder.
    support = sample.physics_sample if derivatives else None
    if points is None:
        t, *space = torch.meshgrid((support or sample).t, *reversed(axes.values()), indexing="ij")
        xyz = dict(zip(axes, reversed(space)))
    else:
        q = point_layout({"points": points})["points"]
        if q.shape[1] != len(axes):
            raise ValueError("specify physical positions [N, d] in m")
        t = sample.t[:, None].expand(-1, len(q))
        xyz = {}
        for (k, axis), v in zip(axes.items(), q.unbind(1)):
            bracket(axis, v)
            xyz[k] = v.expand_as(t)
    coords = None
    if derivatives:
        coords = {k: v.clone().requires_grad_() for k, v in {**xyz, "t": t}.items()}
        xyz = coords if support is None else {k: v[support.requested] for k, v in coords.items()}
        t = xyz["t"]
    position = [_position(axis, xyz[k]) for k, axis in axes.items()]
    if sample.signature["timed"]:
        i = input_names(sample).index("t")
        tau = (t - stats["in_mean"][i]) / stats["in_std"][i]
    else:
        tau = t * 0
    return (z, torch.stack([*position, tau], dim=-1)), coords


def _project_maps(model, x, resolution):
    if model.scalar_inputs is not None:
        direct, maps = x[:, :model.scalar_count], x[:, model.scalar_count:]
        controls = direct[:, model.controls] if model.coupling is not None else None
        code = project_maps(model, maps, controls, resolution, direct=direct)
        return torch.cat((direct, code), 1)
    controls = x[:, model.options["interacting"]].flatten(2)[..., 0] if model.coupling is not None else None
    code = project_maps(model, x[:, model.map_indices].flatten(1), controls)
    return torch.cat((x, code.view(*code.shape, *(1,) * (x.ndim - 2)).expand(-1, -1, *x.shape[2:])), 1)


def prepare_frames(model, inputs, resolution=None):
    """Apply the predictor's precision and fixed projection before comparison or execution."""
    param = next(model.parameters())
    args = tuple(x.to(param) for x in inputs)
    if hasattr(model, "map_indices"):
        args = (_project_maps(model, args[0], resolution), *args[1:])
    return args


def model_inputs(model, sample, stats, *, derivatives=False, points=None, resolution=None):
    if model.input_form == "fixed":
        if resolution is not None and hasattr(model, "projection"):
            return (model.encode(sample, stats, resolution),), None
        return (model.encode(sample, stats),), None
    inputs, coords = frame_inputs(model, sample, stats, derivatives=derivatives, points=points,
                                  resolution=resolution)
    return prepare_frames(model, inputs, resolution), coords


def _fourier_output(model, z):
    even = model.options.get("even_x")
    if even:
        z = torch.cat((z, z.flip(-1)), dim=-1)
    if p := model.options.get("padding", 0):
        ndim = z.ndim - 2
        z = model(F.pad(z, (p, p) * ndim))[(Ellipsis,) + (slice(p, -p),) * ndim]
    else:
        z = model(z)
    if even:
        # Complex Fourier weights need not preserve parity. Project back
        # to the even subspace before returning the original half-domain.
        left, right = z.chunk(2, dim=-1)
        z = (left + right.flip(-1)) * .5
    if "latent_grid" in model.options:
        z = _resize(z, model.output_size)
    return z


def forward_frames(model, args):
    if _family(model.options) == "fourier":
        z = _fourier_output(model, args[0])
    else:
        z = model(*args)
    if hasattr(model, "trend"):
        amplitude = args[0].flatten(2)[:, model.controls, 0].to(model.trend) @ model.trend.T
        z = (z + amplitude.reshape(*amplitude.shape, *(1,) * (z.ndim - 2))) * model.response
    return z + model.reference if hasattr(model, "reference") else z


def network_fields(model, args, stats, *, volume=False):
    native = fit_fields(forward_frames(model, args).to(stats["scale"]), stats)
    fields = physical_fields(native, model.output_units, stats, model.options)
    if hasattr(model, "volume_axes") and not volume:
        # A cut of log(T) is not log of the cut. Supervise the physical trace only.
        fields = {k: interpolate(v, model.volume_axes, model.surface_points)[0] for k, v in fields.items()}
        native = torch.stack(list(fields.values()), dim=1)
    return native, fields


def predict_fields(model, args, stats, *, volume=False):
    """Decode only physical quantities, including direct and reduced coefficient fits."""
    if model.input_form == "fixed":
        return model.fields(*args, stats)
    _, fields = network_fields(model, args, stats, volume=volume)
    return fields
