"""Fixed-grid predictors and the data each architecture requires."""

import torch
from torch import nn
from torch.nn import functional as F

from .cell import CellCNN, prepare_cell, validate_cell
from .data import check_keys
from .losses import validate_teacher_loss
from .pod import build_branch, field_basis, prepare_pod, validate_pod
from .projection import map_modes, project_maps
from .rbf import RBF, prepare_rbf, validate_rbf
from .transforms import (fit_fields, fit_reference, input_names, physical_fields, standardized,
                         standardized_channel, validate_transforms)

MODELS = {
    "mlp": "Dense frame regression on a fixed grid. Small grids and table inputs.",
    "vector": "Scalar conditions and drive features directly to a fixed field.",
    "rbf": "Gaussian kernel ridge regression of steady conditions and input maps on fixed supports.",
    "pod": "Training-only POD and coefficient regression. Optional physical quadrature.",
    "unet": "Two-resolution convolution and skip connection. Local spatial inputs.",
    "cell_cnn": "Multiscale cell-centred CNN with optional positive integral and shape outputs.",
    "film_unet": "Residual U-Net conditioned by spatially constant feature channels.",
    "fno": "Fourier neural operator with pointwise path. Grid residuals (PINO).",
    "uno": "U-shaped operator with fine and coarse Fourier layers and a skip connection.",
    "coordinate": "Global input encoding + smooth pointwise decoder. PINN spatial derivatives.",
    "gru": "Convolution and causal GRU over the requested trajectory, reset per case.",
}


FOURIER = {"fno", "uno"}


def input_form(options):
    kind = options["kind"]
    if kind == "pod":
        return "reduced" if "spatial" in options else "dense"
    return {
        "mlp": "dense", "vector": "vector", "coordinate": "points", "gru": "history", "rbf": "kernel",
    }.get(kind, "grid")


def needs_coordinates(form, terms):
    required = any(t.get("method") == "autograd" for t in terms)
    if required and form != "points":
        raise ValueError("autograd terms need a coordinate model")
    return required


def validate(options, spec, *, built=False, validation=()):
    """Also used on restoration; reject unsupported domains rather than resampling."""
    kind = options["kind"]
    if kind not in MODELS:
        raise ValueError(f"select model kind from {list(MODELS)}")
    keys = {
        "kind",
        "width",
        "features",
        "log_features",
        "log_targets",
        "asinh_targets",
        "epochs",
        "lr",
        "loss",
        "loss_measure",
        "every",
        "loss_scales",
        "gradient_length",
        "physics_weights",
        "batch_size",
        "microbatch",
        "optimizer",
        "weight_decay",
        "schedule",
        "device",
        "precision",
    }
    validate_teacher_loss(options, spec["targets"])
    transformed = validate_transforms(options, spec["targets"], validation)
    if kind == "rbf":
        keys = {
            "kind", "features", "length_scale", "ridge", "log_features", "log_targets",
            "physics_weights", "matrix_shape", "spatial",
        }
        validate_rbf(options, spec)
    elif kind == "cell_cnn":
        keys.update({"positive", "inventory", "pair_scale", "unscaled"})
        validate_cell(options, spec, transformed)
    elif kind in FOURIER:
        keys.update({"modes", "padding", "center_field", "latent_grid", "even_x"})
        size = options.get("latent_grid")
        if "latent_grid" in options and not (
            isinstance(size, list) and len(size) == 2 and all(
                type(n) is int and 2 <= n <= len(spec["grid"][axis]) for n, axis in zip(size, "yx")
            )
        ):
            raise ValueError("latent_grid needs [height, width] within the original grid")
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
            and len(modes) == 2
            and all(type(m) is int and m > 0 for m in modes)
        ):
            raise ValueError("modes needs a positive integer or [y_modes, x_modes]")
        p = options.get("padding", 0)
        if type(p) is not int or p < 0:
            raise ValueError("padding must be a nonnegative integer")
        # Explicit faces already require uniform cells and centered samples.
        if "x_edges" not in spec["grid"]:
            for key in ("x", "y"):
                spacing = torch.tensor(spec["grid"][key], dtype=torch.float64).diff()
                if not torch.allclose(spacing, spacing[0].expand_as(spacing), atol=0):
                    raise ValueError(f"{kind.upper()} requires a uniform grid")
    elif kind == "coordinate":
        keys.add("compact")
        if type(options.get("compact", False)) is not bool:
            raise ValueError("compact must be boolean")
    elif kind == "pod":
        keys.update({"rank", "weighted", "linear_axis", "ridge", "feature_weights",
                     "variable_projection", "profile_step"})
        if built:
            keys.update({"active", "levels", "spatial"})
        validate_pod(options, spec)
    elif kind == "film_unet":
        keys.add("condition")
    if kind in {"mlp", "coordinate", "unet", "pod", *FOURIER}:
        keys.update({"input_rank", "input_basis"})
        if built and kind != "pod" and "input_rank" in options:
            keys.add("projected")
        if built and options.get("input_basis") == "interaction":
            keys.update({"map_rank", "interacting"})
        bases = ("variance", "response", "interaction")
        if "input_basis" in options and (
            "input_rank" not in options or options["input_basis"] not in bases
        ):
            raise ValueError(f"input_basis requires input_rank and must be one of {bases}")
        if options.get("compact") and "input_rank" in options:
            raise ValueError("compact input cannot project maps")
    if kind == "film_unet" or isinstance(options.get("center_field"), list):
        names = options.get("condition") if kind == "film_unet" else options["center_field"]
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("conditioning needs a nonempty list of distinct feature names")
        if set(names) - set(options["features"]):
            raise ValueError("condition must be among selected features")
    check_keys(options, keys, "model")
    for k in ("width", "rank", "input_rank"):
        if type(options.get(k, 1)) is not int or options.get(k, 1) <= 0:
            raise ValueError(f"{k}: positive integer required")
    needs_coordinates(input_form(options), spec["physics"])


def _check_constant(sample, names):
    for k in names:
        v = sample.raw[k]
        if not torch.equal(v, v[:, :1, :1].expand_as(v)):
            raise ValueError(f"{sample.id}: {k} must be spatially constant")


def prepare_options(options, data, spec):
    """Validate a candidate and determine its actual, restorable construction options."""
    sample = data["train"][0][0]
    options = {**options, "features": sample.names}
    validate(options, spec, validation=data["val"])
    kind = options["kind"]
    if options.get("input_basis", "variance") != "variance":
        if sample.signature["timed"] or any(y.keys() != spec["targets"].keys() for _, y in data["train"]):
            raise ValueError("response projection needs steady cases with each training target")
    if options.get("input_basis") == "interaction":
        options["interacting"] = [j for j, k in enumerate(sample.names) if k in sample.signature["conditions"]]
        if not options["interacting"] or "linear_axis" in options or options.get("feature_weights"):
            raise ValueError("interaction requires scalar conditions and no linear_axis or feature_weights")
    if kind != "pod" and "input_rank" in options:
        # Dense encoders replace spatial inputs. Grid encoders also keep a
        # local path, so invariant maps need not enter their global code.
        spatial = [k for k in sample.names if k not in sample.signature["conditions"]]
        if input_form(options) in {"dense", "points"}:
            options["projected"] = spatial
        else:
            # Preserve the original operator's map selection on existing configurations.
            include_geometry = kind == "unet" or "input_basis" in options
            options["projected"] = [
                k for k in spatial
                if (k in sample.signature["maps"] or include_geometry and k.startswith("geom_"))
                and any(not torch.equal(s.raw[k], sample.raw[k][:1].expand_as(s.raw[k]))
                        for s, _ in data["train"])
            ]
        if not options["projected"]:
            raise ValueError("input_rank requires a varying input map")
    elif kind == "pod":
        prepare_pod(options, data, spec)
    elif kind == "coordinate":
        # Repeating a scalar H*W times makes the first update depend on grid size.
        options.setdefault("compact", set(sample.names) <= set(sample.signature["conditions"]))
    elif kind == "rbf":
        prepare_rbf(options, data, spec)
    elif kind == "cell_cnn":
        prepare_cell(options, data, spec)
    trend = options.get("center_field")
    if kind in {"vector", "film_unet"} or options.get("compact") or isinstance(trend, list):
        for part in data.values():
            for s, _ in part:
                _check_constant(s, trend if isinstance(trend, list) else options.get("condition", s.names))
    elif kind == "gru" and (
        not sample.signature["timed"] or not any(len(s.t) > 1 for s, _ in data["train"])
    ):
        raise ValueError("gru requires at least one multi-frame training trajectory")
    return options


class FullGrid(nn.Module):
    def __init__(self, c, k, h, w, width, rank, vector=False):
        super().__init__()
        d = k * h * w
        self.shape = (k, h, w)
        self.fit = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c if vector else c * h * w, width),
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
    def __init__(self, c, k, h, w, width):
        super().__init__()
        self.encode = nn.Sequential(nn.Flatten(), nn.Linear(c * h * w, width), nn.Tanh())
        self.decode = nn.Sequential(
            nn.Linear(width + 3, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, k),
        )

    def forward(self, z, points):
        condition = self.encode(z)[:, None, None, :].expand(*points.shape[:-1], -1)
        return self.decode(torch.cat([condition, points], dim=-1)).movedim(-1, 1)


class UNet(nn.Module):
    def __init__(self, c, k, width):
        super().__init__()

        def block(i):
            return nn.Sequential(
                nn.Conv2d(i, width, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(width, width, 3, padding=1),
                nn.GELU(),
            )

        self.local = block(c)
        self.coarse = block(width)
        self.out = nn.Sequential(block(width * 2), nn.Conv2d(width, k, 1))

    def forward(self, z):
        fine = self.local(z)
        low = self.coarse(F.avg_pool2d(fine, 2, ceil_mode=True))
        up = F.interpolate(low, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(torch.cat([fine, up], dim=1))


class FourierLayer(nn.Module):
    def __init__(self, width, m, n):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(2, width, width, m, n, 2) / width)
        self.skip = nn.Conv2d(width, width, 1)

    def forward(self, z):
        spectrum = torch.fft.rfft2(z)
        out = torch.zeros_like(spectrum)
        weights = torch.view_as_complex(self.weights)
        m, n = weights.shape[-2:]
        for a, sl in enumerate([slice(0, m), slice(-m, None)]):
            out[:, :, sl, :n] = torch.einsum("bihw,iohw->bohw", spectrum[:, :, sl, :n], weights[a])
        return F.gelu(self.skip(z) + torch.fft.irfft2(out, s=z.shape[-2:]))


class FiLMUNet(nn.Module):
    """Spatial encoding plus feature-wise affine conditioning at two resolutions."""

    def __init__(self, c, k, width, indices):
        super().__init__()
        self.indices = indices
        self.spatial = [i for i in range(c) if i not in indices]
        self.project = nn.Conv2d(len(self.spatial), width, 1)
        self.modulate = nn.Sequential(
            nn.Linear(len(indices), width), nn.SiLU(), nn.Linear(width, 4 * width)
        )
        self.local = nn.Conv2d(width, width, 3, padding=1)
        self.coarse = nn.Conv2d(width, width, 3, padding=1)
        self.out = nn.Sequential(
            nn.Conv2d(2 * width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, k, 1)
        )

    def forward(self, z):
        factors = self.modulate(z[:, self.indices, 0, 0])
        a, b, c, d = factors[:, :, None, None].chunk(4, dim=1)
        x = self.project(z[:, self.spatial])
        fine = x + F.gelu((1 + a) * self.local(x) + b)
        low = F.avg_pool2d(fine, 2, ceil_mode=True)
        low = low + F.gelu((1 + c) * self.coarse(low) + d)
        up = F.interpolate(low, size=fine.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(torch.cat((fine, up), dim=1))


class GridGRU(nn.Module):
    """Reset at each trajectory. Recur in time, sharing weights across grid locations."""

    def __init__(self, c, k, width):
        super().__init__()
        self.encode = nn.Conv2d(c, width, 3, padding=1)
        self.gru = nn.GRU(width + 1, width)
        self.decode = nn.Conv2d(width, k, 3, padding=1)

    def forward(self, z, tau):
        x = F.gelu(self.encode(z)).movedim(1, -1)
        seq = x.flatten(1, 2)
        dt = tau.diff(prepend=tau[:1])[:, None, None].expand(-1, seq.size(1), 1)
        states, _ = self.gru(torch.cat((seq, dt), dim=2))
        return self.decode(states.reshape(x.shape).movedim(-1, 1))


class UNO(nn.Module):
    """Two-resolution neural operator with a fine-scale skip path."""

    def __init__(self, c, k, width, height, length, layer):
        super().__init__()
        self.size = (max(2, (height + 1) // 2), max(2, (length + 1) // 2))
        self.project = nn.Conv2d(c, width, 1)
        self.fine = layer(height, length)
        self.low = layer(*self.size)
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * width, width, 1),
            layer(height, length),
            nn.Conv2d(width, k, 1),
        )

    def forward(self, z):
        fine = self.fine(self.project(z))
        low = F.interpolate(
            fine, size=self.size, mode="bilinear", antialias=True, align_corners=False
        )
        up = F.interpolate(self.low(low), size=z.shape[-2:], mode="bilinear", align_corners=False)
        return self.fusion(torch.cat((fine, up), dim=1))


def _operator_grid(z, options):
    if "latent_grid" in options:
        return F.interpolate(z, size=options["latent_grid"], mode="bilinear",
                             align_corners=False, antialias=True)
    return z


def _map_projection(options, spec, training, stats, h, w):
    indices = [options["features"].index(key) for key in options["projected"]]
    pixels = len(indices) * h * w
    maps = None
    if training is not None:
        maps = torch.cat([_operator_grid(torch.stack([
            standardized_channel(s, stats, options, j, s.names[j])
            for j in indices
        ], 1), options).flatten(1) for s, _ in training])
    weighted = options.get("loss_measure") != "points"
    return indices, *map_modes(maps, training, options, spec, stats, pixels, weighted=weighted)


def build(options, shape, *, spec, training=None, stats=None):
    """Restoration uses saved construction options and weights without training fields."""
    if training is None:  # Fitting already checked user options in prepare_options.
        validate(options, spec, built=True)
    c, k, h, w = shape
    width = options.get("width", 24)
    kind = options["kind"]
    form = input_form(options)
    compressed = "projected" in options and form in {"dense", "points"}
    if "projected" in options:
        indices, mean, map_basis, coupling = _map_projection(
            options, spec, training, stats, *options.get("latent_grid", (h, w))
        )
        if compressed:
            scalars = [i for i in range(c) if i not in indices]
            c = len(scalars) + options["input_rank"]
        else:
            c += options["input_rank"]
    center = options.get("center_field")
    if center:
        reference = fit_reference(options, spec["targets"], shape[1:], training, stats)
    if form == "reduced":
        model = build_branch(options, shape, spec, training, stats)
    elif kind in {"mlp", "vector", "pod"}:
        rank = options.get("rank", 0)
        fitting_basis = kind == "pod" and training is not None
        if fitting_basis:
            field_center, basis = field_basis(training, spec, stats, options.get("weighted", False), rank)
            rank = options["rank"] = len(basis)
        model = FullGrid(c, k, h, w, width, rank, vector=form == "vector" or compressed)
        if fitting_basis:
            model.center = field_center
            model.basis = basis
    elif kind == "rbf":
        model = RBF(options, shape, spec)
    elif kind == "coordinate":
        if options.get("compact") or compressed:
            h = w = 1
        model = Coordinate(c, k, h, w, width)
    elif kind == "unet":
        model = UNet(c + 2, k, width)
    elif kind == "cell_cnn":
        model = CellCNN(c + 2, k, width, options, spec, stats)
    elif kind == "film_unet":
        controls = [options["features"].index(name) for name in options["condition"]]
        model = FiLMUNet(c + 2, k, width, controls)
    elif kind == "gru":
        model = GridGRU(c + 2, k, width)
    elif kind in FOURIER:
        pad = options.get("padding", 0)
        modes = options.get("modes", 6)
        my, mx = modes if isinstance(modes, list) else (modes, modes)
        h, w = options.get("latent_grid", (h, w))
        if options.get("even_x"):
            w *= 2
        h, w = h + 2 * pad, w + 2 * pad

        def layer(height, length):
            return FourierLayer(width, min(height // 2, my), min(length // 2 + 1, mx))

        if kind == "fno":
            model = nn.Sequential(
                nn.Conv2d(c + 2, width, 1),
                layer(h, w),
                layer(h, w),
                nn.Conv2d(width, k, 1),
            )
        else:
            model = UNO(c + 2, k, width, h, w, layer)
    else:
        raise ValueError(kind)
    if "projected" in options:
        model.map_indices = indices
        if compressed:
            model.scalar_indices = scalars
        model.register_buffer("map_mean", mean)
        model.register_buffer("projection", map_basis)
        model.register_buffer("coupling", coupling)
    model.input_form = form
    model.options = options
    if "latent_grid" in options:
        model.output_size = tuple(shape[-2:])
    model.condition_names = (
        options["features"] if form == "vector" or options.get("compact") else options.get("condition", ())
    )
    model = model.float() if options.get("precision") == "float32" else model.double()
    if center:
        for key, value in reference.items():
            model.register_buffer(key, value)
        if isinstance(center, list):
            model.controls = [options["features"].index(key) for key in center]
            model.condition_names = center
    return model


def model_inputs(model, sample, stats, *, derivatives=False):
    """Prepare one trajectory. Only independent frames can be batched across cases."""
    _check_constant(sample, model.condition_names)
    form = model.input_form
    compact = form == "vector" or (form == "points" and bool(model.condition_names))
    z = standardized(sample, stats, model.options, vector=compact)
    if form in {"vector", "dense"}:
        return (z,), None
    t, y, x = torch.meshgrid(sample.t, sample.y, sample.x, indexing="ij")
    coords = None
    if derivatives:
        coords = {k: v.clone().requires_grad_() for k, v in zip("xyt", (x, y, t))}
        x, y, t = coords.values()
    a = 2 * (x - sample.x[0]) / (sample.x[-1] - sample.x[0]) - 1
    b = 2 * (y - sample.y[0]) / (sample.y[-1] - sample.y[0]) - 1
    if form in {"history", "points"}:
        tau = t * 0
        if sample.signature["timed"]:
            i = input_names(sample).index("t")
            tau = (t - stats["in_mean"][i]) / stats["in_std"][i]
        if form == "points":
            return (z, torch.stack([a, b, tau], dim=-1)), coords
    z = torch.cat([z, a[:, None], b[:, None]], dim=1)
    if model.options["kind"] in FOURIER:
        z = _operator_grid(z, model.options)
    return ((z, tau[:, 0, 0]) if form == "history" else (z,)), coords


def _project_maps(model, x):
    controls = x[:, model.options["interacting"], 0, 0] if model.coupling is not None else None
    code = project_maps(model, x[:, model.map_indices].flatten(1), controls)
    if hasattr(model, "scalar_indices"):
        return torch.cat((x[:, model.scalar_indices, 0, 0], code), 1)
    return torch.cat((x, code[:, :, None, None].expand(-1, -1, *x.shape[-2:])), 1)


def design_inputs(model, sample, stats):
    """Compare the inputs the predictor sees, including its working precision."""
    if model.input_form in {"reduced", "kernel"}:
        return model.encode(sample, stats)
    inputs, _ = model_inputs(model, sample, stats)
    x = inputs[0].to(next(model.parameters()))
    # Grid models retain x. Only dense encoders replace maps with their codes.
    return _project_maps(model, x) if hasattr(model, "scalar_indices") else x


def _fourier_output(model, z):
    even = model.options.get("even_x")
    if even:
        z = torch.cat((z, z.flip(-1)), dim=-1)
    if p := model.options.get("padding", 0):
        z = model(F.pad(z, (p, p, p, p)))[:, :, p:-p, p:-p]
    else:
        z = model(z)
    if even:
        # Complex Fourier weights need not preserve parity. Project back
        # to the even subspace before returning the original half-domain.
        left, right = z.chunk(2, dim=-1)
        z = (left + right.flip(-1)) * .5
    if "latent_grid" in model.options:
        z = F.interpolate(z, size=model.output_size, mode="bilinear", align_corners=False)
    return z


def forward_frames(model, inputs):
    param = next(model.parameters())
    args = tuple(x.to(param) for x in inputs)
    if hasattr(model, "map_indices"):
        args = (_project_maps(model, args[0]), *args[1:])
    if model.options["kind"] in FOURIER:
        z = _fourier_output(model, args[0])
    else:
        z = model(*args)
    if hasattr(model, "trend"):
        amplitude = args[0][:, model.controls, 0, 0].to(model.trend) @ model.trend.T
        z = (z + amplitude[:, :, None, None]) * model.response
    return z + model.reference if hasattr(model, "reference") else z


def predict_fields(model, sample, targets, stats, *, derivatives=False):
    if model.input_form == "kernel":
        return model(sample, stats), None
    if model.input_form == "reduced":
        return model.fields(sample, stats), None
    _, pred, coords = network_fields(model, sample, targets, stats, derivatives=derivatives)
    return pred, coords


def network_fields(model, sample, targets, stats, *, derivatives):
    inputs, coords = model_inputs(model, sample, stats, derivatives=derivatives)
    native = fit_fields(forward_frames(model, inputs).to(stats["scale"]), stats)
    return native, physical_fields(native, targets, stats, model.options), coords
