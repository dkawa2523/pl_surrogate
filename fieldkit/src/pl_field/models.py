"""Fixed-grid predictors and the data each architecture requires."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .cell import CellCNN, validate_cell
from .data import check_keys
from .grid import space_weights, widths
from .pod import PODBranch, map_modes, prepare_branch, project_maps
from .rbf import RBF, prepare_rbf, validate_rbf
from .transforms import (fit_fields, input_names, normalize_fields, physical_fields, standardized,
                         standardized_channel)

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


def check_physics(kind, terms):
    if kind != "coordinate" and any(t.get("method") == "autograd" for t in terms):
        raise ValueError("autograd terms need a coordinate model")


def validate(options, spec, *, built=False):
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
    logs = options.get("log_features", [])
    if not isinstance(logs, list) or not all(k in options["features"] for k in logs):
        raise ValueError("log_features must list selected features")
    transformed = set()
    for key in ("log_targets", "asinh_targets"):
        names = options.get(key, [])
        if not isinstance(names, list) or not all(
            isinstance(k, str) and k in spec["targets"] for k in names
        ):
            raise ValueError(f"{key} must list known targets")
        if transformed.intersection(names):
            raise ValueError("choose one transform per target")
        transformed.update(names)
    if transformed.intersection(options.get("loss_scales", {})):
        raise ValueError("transformed targets use fitted scales, omit their loss_scales")
    if options.get("loss_measure", "physical") not in ("physical", "points"):
        raise ValueError("loss_measure must be physical or points")
    if kind == "rbf":
        keys = {
            "kind", "features", "length_scale", "ridge", "log_features", "log_targets",
            "physics_weights", "matrix_shape", "spatial",
        }
        validate_rbf(options, spec)
    elif kind == "cell_cnn":
        keys.update({"positive", "inventory", "pair_scale", "unscaled"})
        validate_cell(options, spec)
        if options.get("inventory") and options.get("loss_measure") == "points":
            raise ValueError("inventory needs the physical spatial measure")
        if transformed.intersection(options.get("positive", []) + options.get("inventory", [])):
            raise ValueError("positive and inventory heads already parameterize physical values")
    elif kind in {"fno", "uno"}:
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
        if "profile_step" in options:
            step = options["profile_step"]
            check_keys(step, {"field", "axis", "side", "position_term"}, "profile_step")
            if step.get("position_term", "difference") not in ("difference", "deviation"):
                raise ValueError("profile_step position_term must be difference or deviation")
            if (step.get("field") not in list(spec["targets"]) or step.get("axis") not in ("x", "y")
                    or step.get("side") not in ("low", "high") or "linear_axis" not in options):
                raise ValueError("profile_step needs a field, axis x/y, side low/high and a linear_axis")
            if options.get("variable_projection"):
                raise ValueError("profile_step uses joint gradient training")
        if type(options.get("variable_projection", False)) is not bool:
            raise ValueError("variable_projection must be boolean")
        if options.get("variable_projection") and "ridge" not in options:
            raise ValueError("variable_projection needs a positive ridge")
        if built:
            keys.update({"active", "levels", "spatial"})
        weights = options.get("feature_weights", {})
        check_keys(weights, options["features"], "feature_weights")
        if not all(type(v) in (int, float) and math.isfinite(v) and v > 0
                   for v in [*weights.values(), options.get("ridge", 1)]):
            raise ValueError("POD ridge and feature_weights must be positive")
        if "linear_axis" in options and not isinstance(options["linear_axis"], str):
            raise ValueError("linear_axis must name a scalar condition")
        if type(options.get("weighted", False)) is not bool:
            raise ValueError("weighted must be a boolean")
    elif kind == "film_unet":
        keys.add("condition")
    if kind in {"mlp", "coordinate", "unet", "fno", "uno", "pod"}:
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
    check_physics(kind, spec["physics"])


def _check_constant(sample, names):
    for k in names:
        v = sample.raw[k]
        if not torch.equal(v, v[:, :1, :1].expand_as(v)):
            raise ValueError(f"{sample.id}: {k} must be spatially constant")


def prepare_options(options, data, spec):
    """Validate a candidate and determine its actual, restorable construction options."""
    sample = data["train"][0][0]
    options = {**options, "features": sample.names}
    validate(options, spec)
    kind = options["kind"]
    for k in options.get("log_features", []):
        for s, _ in data["val"]:
            if (s.raw[k] <= 0).any():
                raise ValueError(f"{s.id}: log feature {k} must be positive")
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
        if kind in {"mlp", "coordinate"}:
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
    elif kind == "pod" and any(
        k in options for k in ("input_rank", "linear_axis", "ridge", "feature_weights")
    ):
        prepare_branch(options, data, spec)
    elif kind == "pod":
        frames = 0
        for s, y in data["train"]:
            if y.keys() != spec["targets"].keys() or not all(
                torch.isfinite(v).all() for v in y.values()
            ):
                raise ValueError("POD requires complete training fields")
            frames += len(s.t)
        n = len(spec["targets"]) * sample.shape[1] * sample.shape[2]
        options["rank"] = min(options.get("rank", 16), frames, n)
    elif kind == "coordinate":
        # Repeating a scalar H*W times makes the first update depend on grid size.
        options.setdefault("compact", set(sample.names) <= set(sample.signature["conditions"]))
    elif kind == "rbf":
        prepare_rbf(options, data, spec)
    elif kind == "cell_cnn":
        names = options.get("inventory", [])
        if names and sample.signature["timed"]:
            raise ValueError("inventory requires steady fields")
        for s, truth in data["train"]:
            for k in set(names).union(options.get("positive", [])):
                if k not in truth:
                    if k in names:
                        raise ValueError(f"{s.id}: missing inventory target {k}")
                    continue
                valid = torch.isfinite(truth[k])
                if (truth[k][valid] <= 0).any():
                    raise ValueError(f"{s.id}: {k} must be positive")
                if k in names:
                    mask = spec.get("masks", {}).get(k)
                    complete = torch.equal(valid, s.raw[mask].bool()) if mask else valid.all()
                    if not complete or not valid.any():
                        raise ValueError(f"{s.id}: inventory needs complete {k} on nonempty support")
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


def _basis(training, spec, stats, weighted, rank):
    sample = training[0][0]
    targets = spec["targets"]
    fields = torch.cat([torch.stack([y[k] for k in targets], dim=1) for _, y in training])
    y = normalize_fields(fields, stats).flatten(1)
    # Center differences so identical snapshots give exactly zero variance.
    origin = y[0].clone()
    y.sub_(origin)
    if weighted:
        area = space_weights(spec, sample.x, sample.y)
        space = (area / area.sum()).reshape(-1).repeat(len(targets))
        intervals = [widths(s.t) for s, _ in training]
        time = torch.cat([v / v.sum() for v in intervals])
        center = (time @ y) / time.sum()
        data = (y - center) * time[:, None].sqrt() * space.sqrt()
    else:
        center = y.mean(0)
        data = y - center
    _, singular, vectors = torch.linalg.svd(data, full_matrices=False)
    # Null-space vectors are arbitrary, even for an unweighted basis.
    threshold = max(data.shape) * torch.finfo(data.dtype).eps * singular[0]
    rank = min(rank, int((singular > threshold).sum()))
    if rank == 0:
        raise ValueError("POD needs variation between training fields")
    return center + origin, vectors[:rank] / space.sqrt() if weighted else vectors[:rank]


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
            standardized_channel(s, stats, j, s.names[j], logs=options.get("log_features", ()))
            for j in indices
        ], 1), options).flatten(1) for s, _ in training])
    return indices, *map_modes(maps, training, options, spec, stats, pixels)


def build(options, shape, *, spec, training=None, stats=None):
    """Restoration uses saved construction options and weights without training fields."""
    if training is None:  # Fitting already checked user options in prepare_options.
        validate(options, spec, built=True)
    c, k, h, w = shape
    width = options.get("width", 24)
    kind = options["kind"]
    form = "grid"
    compressed = "projected" in options and kind in {"mlp", "coordinate"}
    if "projected" in options:
        indices, mean, basis, coupling = _map_projection(
            options, spec, training, stats, *options.get("latent_grid", (h, w))
        )
        if compressed:
            scalars = [i for i in range(c) if i not in indices]
            c = len(scalars) + options["input_rank"]
        else:
            c += options["input_rank"]
    if kind == "pod" and "spatial" in options:
        form = "reduced"
        model = PODBranch(options, shape, spec, training, stats)
    elif kind in {"mlp", "vector", "pod"}:
        form = "vector" if kind == "vector" else "dense"
        rank = options.get("rank", 0)
        fitting_basis = kind == "pod" and training is not None
        if fitting_basis:
            center, basis = _basis(training, spec, stats, options.get("weighted", False), rank)
            rank = options["rank"] = len(basis)
        model = FullGrid(c, k, h, w, width, rank, vector=form == "vector" or compressed)
        if fitting_basis:
            model.center = center
            model.basis = basis
    elif kind == "rbf":
        form = "kernel"
        model = RBF(options, shape, spec)
    elif kind == "coordinate":
        form = "points"
        if options.get("compact") or compressed:
            h = w = 1
        model = Coordinate(c, k, h, w, width)
    elif kind == "unet":
        model = UNet(c + 2, k, width)
    elif kind == "cell_cnn":
        model = CellCNN(c + 2, k, width, options, spec, stats)
    elif kind == "film_unet":
        indices = [options["features"].index(name) for name in options["condition"]]
        model = FiLMUNet(c + 2, k, width, indices)
    elif kind == "gru":
        form = "history"
        model = GridGRU(c + 2, k, width)
    elif kind in {"fno", "uno"}:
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
        model.register_buffer("projection", basis)
        model.register_buffer("coupling", coupling)
    model.input_form = form
    model.options = options
    if "latent_grid" in options:
        model.output_size = tuple(shape[-2:])
    center = options.get("center_field")
    if center:
        reference = torch.zeros(k, *shape[2:], dtype=torch.float64)
        if isinstance(center, list):
            model.controls = [options["features"].index(name) for name in center]
            response = torch.ones_like(reference)
            trend = reference.new_zeros(k, len(center))
        if training is not None:
            scale = stats.setdefault("fit_scale", stats["scale"].clone())
            if isinstance(center, list):
                controls = [torch.cat([
                    standardized_channel(s, stats, j, key, vector=True, logs=options.get("log_features", ()))
                    for j, key in zip(model.controls, center)
                ], 1).flatten(1) for s, _ in training]
            for i, name in enumerate(spec["targets"]):
                rows = [y[name] for _, y in training if name in y]
                if not rows:
                    raise ValueError(f"{name}: center_field needs observations")
                values = torch.cat(rows)
                mean = values.nanmean(0)
                if mean.isnan().all():
                    raise ValueError(f"{name}: center_field needs observations")
                deviation = (values - mean).square().nanmean().sqrt()
                if deviation > 1e-12 * scale[i]:
                    scale[i] = deviation
                reference[i] = torch.where(mean.isnan(), 0, (mean - stats["offset"][i]) / scale[i])
                if isinstance(center, list):
                    # Fit a scalar response to each frame's projection onto
                    # the spatial variation pattern. Keep the loss in the
                    # original channel scale; no division by small local SDs.
                    delta = (values - mean) / scale[i]
                    sd = delta.square().nanmean(0).sqrt()
                    response[i] = torch.where(sd > 1e-12, sd, 1.)
                    mass = (torch.isfinite(delta) * response[i].square()).sum((1, 2))
                    valid = mass > 0
                    amp = (delta * response[i]).nansum((1, 2))[valid] / mass[valid]
                    inputs = torch.cat([x for x, (_, y) in zip(controls, training) if name in y])
                    # Ignore directions the network input precision cannot resolve.
                    dtype = torch.float32 if options.get("precision") == "float32" else values.dtype
                    trend[i] = torch.linalg.pinv(inputs[valid], rtol=torch.finfo(dtype).eps**.5) @ amp
    model.log_features = options.get("log_features", ())
    model.margin = options.get("padding", 0)
    model.condition_names = (
        options["features"] if form == "vector" or options.get("compact") else options.get("condition", ())
    )
    model = model.float() if options.get("precision") == "float32" else model.double()
    if center:
        model.register_buffer("reference", reference)
        if isinstance(center, list):
            model.condition_names = center
            model.register_buffer("response", response)
            model.register_buffer("trend", trend)
    return model


def model_inputs(model, sample, stats, *, derivatives=False):
    """Prepare one trajectory. Only independent frames can be batched across cases."""
    _check_constant(sample, model.condition_names)
    form = model.input_form
    compact = form == "vector" or (form == "points" and bool(model.condition_names))
    z = standardized(sample, stats, vector=compact, logs=model.log_features)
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
    if isinstance(model, (PODBranch, RBF)):
        return model.encode(sample, stats)
    inputs, _ = model_inputs(model, sample, stats)
    x = inputs[0].to(next(model.parameters()))
    # Grid models retain x. Only dense encoders replace maps with their codes.
    return _project_maps(model, x) if hasattr(model, "scalar_indices") else x


def forward_frames(model, inputs):
    param = next(model.parameters())
    args = tuple(x.to(param) for x in inputs)
    if hasattr(model, "map_indices"):
        args = (_project_maps(model, args[0]), *args[1:])
    if model.options.get("even_x"):
        args = (torch.cat((args[0], args[0].flip(-1)), dim=-1),)
    if p := model.margin:
        z = model(F.pad(args[0], (p, p, p, p)))[:, :, p:-p, p:-p]
    else:
        z = model(*args)
    if model.options.get("even_x"):
        # Complex Fourier weights need not preserve parity. Project back
        # to the even subspace before returning the original half-domain.
        left, right = z.chunk(2, dim=-1)
        z = (left + right.flip(-1)) * .5
    if "latent_grid" in model.options:
        z = F.interpolate(z, size=model.output_size, mode="bilinear", align_corners=False)
    if hasattr(model, "trend"):
        amplitude = args[0][:, model.controls, 0, 0].to(model.trend) @ model.trend.T
        z = (z + amplitude[:, :, None, None]) * model.response
    return z + model.reference if hasattr(model, "reference") else z


def predict_fields(model, sample, targets, stats, *, derivatives=False):
    if isinstance(model, RBF):
        return model(sample, stats), None
    if isinstance(model, PODBranch):
        return model.fields(sample, stats), None
    _, pred, coords = network_fields(model, sample, targets, stats, derivatives=derivatives)
    return pred, coords


def network_fields(model, sample, targets, stats, *, derivatives):
    inputs, coords = model_inputs(model, sample, stats, derivatives=derivatives)
    native = fit_fields(forward_frames(model, inputs).to(stats["scale"]), stats)
    return native, physical_fields(native, targets, stats, model.options), coords
