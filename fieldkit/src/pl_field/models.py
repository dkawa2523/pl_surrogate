"""Fixed-grid predictors and the data each architecture requires."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import check_keys
from .grid import space_weights, widths
from .transforms import input_names, normalize_fields, physical_fields, standardized

MODELS = {
    "mlp": "Dense frame regression on a fixed grid. Small grids and table inputs.",
    "vector": "Scalar conditions and drive features directly to a fixed field.",
    "pod": "Training-only POD and coefficient regression. Optional physical quadrature.",
    "unet": "Two-resolution convolution and skip connection. Local spatial inputs.",
    "film_unet": "Residual U-Net conditioned by spatially constant feature channels.",
    "fno": "Fourier neural operator with pointwise path. Grid residuals (PINO).",
    "uno": "U-shaped operator with fine and coarse Fourier layers and a skip connection.",
    "coordinate": "Global input encoding + smooth pointwise decoder. PINN spatial derivatives.",
    "gru": "Convolution and causal GRU over the requested trajectory, reset per case.",
}


def check_physics(kind, terms):
    if kind != "coordinate" and any(t.get("method") == "autograd" for t in terms):
        raise ValueError("autograd terms need a coordinate model")


def validate(options, spec):
    """Also used on restoration; reject unsupported domains rather than resampling."""
    kind = options["kind"]
    if kind not in MODELS:
        raise ValueError(f"select model kind from {list(MODELS)}")
    keys = {
        "kind",
        "width",
        "features",
        "epochs",
        "lr",
        "loss",
        "every",
        "loss_scales",
        "physics_weights",
    }
    if kind in {"fno", "uno"}:
        keys.update({"modes", "padding"})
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
        for key in ("x", "y"):
            spacing = torch.tensor(spec["grid"][key], dtype=torch.float64).diff()
            if not torch.allclose(spacing, spacing[0].expand_as(spacing), atol=0):
                raise ValueError(f"{kind.upper()} requires a uniform grid")
    elif kind == "pod":
        keys.update({"rank", "weighted"})
        if type(options.get("weighted", False)) is not bool:
            raise ValueError("weighted must be a boolean")
    elif kind == "film_unet":
        keys.add("condition")
        names = options.get("condition")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names))
        ):
            raise ValueError("film_unet requires condition: list of distinct feature names")
        if set(names) - set(options["features"]):
            raise ValueError("condition must be among selected features")
    check_keys(options, keys, "model")
    for k in ("width", "rank"):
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
    if kind == "pod":
        frames = 0
        for s, y in data["train"]:
            if y.keys() != spec["targets"].keys() or not all(
                torch.isfinite(v).all() for v in y.values()
            ):
                raise ValueError("POD requires complete training fields")
            frames += len(s.t)
        n = len(spec["targets"]) * sample.shape[1] * sample.shape[2]
        options["rank"] = min(options.get("rank", 16), frames, n)
    elif kind in {"vector", "film_unet"}:
        for part in data.values():
            for s, _ in part:
                _check_constant(s, options.get("condition", s.names))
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
    if weighted:
        # A centered training matrix may have far fewer independent modes than rows.
        threshold = max(data.shape) * torch.finfo(data.dtype).eps * singular[0]
        rank = min(rank, int((singular > threshold).sum()))
        if rank == 0:
            raise ValueError("weighted POD needs variation between training fields")
        return center, vectors[:rank] / space.sqrt()
    return center, vectors[:rank]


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


def build(options, shape, *, spec, training=None, stats=None):
    """Only initial construction of a POD model uses training fields."""
    validate(options, spec)
    c, k, h, w = shape
    width = options.get("width", 24)
    kind = options["kind"]
    form = "grid"
    if kind in {"mlp", "vector", "pod"}:
        form = "vector" if kind == "vector" else "dense"
        rank = options.get("rank", 0)
        fitting_basis = kind == "pod" and training is not None
        if fitting_basis:
            center, basis = _basis(training, spec, stats, options.get("weighted", False), rank)
            rank = options["rank"] = len(basis)
        model = FullGrid(c, k, h, w, width, rank, vector=form == "vector")
        if fitting_basis:
            model.center = center
            model.basis = basis
    elif kind == "coordinate":
        form = "points"
        model = Coordinate(c, k, h, w, width)
    elif kind == "unet":
        model = UNet(c + 2, k, width)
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
    model.input_form = form
    model.margin = options.get("padding", 0)
    model.condition_names = (
        options["features"] if form == "vector" else options.get("condition", ())
    )
    return model.double()


def predict_fields(model, sample, targets, stats, *, derivatives=False):
    _check_constant(sample, model.condition_names)
    form = model.input_form
    z = standardized(sample, stats, vector=form == "vector")
    coords = None
    if form in {"vector", "dense"}:
        pred = model(z)
    else:
        t, y, x = torch.meshgrid(sample.t, sample.y, sample.x, indexing="ij")
        if derivatives:
            coords = {k: v.clone().requires_grad_() for k, v in zip("xyt", (x, y, t))}
            x, y, t = coords.values()
        a = 2 * (x - sample.x[0]) / (sample.x[-1] - sample.x[0]) - 1
        b = 2 * (y - sample.y[0]) / (sample.y[-1] - sample.y[0]) - 1
        tau = t * 0
        if sample.signature["timed"]:
            i = input_names(sample).index("t")
            tau = (t - stats["in_mean"][i]) / stats["in_std"][i]
        if form == "points":
            pred = model(z, torch.stack([a, b, tau], dim=-1))
        else:
            z = torch.cat([z, a[:, None], b[:, None]], dim=1)
            if form == "history":
                pred = model(z, tau[:, 0, 0])
            elif p := model.margin:
                pred = model(F.pad(z, (p, p, p, p)))[:, :, p:-p, p:-p]
            else:
                pred = model(z)
    return physical_fields(pred, targets, stats), coords
