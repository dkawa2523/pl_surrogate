"""Conditional predictors. Each frame uses only its supplied causal features."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import check_keys

MODELS = {
    "mlp": "Dense frame regression on a fixed grid. Small grids and table inputs.",
    "pod": "Training-only spatial POD and learned coefficient regression. Dense truth.",
    "unet": "Two-resolution convolution and skip connection. Local spatial inputs.",
    "fno": "Fourier neural operator with pointwise path. Grid residuals (PINO).",
    "coordinate": "Global input encoding + smooth pointwise decoder. PINN spatial derivatives.",
}


def validate(options):
    check_keys(
        options,
        {"kind", "width", "epochs", "lr", "loss", "every"}
        | {"fno": {"modes"}, "pod": {"rank"}}.get(options["kind"], set()),
        "model",
    )
    if options["kind"] not in MODELS:
        raise ValueError(f"select model kind from {list(MODELS)}")
    for k in ["width", "epochs", "every", "rank", "modes"]:
        v = options.get(k, 1)
        if type(v) is not int or v <= 0:
            raise ValueError(f"{k}: positive integer required")
    if not 0 < float(options.get("lr", 0.003)) or options.get("loss", "mse") not in {
        "mae",
        "mse",
        "huber",
    }:
        raise ValueError("need lr>0, loss mse/mae/huber")


class FullGrid(nn.Module):
    def __init__(self, c, k, h, w, width, rank):
        super().__init__()
        d = k * h * w
        self.shape = (k, h, w)
        self.fit = nn.Sequential(
            nn.Flatten(), nn.Linear(c * h * w, width), nn.Tanh(), nn.Linear(width, rank or d)
        )
        self.register_buffer("basis", torch.zeros(rank, d))
        self.register_buffer("center", torch.zeros(d))

    def fit_basis(self, targets):
        data = targets.flatten(1)
        if not torch.isfinite(data).all():
            raise ValueError("POD requires observations for every target and training cell")
        self.center.copy_(data.mean(0))
        self.basis.copy_(
            torch.linalg.svd(data - self.center, full_matrices=False).Vh[: len(self.basis)]
        )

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


def build(options, shape):
    validate(options)
    c, k, h, w = shape
    width = options.get("width", 24)
    kind = options["kind"]
    if kind in {"pod", "mlp"}:
        return FullGrid(c, k, h, w, width, options.get("rank", 0)).double()
    if kind == "coordinate":
        return Coordinate(c, k, h, w, width).double()
    if kind == "unet":
        return UNet(c + 2, k, width).double()
    if kind == "fno":
        modes = options.get("modes", 6)
        m, n = min(h // 2, modes), min(w // 2 + 1, modes)
        return nn.Sequential(
            nn.Conv2d(c + 2, width, 1),
            FourierLayer(width, m, n),
            FourierLayer(width, m, n),
            nn.Conv2d(width, k, 1),
        ).double()
    raise ValueError(kind)


def raw_inputs(sample):
    z = sample.tensor()
    if sample.signature["timed"]:
        times = sample.t[:, None, None, None].expand(-1, 1, *sample.shape[1:])
        z = torch.cat([z, times], dim=1)
    return z


def _scale(v):
    std = v.std(unbiased=False)
    return std if std > 1e-12 * v.abs().max() else v.abs().max().clamp_min(1.0)


def statistics(training, targets, scales):
    """Training values only. Statistics weight samples, not loss measures."""
    inputs = torch.cat([raw_inputs(s) for s, _ in training]).transpose(0, 1).flatten(1)
    outputs = []
    for key in targets:
        vals = [truth[key][torch.isfinite(truth[key])] for _, truth in training if key in truth]
        if not vals or not sum(v.numel() for v in vals):
            if key not in scales:
                raise ValueError(f"{key}: unobserved, set physical_scales and train with physics")
            outputs.append(None)
        else:
            outputs.append(torch.cat(vals))
    return {
        "in_mean": inputs.mean(1),
        "in_std": torch.stack([_scale(v) for v in inputs]),
        "low": inputs.amin(1),
        "high": inputs.amax(1),
        "offset": torch.stack(
            [v.mean() if v is not None else inputs.new_zeros(()) for v in outputs]
        ),
        "scale": torch.stack(
            [
                inputs.new_tensor(scales[k]) if k in scales else _scale(v)
                for k, v in zip(targets, outputs)
            ]
        ),
    }


def range_flags(sample, stats):
    z = raw_inputs(sample).transpose(0, 1).flatten(1)
    keys = sample.names + (["t"] if sample.signature["timed"] else [])
    tol = stats["in_std"] * 1e-10
    bad = (z.amin(1) < stats["low"] - tol) | (z.amax(1) > stats["high"] + tol)
    return [k for k, b in zip(keys, bad) if b]


def predict_fields(model, sample, targets, stats, *, derivatives=False):
    z = (raw_inputs(sample) - stats["in_mean"][:, None, None]) / stats["in_std"][:, None, None]
    t, y, x = torch.meshgrid(sample.t, sample.y, sample.x, indexing="ij")
    coords = None
    if isinstance(model, Coordinate) and derivatives:
        coords = {k: v.clone().requires_grad_() for k, v in zip("xyt", (x, y, t))}
        x, y, t = coords.values()
    a = 2 * (x - sample.x[0]) / (sample.x[-1] - sample.x[0]) - 1
    b = 2 * (y - sample.y[0]) / (sample.y[-1] - sample.y[0]) - 1
    if isinstance(model, Coordinate):
        tau = (
            (t - stats["in_mean"][-1]) / stats["in_std"][-1] if sample.signature["timed"] else t * 0
        )
        pred = model(z, torch.stack([a, b, tau], dim=-1))
    elif isinstance(model, FullGrid):
        pred = model(z)
    else:
        pred = model(torch.cat([z, a[:, None], b[:, None]], dim=1))
    if not torch.isfinite(pred).all():
        raise FloatingPointError(f"{sample.id}: nonfinite model prediction")
    physical = pred * stats["scale"][:, None, None] + stats["offset"][:, None, None]
    return dict(zip(targets, physical.unbind(1))), coords
