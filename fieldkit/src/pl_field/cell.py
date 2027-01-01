"""Strided field decoder for uniform cell centres, with optional integral/shape separation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .grid import space_weights


def validate_cell(options, spec, transformed):
    if "y" not in spec["grid"] or "z" in spec["grid"]:
        raise ValueError("cell_cnn requires a 2D grid")
    targets = spec["targets"]
    unscaled = options.get("unscaled", [])
    if not isinstance(unscaled, list) or not all(k in options["features"] for k in unscaled):
        raise ValueError("unscaled must list selected features")
    if "x_edges" not in spec["grid"]:
        raise ValueError("cell_cnn needs cell centres and explicit faces")
    for key in ("positive", "inventory"):
        names = options.get(key, [])
        if not isinstance(names, list) or not all(isinstance(k, str) and k in targets for k in names):
            raise ValueError(f"{key}: expected a list of target names")
        if len(set(names)) != len(names):
            raise ValueError(f"{key}: repeated target")
    names = options.get("inventory", [])
    if "pair_scale" in options:
        f = options["pair_scale"]
        if len(names) != 2 or not targets[names[0]] or targets[names[0]] != targets[names[1]]:
            raise ValueError("pair_scale needs two inventory fields with the same unit")
        if type(f) not in (float, int) or not math.isfinite(f) or f <= 0:
            raise ValueError("pair_scale must be positive")
    raw = set(unscaled)
    if names:
        masks = {spec.get("masks", {}).get(k) for k in names}
        if len(masks) != 1 or not masks <= {*options["features"], None}:
            raise ValueError("inventory needs a common support, include its mask in features")
        raw.update(masks)
        if set(names).intersection(options.get("loss_scales", {})):
            raise ValueError("inventory uses dimensionless errors, omit its loss_scales")
    if raw.intersection(options.get("log_features", [])):
        raise ValueError("unscaled inputs and inventory masks cannot be log_features")
    if options.get("inventory") and options.get("loss_measure") == "points":
        raise ValueError("inventory needs the physical spatial measure")
    if transformed.intersection(options.get("positive", []) + options.get("inventory", [])):
        raise ValueError("positive and inventory heads already parameterize physical values")


def prepare_cell(options, data, spec):
    sample = data["train"][0][0]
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


class _CellConv(nn.Conv2d):
    def __init__(self, c, k, axis, *, down=False, dilation=1):
        # Even kernels centre each coarser cell on two fine cells.
        super().__init__(c, k, 4 if down else 3, stride=2 if down else 1, dilation=dilation)
        self.axis = axis
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input):
        x = input
        h, w = x.shape[-2:]
        p = self.dilation[0]
        left = min(p, w) if self.axis else 0
        if left:
            x = torch.cat((x[..., :left].flip(-1), x), dim=-1)
        # Reflect at r=0. Extend odd grids on the high side only.
        pad = (p - left, p + w % self.stride[1], p, p + h % self.stride[0])
        return super().forward(F.pad(x, pad))


def _up(x, factor, size):
    y = F.interpolate(x, scale_factor=factor, mode="bilinear", align_corners=False)
    return y[..., :size[0], :size[1]]


class CellCNN(nn.Module):
    def __init__(self, c, k, width, options, spec, stats):
        super().__init__()
        grid = spec["grid"]
        axis = spec.get("measure") == "axisymmetric" and grid["x_edges"][0] == 0

        def block(i, j, **kwargs):
            return nn.Sequential(_CellConv(i, j, axis, **kwargs), nn.GELU())

        self.encoder = nn.ModuleList()
        n = c
        for m in (width, 2 * width, 4 * width, 4 * width):
            self.encoder.append(nn.Sequential(block(n, m, down=True), block(m, m)))
            n = m
        self.latent = nn.Sequential(block(n, n, dilation=2), block(n, n))
        self.decode1 = block(n, 2 * width)
        self.decode2 = block(2 * width, width)
        self.fields = nn.Conv2d(width, k, 1)
        keys = list(spec["targets"])
        names = options.get("inventory", [])
        self.inventory = [keys.index(name) for name in names]
        self.positive = set(self.inventory) | {keys.index(name) for name in options.get("positive", [])}
        if names:
            self.pair_scale = options.get("pair_scale")
            count = 1 if self.pair_scale else len(names)
            self.amplitude = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(n, count, 1))
            mask = spec.get("masks", {}).get(names[0])
            self.mask = options["features"].index(mask) if mask else None
            x, y = (torch.tensor(grid[k], dtype=torch.float64) for k in ("x", "y"))
            measure = space_weights(spec, x, y)
            self.register_buffer("measure", measure / measure.sum(), persistent=False)
            if self.pair_scale:
                scale = stats["scale"][self.inventory] if stats is not None else torch.ones(2)
                self.register_buffer("ratio", scale.mean() / scale)

    def forward(self, z):
        x = z
        sizes = []
        for block in self.encoder:
            x = block(x)
            sizes.append(x.shape[-2:])
        h = self.latent(x)
        x = self.decode1(_up(h, 2, sizes[-2]))
        x = self.decode2(_up(x, 2, sizes[-3]))
        raw = _up(self.fields(x), 4, z.shape[-2:])
        amp = F.softplus(self.amplitude(h)) + 1e-6 if self.inventory else None
        mask = z[:, self.mask] if self.inventory and self.mask is not None else None
        return self.decode_fields(raw, amp, mask)

    def decode_fields(self, raw, amp, mask):
        """Normalize the positive shapes to their prescribed spatial means."""
        out = list(raw.unbind(1))
        for i in self.positive:
            out[i] = F.softplus(out[i]) + 1e-6
        if self.inventory:
            weight = self.measure
            if mask is not None:
                weight = weight * mask
                weight = weight / weight.sum((-2, -1), keepdim=True)
            for i, a in zip(self.inventory, amp.unbind(1)):
                mean = (weight * out[i]).sum((-2, -1), keepdim=True)
                out[i] = a * out[i] / mean
            if self.pair_scale:
                i, j = self.inventory
                common = out[i]
                # Equivalent to 1 ± tanh, avoiding cancellation close to zero.
                d = 2 * self.pair_scale * raw[:, j]
                out[i] = common * self.ratio[0] * (2 * torch.sigmoid(-d))
                out[j] = common * self.ratio[1] * (2 * torch.sigmoid(d))
                if (out[i] <= 0).any() or (out[j] <= 0).any():
                    raise FloatingPointError("paired field underflow, check pair_scale and inputs")
        return torch.stack(out, 1)
