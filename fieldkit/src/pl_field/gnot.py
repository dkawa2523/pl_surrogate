"""Measure-weighted attention on fixed and case-specific source supports."""
from collections import defaultdict
from functools import cached_property

import numpy as np
import torch
from torch import nn

from .grid import layout_points, point_weights, space_weights, tensor_weights
from .point_inputs import PointLift, coincident_rows, exact_weights, point_groups, reduce_frames, source_positions
from .transforms import source_widths


def _mlp(d, width, k):
    return nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, k))


def _hna(q, key, v, measure):
    # Eq. 8 in Hao et al. (2023). Reduce at the source before applying queries.
    if measure is not None:
        key = key * measure
    denom = (q * key.sum(-2, keepdim=True)).sum(-1, keepdim=True)
    return (q @ (key.transpose(-1, -2) @ v)) / denom.clamp_min(torch.finfo(q.dtype).tiny)


class _Block(nn.Module):
    def __init__(self, width, n_sources, dim):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.sources = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width))
                                     for _ in range(n_sources))
        self.out = nn.Linear(width, width)
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3*width))
        self.out_self = nn.Linear(width, width)
        self.gate = _mlp(dim, width, 2)
        self.experts = nn.ModuleList(nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), _mlp(width, width * 2, width))
            for _ in range(2)) for _ in range(2))

    @staticmethod
    def _heads(x):
        return x.unflatten(-1, (4, -1)).transpose(1, 2)

    @staticmethod
    def _join(x):
        return x.transpose(1, 2).flatten(2)

    def forward(self, x, coords, inputs, mass):
        mix = self.gate(coords).softmax(-1)

        def ff(i, z):
            layers = self.experts[i]
            return z + layers[0](z) * mix[:, :1] + layers[1](z) * mix[:, 1:]

        q = self._heads(self.query(self.norm(x))).softmax(-1)
        aggregate = 0.
        for linear, (encoded, w) in zip(self.sources, inputs, strict=True):
            k, v = linear(encoded).chunk(2, dim=-1)
            aggregate = aggregate + _hna(q, self._heads(k).softmax(-1), self._heads(v), w)
        x = ff(0, x + self.out(self._join(q + aggregate / len(inputs))))
        q, k, v = (self._heads(u) for u in self.qkv(x).chunk(3, dim=-1))
        y = _hna(q.softmax(-1), k.softmax(-1), v, mass)
        return ff(1, x + self.out_self(self._join(y)))


class GNOT(nn.Module):
    pos0: torch.Tensor
    mass0: torch.Tensor

    def __init__(self, width, k, spatial, spec, layouts, options, sizes, scalar_names, dimensions):
        super().__init__()
        self.options = options
        features = options["features"]
        self.spatial, self.sizes = tuple(spatial), tuple(sizes)
        d = len(spatial)
        axes = {a: torch.as_tensor(spec["grid"][a], dtype=torch.float64) for a in "xyz"[:d]}
        pts = layout_points(axes)

        def geometry(index, p, w):
            # Normalize each fixed layout before casting to model precision.
            lo, hi = p.amin(0), p.amax(0)
            span = hi - lo
            coords = (2 * (p - lo) - span) / torch.where(span > 0, span, 1.)
            self.register_buffer(f"pos{index}", coords, persistent=False)
            self.register_buffer(f"mass{index}", (w / w.sum()).reshape(-1, 1), persistent=False)

        geometry(0, pts, space_weights(spec, *axes.values()))
        # map_layouts shares one axes object per declared group. Keep different
        # groups separate even when their coordinates match (measures may differ).
        positions = {}
        self.indices, self.local, self.controls = [], [], []
        self.maps = nn.ModuleList()
        for i, size in enumerate(sizes):
            if not size:
                continue
            if i >= len(features) or features[i] in scalar_names:
                self.controls.append(i)
                continue
            name = features[i]
            source = layouts.get(name)
            if source is None:
                self.local.append(i)
                index = 0
            else:
                key = id(source)
                if key not in positions:
                    positions[key] = len(positions) + 1
                    geometry(positions[key], layout_points(source), tensor_weights(*source_widths(spec, name, source)))
                index = positions[key]
            pos = getattr(self, f"pos{index}")
            if len(pos) != size:
                raise ValueError(f"wrong source width for {name}")
            self.indices.append((i, index))
            self.maps.append(_mlp(pos.shape[1] + 1, width, width))
        if self.controls:
            self.vector = _mlp(len(self.controls), width, width)
        self.lifts = nn.ModuleList(PointLift(layouts[key], dimensions[key], len(cols), width)
                                   for key, cols in point_groups(features, layouts).items())
        count = len(self.maps) + len(self.lifts) + bool(self.controls)
        self.trunk = _mlp(d + len(self.local), width, width)
        self.layers = nn.ModuleList(_Block(width, count, d) for _ in range(2))
        self.readout = _mlp(width, width, k)

    @cached_property
    def _exchangeable(self):
        groups = {}
        # Local columns also reach the decoder directly.
        for k in {k for _, k in self.indices if k}:
            pos = getattr(self, f"pos{k}").cpu().numpy()
            mass = getattr(self, f"mass{k}").cpu().numpy().ravel()
            rows, counts = coincident_rows(*pos.T)
            zero = np.flatnonzero(mass == 0)
            if len(rows) or len(zero):
                sites = np.repeat(np.arange(len(counts)), counts)
                groups[k] = rows, sites, exact_weights(mass[rows]), zero
        return groups

    def comparison_inputs(self, sample, actual):
        """Attention sees the total measure of each distinct value at each position."""
        if not self._exchangeable:
            return None
        direct = actual.copy()
        columns = np.split(direct, np.cumsum(self.sizes)[:-1], axis=1)
        series = [[] for _ in actual]
        for i, k in self.indices:
            if k not in self._exchangeable:
                continue
            rows, group, weights, zero = self._exchangeable[k]

            def distribution(values):
                mass = defaultdict(int)
                for site, value, w in zip(group, values.tolist(), weights, strict=True):
                    if w:
                        mass[int(site), value or 0.] += w
                return (tuple(sorted(mass.items())),)

            for frame, part in zip(series, reduce_frames(columns[i][:, rows], distribution), strict=True):
                frame.append(part)
            columns[i][:, rows] = 0.
            columns[i][:, zero] = 0.
        return direct, series

    def forward(self, z, clouds=None):
        cols = z.split(self.sizes, 1)
        inputs = []
        for (i, index), encode in zip(self.indices, self.maps, strict=True):
            pos = getattr(self, f"pos{index}").expand(len(z), -1, -1)
            values = torch.cat((pos, cols[i].unsqueeze(-1)), -1)
            inputs.append((encode(values), getattr(self, f"mass{index}")))
        if clouds:
            for lift, (key, (layout, values)) in zip(self.lifts, clouds.items(), strict=True):
                pos = source_positions(self.options, key, layout["points"])
                w = point_weights(layout)
                inputs.append((lift(values, layout, pos), (w / w.sum()).to(z)[:, None]))
        if self.controls:
            v = torch.cat([cols[i] for i in self.controls], dim=-1)
            inputs.append((self.vector(v).unsqueeze(1), None))
        query = [self.pos0.expand(len(z), -1, -1)]
        query.extend(cols[i].unsqueeze(-1) for i in self.local)
        x = self.trunk(torch.cat(query, dim=-1))
        for layer in self.layers:
            x = layer(x, self.pos0, inputs, self.mass0)
        return self.readout(x).transpose(1, 2).reshape(len(z), -1, *self.spatial)
