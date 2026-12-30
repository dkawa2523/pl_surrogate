"""Local integral encoders and decoders in a shared physical coordinate system."""
from fractions import Fraction
from functools import cached_property
from itertools import product
import math

import numpy as np
import torch
from torch import nn

from .blocks import independent_frames, recompute
from .grid import layout_points, space_weights, tensor_weights
from .projection import coincident_rows, exact_weights
from .transforms import feature_values, source_widths


def _dimension(options, spec, layouts):
    d = sum(k in spec["grid"] for k in "xyz")
    sources = {layouts[k]["points"].shape[1] if "points" in layouts[k] else len(layouts[k])
               for k in options["features"] if k in layouts}
    if 3 in sources and "surface" in spec:
        d = 3
    if sources - {d}:
        raise ValueError(f'{options["kind"]}: supply {d}D source positions in the output frame')
    return d


def _physical_points(spec, layouts, names, groups, d):
    axes = {k: torch.tensor(spec["grid"][k], dtype=torch.float64) for k in "xyz" if k in spec["grid"]}
    query = layout_points(axes)
    if d != query.size(1):
        surface = spec["surface"]
        query = query @ query.new_tensor(surface["basis"]) + query.new_tensor(surface["origin"])
    sources = []
    for columns in groups:
        name = names[columns[0]]
        if name in layouts:
            source = layouts[name]
            weight = tensor_weights(*source_widths(spec, name, source))
            points = layout_points(source)
        else:
            points, weight = query, space_weights(spec, *axes.values())
        sources.append((points, weight.reshape(-1) / weight.sum()))
    # One translation and length for all supports. Work in double before model casting.
    sites = [query, *(p for p, _ in sources)]
    lo = torch.stack([p.amin(0) for p in sites]).amin(0)
    span = torch.stack([p.amax(0) for p in sites]).amax(0) - lo
    scale = span.max()
    return (query - lo) / scale, [((p - lo) / scale, w) for p, w in sources], span / scale


def _regions(options, query, sources):
    # Canonical source order and a fixed permutation give the same nested sets on reload.
    sites = np.unique(torch.cat([p for p, _ in sources]).numpy(), axis=0)
    count = options.get("regions", min(len(sites), max(2, math.ceil(len(query) / 3))))
    if type(count) is not int or not 2 <= count <= len(sites):
        raise ValueError(f"rigno needs at least two distinct input sites and 2 <= regions <= {len(sites)}")
    select = np.random.RandomState(0).permutation(len(sites))[:count]
    return torch.from_numpy(sites[select]), 1 if count == len(sites) else 2 ** query.size(1)


def _columns(names, scalars, layouts):
    # Map channels declared together share one layout object and one quadrature.
    groups = {}
    for i, name in enumerate(names):
        if name not in scalars:
            groups.setdefault(id(layouts.get(name)), []).append(i)
    return list(groups.values())


def validate_graph(options, spec, layouts, scalars):
    d = _dimension(options, spec, layouts)
    names = options["features"]
    groups = _columns(names, scalars, layouts)
    if not groups:
        raise ValueError(f'{options["kind"]}: select at least one spatial input')
    world = "surface" in spec and d == 3
    if options["kind"] == "gino":
        size = options.get("latent_grid")
        if world or "latent_grid" in options:
            if not (isinstance(size, list) and len(size) == d and all(type(n) is int and n >= 2 for n in size)):
                raise ValueError(f"gino needs latent_grid sizes >= 2 in {'xyz'[:d][::-1]} order")
        if world:
            _, _, extent = _physical_points(spec, layouts, names, groups, d)
            if (extent <= 0).any():
                raise ValueError("gino needs a nonzero spatial extent along each latent axis")
    elif "regions" in options or all("points" in layouts.get(names[g[0]], {}) for g in groups):
        query, sources, _ = _physical_points(spec, layouts, names, groups, d)
        _regions(options, query, sources)
    return d


def _grid_links(points, extent, shape):
    """Linear shape functions form a partition of unity and preserve the first moment."""
    n = torch.tensor(shape[::-1])
    u = (points / extent).clamp(0, 1) * (n - 1)
    u = torch.where((u - u.round()).abs() <= 8 * torch.finfo(u.dtype).eps * n, u.round(), u)
    base = torch.minimum(u.long(), n - 2)
    f = u - base
    strides = torch.cat((n.new_ones(1), n[:-1].cumprod(0)))
    index, weight = [], []
    for corner in product((0, 1), repeat=len(shape)):
        side = n.new_tensor(corner)
        index.append(((base + side) * strides).sum(-1))
        weight.append(torch.where(side.bool(), f, 1 - f).prod(-1))
    weight = torch.stack(weight, 1)
    i, j = torch.where(weight > 0)
    return i, torch.stack(index, 1)[i, j], weight[i, j]


def _neighbor_pairs(points, centers, count):
    """Sparse point-to-region links, with each point covered independently."""
    from scipy.spatial import cKDTree
    tree = cKDTree(centers.numpy())
    # Bound the temporary Python lists, including every tie on a symmetric grid.
    k = min(count, len(centers))
    lengths, indices = [], []
    for p in points.split(131072 // k):
        radius = tree.query(p.numpy(), k=[k])[0][:, 0]
        sets = tree.query_ball_point(p.numpy(), radius * (1 + 1.e-9), return_sorted=True)
        lengths.extend(map(len, sets))
        indices.append(np.concatenate(sets))
    i = torch.arange(len(points)).repeat_interleave(torch.tensor(lengths))
    j = torch.from_numpy(np.concatenate(indices))
    return i, j


def _neighbors(points, centers, count):
    i, j = _neighbor_pairs(points, centers, count)
    d = torch.linalg.vector_norm(points[i] - centers[j], dim=1)
    weight = (1 + 4 * d.square() * len(centers) ** (2 / points.size(1))).square().reciprocal()
    return i, j, weight / d.new_zeros(len(points)).index_add_(0, i, weight)[i]


class _Integral(nn.Module):
    """Learn a channelwise kernel of relative position on fixed sparse edges."""

    def __init__(self, source, target, send, receive, weights, width, scale, layers=1):
        super().__init__()
        # Stable destination order keeps every neighborhood reduction reproducible.
        order = receive.argsort(stable=True)
        send, receive, weights = send[order], receive[order], weights[order]
        offset = source[send] - target[receive]
        dist = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
        # Retain both local variations on fine meshes and distance in the common frame.
        delta = offset * scale
        self.register_buffer("send", send, persistent=False)
        ptr = torch.cat([send.new_zeros(1), receive.bincount(minlength=len(target)).cumsum(0)])
        self.register_buffer("offsets", ptr, persistent=False)
        geometry = torch.cat([delta, dist, torch.exp(-delta.square()), 1 / (1 + (2 * scale * dist).square())], 1)
        self.register_buffer("geometry", geometry, persistent=False)
        self.register_buffer("weight", weights[:, None], persistent=False)
        self.kernels = nn.ModuleList(nn.Sequential(
            nn.Linear(geometry.size(1), width), nn.GELU(), nn.Linear(width, width)) for _ in range(layers))

    def shared_kernels(self, size):
        """Find inputs with no distinct nonzero path to any receiver."""
        offsets = self.offsets.cpu().numpy()
        send = self.send.cpu().numpy()
        weight = self.weight.cpu().numpy().ravel()
        hidden = np.ones(size, dtype=bool)
        repeated, lengths = [], []
        # Bound sorting memory, keeping each receiver's edges in the same block.
        start = 0
        while start < len(send):
            stop = offsets[np.searchsorted(offsets, min(start + 262144, len(send)))]
            edges = np.flatnonzero(weight[start:stop]) + start
            receiver = np.searchsorted(offsets, edges, side="right")
            geometry = self.geometry[start:stop].cpu().numpy()
            rows, counts = coincident_rows(*geometry[edges - start].T, receiver)
            repeated.append(edges[rows])
            lengths.append(counts)
            unique = np.ones(len(edges), dtype=bool)
            unique[rows] = False
            hidden[send[edges[unique]]] = False
            start = stop
        if not hidden.any():
            return None
        # A sender with a unique path is compared directly, so its contributions
        # to shared kernels cannot distinguish any remaining peers.
        edges = np.concatenate(repeated)
        keep = hidden[send[edges]]
        lengths = np.concatenate(lengths)
        counts = np.add.reduceat(keep, np.cumsum(lengths) - lengths)
        edges = edges[keep]
        counts = counts[counts > 0]
        return np.flatnonzero(hidden), send[edges], exact_weights(weight[edges]), np.cumsum(counts) - counts

    def forward(self, x, layer=0):
        def integrate(values, start, stop):
            rows = slice(start, stop)
            kernel = (1 + self.kernels[layer](self.geometry[rows])) * self.weight[rows]
            messages = values.index_select(1, self.send[rows]) * kernel
            offsets = self.offsets
            if start or stop != len(self.send):
                offsets = (offsets - start).clamp(0, stop - start)
            return torch.segment_reduce(messages.transpose(0, 1), "sum", offsets=offsets)

        block = max(1, (32 << 20) // (x.size(0) * x.size(2) * x.element_size()))
        n = len(self.send)
        if n <= block:
            return integrate(x, 0, n).transpose(0, 1)
        # Replay both the kernel and reduction, keeping no per-edge activations.
        out = sum(recompute(integrate, x, start, min(start + block, n)) for start in range(0, n, block))
        return out.transpose(0, 1)


class _Regional(nn.Module):
    """Multiscale regional graph. Nested subsets add long edges to a local graph."""

    def __init__(self, centers, width):
        super().__init__()
        count = len(centers)
        pairs = []
        while count > 1:
            i, j = _neighbor_pairs(centers[:count], centers[:count], 1 + 2 * centers.size(1))
            pairs.append(i[i != j] * len(centers) + j[i != j])
            count //= 4
        # Bidirectional routes to the coarsest regions allow remote signals to
        # reach the whole domain even when the local mesh is disconnected.
        pairs.append((torch.arange(len(centers))[:, None] * len(centers)
                      + torch.arange(min(len(centers), 4))).flatten())
        edges = torch.cat(pairs)
        reverse = edges % len(centers) * len(centers) + edges // len(centers)
        unique = torch.unique(torch.cat([edges, reverse]))
        src, dst = unique // len(centers), unique % len(centers)
        degree = dst.bincount(minlength=len(centers))
        weight = degree[dst].double().reciprocal()
        self.graph = _Integral(centers, centers, src, dst, weight, width,
                               len(centers) ** (1 / centers.size(1)), layers=4)
        self.updates = nn.ModuleList(nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width)) for _ in self.graph.kernels)

    def forward(self, x):
        for i, update in enumerate(self.updates):
            x = x + update(torch.cat([x, self.graph(x, i)], -1))
        return x


class SpatialOperator(nn.Module):
    """Input groups keep separate measures. Only the latent sites exchange information."""

    def __init__(self, options, spec, layouts, sizes, scalars, spatial, width, k, fourier=None):
        super().__init__()
        self.spatial, self.sizes = spatial, sizes
        names = options["features"]
        self.columns = _columns(names, scalars, layouts)
        self.controls = [i for i in range(len(sizes)) if i >= len(names) or names[i] in scalars]
        self.local = [i for i, name in enumerate(names) if name not in scalars and name not in layouts]
        d = _dimension(options, spec, layouts)
        query, sources, extent = _physical_points(spec, layouts, names, self.columns, d)
        self.latent = None
        if fourier:
            shape, layers = fourier
            axes = {a: torch.linspace(0, h, n, dtype=torch.float64)
                    for a, h, n in zip("xyz", extent, reversed(shape))}
            centers = layout_points(axes)
            self.latent = shape
            self.processor = layers

            def links(p):
                return _grid_links(p, extent, shape)
        else:
            centers, neighbors = _regions(options, query, sources)
            self.processor = _Regional(centers, width)

            def links(p):
                return _neighbors(p, centers, neighbors)

        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("query", query, persistent=False)
        self.base = nn.Linear(d + len(self.controls), width)
        self.lifts = nn.ModuleList()
        self.encoders = nn.ModuleList()
        for columns, (p, w) in zip(self.columns, sources, strict=True):
            i, j, a = links(p)
            mass = a * w[i]
            # A single group scale preserves ratios between sparse and dense neighborhoods.
            density = mass.new_zeros(len(centers)).index_add_(0, j, mass)
            mass = mass / density.square().mean().sqrt()
            self.lifts.append(nn.Linear(len(columns), width))
            self.encoders.append(_Integral(p, centers, i, j, mass, width, len(centers) ** (1 / d)))
        i, j, a = links(query) if fourier else _neighbors(query, centers, 24)
        self.decode = _Integral(centers, query, j, i, a, width, len(centers) ** (1 / d))
        self.out = nn.Sequential(nn.Linear(width + d + len(self.local), width), nn.GELU(), nn.Linear(width, k))

    @cached_property
    def _shared(self):
        groups = []
        for columns, encoder in zip(self.columns, self.encoders, strict=True):
            if columns[0] not in self.local:
                group = encoder.shared_kernels(self.sizes[columns[0]])
                if group is not None:
                    groups.append((columns, *group))
        return groups

    def comparison_inputs(self, sample, actual):
        """A common kernel after the affine lift sees only each channel's weighted sum."""
        if not self._shared:
            return None
        if not np.isfinite(actual).all():
            raise FloatingPointError("nonfinite model input at the predictor's precision")
        direct = actual.copy()
        columns = np.split(direct, np.cumsum(self.sizes)[:-1], axis=1)
        # Exact sums of the stored numbers distinguish even adjacent weights.
        # Check the same invariant before affine scaling to ignore its rounding.
        before, after = ([[] for _ in actual] for _ in range(2))
        for indices, hidden, send, weight, starts in self._shared:
            for i in indices:
                name = sample.names[i]
                source = feature_values(sample.raw[name].flatten(1)[:, send], name, self.options)
                for series, channel in ((before, source), (after, columns[i][:, send])):
                    for frame, row in zip(series, channel, strict=True):
                        products = [w * Fraction(v) for w, v in zip(weight, row.tolist(), strict=True)]
                        frame.extend(np.add.reduceat(np.asarray(products, dtype=object), starts))
                columns[i][:, hidden] = 0.
        return direct, [list(zip(a, b, strict=True)) for a, b in zip(before, after, strict=True)]

    def forward(self, z):
        n = max(len(self.centers), len(self.query), *self.sizes)
        return independent_frames(self._forward, z, self.base.out_features, (n,))

    def _forward(self, z):
        values = z.split(self.sizes, 1)
        context = [self.centers.expand(len(z), -1, -1)]
        context.extend(values[i][:, None].expand(-1, len(self.centers), -1) for i in self.controls)
        x = self.base(torch.cat(context, dim=-1))
        for columns, lift, encode in zip(self.columns, self.lifts, self.encoders, strict=True):
            x = x + encode(lift(torch.stack([values[i] for i in columns], -1)))
        if self.latent:
            x = self.processor(x.transpose(1, 2).reshape(len(z), -1, *self.latent)).flatten(2).transpose(1, 2)
        else:
            x = self.processor(x)
        fields = [self.decode(x), self.query.expand(len(z), -1, -1)]
        fields.extend(values[i].unsqueeze(-1) for i in self.local)
        return self.out(torch.cat(fields, -1)).transpose(1, 2).reshape(len(z), -1, *self.spatial)
