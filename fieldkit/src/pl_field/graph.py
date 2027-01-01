"""Local integral encoders and decoders in a shared physical coordinate system."""
from fractions import Fraction
from functools import cached_property
from itertools import product
import math

import numpy as np
import torch
from torch import nn

from .blocks import independent_frames, recompute
from .grid import layout_points, point_weights, space_weights, tensor_weights
from .point_inputs import (PointLift, coincident_rows, exact_weights, part_amount, part_measure, reduce_frames,
                           scaled_layout, source_positions)
from .transforms import feature_values, source_widths


def _dimension(options, spec, layouts, dimensions=None):
    d = sum(k in spec["grid"] for k in "xyz")
    sources = set()
    for name in options["features"]:
        if name in layouts:
            layout = layouts[name]
            if isinstance(layout.get("points"), str):
                if dimensions is None:
                    raise ValueError(f"{name}: case-specific points require a known dimension")
                sources.add(dimensions[name])
            else:
                sources.add(layout["points"].shape[1] if "points" in layout else len(layout))
    if 3 in sources and "surface" in spec:
        d = 3
    if sources - {d}:
        raise ValueError(f'{options["kind"]}: supply {d}D source positions in the output frame')
    return d


def _locations(spec, layouts, names, groups, d):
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
            if isinstance(source.get("points"), str):
                sources.append(None)
                continue
            weight = tensor_weights(*source_widths(spec, name, source))
            points = layout_points(source)
        else:
            points, weight = query, space_weights(spec, *axes.values())
        sources.append((points, weight.reshape(-1) / weight.sum()))
    return query, sources


def _source_points(sources):
    """All spatial groups must have positions before choosing representative sites."""
    points = []
    for source in sources:
        if source is None:
            raise ValueError("case-specific sites require a fitted graph layout")
        points.append(source[0])
    return points


def _bounds(sites):
    lo = torch.stack([p.amin(0) for p in sites]).amin(0)
    hi = torch.stack([p.amax(0) for p in sites]).amax(0)
    return lo, hi - lo


def fit_graph(options, spec, training):
    """Fix one physical frame and representative sites for all designs from training alone."""
    first = training[0][0]
    names = options["features"]
    layouts = first.map_axes
    groups = _columns(names, options["scalar_inputs"], layouts)
    d = _dimension(options, spec, layouts)
    query, sources = _locations(spec, layouts, names, groups, d)
    variable = [names[c[0]] for c in groups if names[c[0]] in first.signature["point_dimensions"]]
    sites = _source_points(sources)
    sites.extend(s.map_axes[k]["points"] for s, _ in training[1:] for k in variable)
    lo, span = _bounds([query, *sites])
    frame: dict[str, list | float] = {"origin": lo.tolist(), "span": span.tolist()}
    if options["kind"] == "gino":
        if (span <= 0).any():
            raise ValueError("gino needs a nonzero spatial extent along each latent axis")
    elif options["kind"] == "part_integral":
        key = variable[0]
        frame["radius"] = _part_scales(training, key, span.max(), options["point_frames"][key])
    else:
        # Save normalized positions so a new cloud never changes the regional graph.
        centers, _ = _regions(options, query, sites)
        frame["centers"] = ((centers - lo) / span.max()).tolist()
    options["graph_layout"] = frame


def _physical_points(options, spec, layouts, names, groups, d):
    query, sources = _locations(spec, layouts, names, groups, d)
    # One translation and length for all supports. Work in double before model casting.
    if "graph_layout" in options:
        frame = options["graph_layout"]
        lo, span = (query.new_tensor(frame[k]) for k in ("origin", "span"))
    else:
        lo, span = _bounds([query, *_source_points(sources)])
    scale = span.max()
    normalized = [None if s is None else ((s[0] - lo) / scale, s[1]) for s in sources]
    return (query - lo) / scale, normalized, span / scale


def _region_sites(options, query, points):
    sites = np.unique(torch.cat(points).numpy(), axis=0)
    count = options.get("regions", min(len(sites), max(2, math.ceil(len(query) / 3))))
    if type(count) is not int or not 2 <= count <= len(sites):
        raise ValueError(f"rigno needs at least two distinct input sites and 2 <= regions <= {len(sites)}")
    return sites, count


def _regions(options, query, points):
    # Canonical source order and a fixed permutation give the same nested sets on reload.
    sites, count = _region_sites(options, query, points)
    select = np.random.RandomState(0).permutation(len(sites))[:count]
    return torch.from_numpy(sites[select]), 1 if count == len(sites) else 2 ** query.size(1)


def default_regions(options, spec, layouts):
    """Compare fixed sites or already matched training clouds, never a single variable cloud."""
    if "graph_layout" in options:
        return len(options["graph_layout"]["centers"])
    names = options["features"]
    groups = _columns(names, options["scalar_inputs"], layouts)
    d = _dimension(options, spec, layouts)
    query, sources, _ = _physical_points(options, spec, layouts, names, groups, d)
    _, count = _region_sites({}, query, _source_points(sources))
    return count


def _columns(names, scalars, layouts):
    # Map channels declared together share one layout object and one quadrature.
    groups = {}
    for i, name in enumerate(names):
        if name not in scalars:
            groups.setdefault(id(layouts.get(name)), []).append(i)
    return list(groups.values())


def validate_graph(options, spec, layouts, scalars, dimensions=None):
    d = _dimension(options, spec, layouts, dimensions)
    variable = any(k in (dimensions or {}) for k in options["features"])
    names = options["features"]
    groups = _columns(names, scalars, layouts)
    if not groups:
        raise ValueError(f'{options["kind"]}: select at least one spatial input')
    if options["kind"] == "part_integral":
        if len(groups) != 1 or not variable or "parts" not in layouts[names[groups[0][0]]]:
            raise ValueError("part_integral needs one case-specific point group with parts and optional scalar inputs")
        if options.get("width", 2) < 2:
            raise ValueError("part_integral needs width >= 2")
        return d
    world = "surface" in spec and d == 3
    if options["kind"] == "gino":
        size = options.get("latent_grid")
        if world or "latent_grid" in options:
            if not (isinstance(size, list) and len(size) == d and all(type(n) is int and n >= 2 for n in size)):
                raise ValueError(f"gino needs latent_grid sizes >= 2 in {'xyz'[:d][::-1]} order")
        if world and not variable:
            _, _, extent = _physical_points(options, spec, layouts, names, groups, d)
            if (extent <= 0).any():
                raise ValueError("gino needs a nonzero spatial extent along each latent axis")
    elif variable:
        count = options.get("regions", 2)
        if type(count) is not int or count < 2:
            raise ValueError("rigno needs at least two regions")
    elif "regions" in options or all("points" in layouts.get(names[g[0]], {}) for g in groups):
        query, sources, _ = _physical_points(options, spec, layouts, names, groups, d)
        _region_sites(options, query, _source_points(sources))
    return d


def _grid_links(points, extent, shape):
    """Linear stencil inside the box. Outside it only the support moves to the boundary.
    The kernel and point encoder use the original positions, including exterior offsets.
    """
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
    from scipy.spatial import KDTree
    # Use the same cKDTree partition as saved spatial operators.
    tree = KDTree(centers.numpy(), leafsize=16)
    # Bound the temporary Python lists, including every tie on a symmetric grid.
    k = min(count, len(centers))
    lengths, indices = [], []
    for p in points.split(131072 // k):
        radius = np.squeeze(tree.query(p.numpy(), k=[k])[0], axis=1)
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


def _edges(source, target, send, receive, weights, scale):
    """Group incoming edges by receiver and keep distances in both spatial scales."""
    order = receive.argsort(stable=True)
    send, receive, weights = send[order], receive[order], weights[order]
    offset = source[send] - target[receive]
    dist = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
    delta = offset * scale
    ptr = torch.cat([send.new_zeros(1), receive.bincount(minlength=len(target)).cumsum(0)])
    geometry = torch.cat([delta, dist, torch.exp(-delta.square()), 1 / (1 + (2 * scale * dist).square())], 1)
    return send, ptr, geometry, weights[:, None]


class _Integral(nn.Module):
    """Learn a channelwise kernel shared across all designs."""

    _edge_names = ("send", "offsets", "geometry", "weight")

    def __init__(self, dimension, width, edges=None, layers=1):
        super().__init__()
        if edges is not None:
            for name, value in zip(self._edge_names, edges, strict=True):
                self.register_buffer(name, value, persistent=False)
        self.kernels = nn.ModuleList(nn.Sequential(
            nn.Linear(2 * dimension + 2, width), nn.GELU(), nn.Linear(width, width)) for _ in range(layers))

    def _fixed_edges(self):
        return tuple(self.get_buffer(name) for name in self._edge_names)

    def shared_kernels(self, size):
        """Find inputs with no distinct nonzero path to any receiver."""
        send, offsets, geometry, weight = self._fixed_edges()
        offsets = offsets.cpu().numpy()
        send = send.cpu().numpy()
        weight = weight.cpu().numpy().ravel()
        hidden = np.ones(size, dtype=bool)
        repeated, lengths = [], []
        # Bound sorting memory, keeping each receiver's edges in the same block.
        start = 0
        while start < len(send):
            stop = offsets[np.searchsorted(offsets, min(start + 262144, len(send)))]
            edges = np.flatnonzero(weight[start:stop]) + start
            receiver = np.searchsorted(offsets, edges, side="right")
            block = geometry[start:stop].cpu().numpy()
            rows, counts = coincident_rows(*block[edges - start].T, receiver)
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

    def forward(self, x, layer=0, *, edges=None):
        if edges is None:
            edges = self._fixed_edges()
        send, offsets, geometry, weight = edges
        n = len(send)

        def integrate(values, start, stop):
            rows = slice(start, stop)
            kernel = (1 + self.kernels[layer](geometry[rows])) * weight[rows]
            messages = values.index_select(1, send[rows]) * kernel
            ptr = (offsets - start).clamp(0, stop - start) if start or stop != n else offsets
            return torch.segment_reduce(messages.transpose(0, 1), "sum", offsets=ptr)

        block = max(1, (32 << 20) // (x.size(0) * x.size(2) * x.element_size()))
        if n <= block:
            return integrate(x, 0, n).transpose(0, 1)
        # Replay both the kernel and reduction, keeping no per-edge activations.
        out = recompute(integrate, x, 0, block)
        for start in range(block, n, block):
            out = out + recompute(integrate, x, start, min(start + block, n))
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
        geometry = _edges(centers, centers, src, dst, weight, len(centers) ** (1 / centers.size(1)))
        self.graph = _Integral(centers.size(1), width, geometry, layers=4)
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
        self.options = options
        self.spatial, self.sizes = spatial, sizes
        names = options["features"]
        self.columns = _columns(names, scalars, layouts)
        self.controls = [i for i in range(len(sizes)) if i >= len(names) or names[i] in scalars]
        self.local = [i for i, name in enumerate(names) if name not in scalars and name not in layouts]
        frame = options.get("graph_layout")
        d = len(frame["origin"]) if frame else _dimension(options, spec, layouts)
        query, sources, extent = _physical_points(options, spec, layouts, names, self.columns, d)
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
            if frame:
                centers, neighbors = query.new_tensor(frame["centers"]), 2 ** d
            else:
                centers, neighbors = _regions(options, query, _source_points(sources))
            self.processor = _Regional(centers, width)

            def links(p):
                return _neighbors(p, centers, neighbors)

        scale = len(centers) ** (1 / d)

        def input_edges(p, w):
            i, j, a = links(p)
            mass = a * w[i]
            # A single group scale preserves ratios between sparse and dense neighborhoods.
            density = mass.new_zeros(len(centers)).index_add_(0, j, mass)
            mass = mass / density.square().mean().sqrt()
            return _edges(p, centers, i, j, mass, scale)

        if frame:
            # Retain the CPU double geometry used for support selection, including on GPU runs.
            self.input_edges = input_edges
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("query", query, persistent=False)
        self.base = nn.Linear(d + len(self.controls), width)
        self.lifts = nn.ModuleList()
        self.encoders = nn.ModuleList()
        for columns, source in zip(self.columns, sources, strict=True):
            if source is None:
                self.lifts.append(PointLift(layouts[names[columns[0]]], d, len(columns), width))
                edges = None
            else:
                self.lifts.append(nn.Linear(len(columns), width))
                edges = input_edges(*source)
            self.encoders.append(_Integral(d, width, edges))
        i, j, a = links(query) if fourier else _neighbors(query, centers, 24)
        self.decode = _Integral(d, width, _edges(centers, query, j, i, a, scale))
        self.out = nn.Sequential(nn.Linear(width + d + len(self.local), width), nn.GELU(), nn.Linear(width, k))

    @cached_property
    def _shared(self):
        groups = []
        for columns, encoder in zip(self.columns, self.encoders, strict=True):
            if self.sizes[columns[0]] and columns[0] not in self.local:
                assert isinstance(encoder, _Integral)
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
        series = [[] for _ in actual]
        for indices, hidden, send, weight, starts in self._shared:
            def sums(row):
                products = [w * Fraction(v) for w, v in zip(weight, row.tolist(), strict=True)]
                return np.add.reduceat(np.asarray(products, dtype=object), starts)

            for i in indices:
                name = sample.names[i]
                source = feature_values(sample.raw[name].flatten(1)[:, send], name, self.options)
                # Compare exact sums both before and after scaling and casting.
                before = reduce_frames(source.detach().cpu().numpy(), sums)
                after = reduce_frames(columns[i][:, send], sums)
                for frame, a, b in zip(series, before, after, strict=True):
                    frame.extend(zip(a, b, strict=True))
                columns[i][:, hidden] = 0.
        return direct, series

    def forward(self, z, clouds=None):
        n = max(len(self.centers), len(self.query), *self.sizes)
        if not clouds:
            return independent_frames(self._forward, z, self.base.out_features, (n,))

        # One static source layout per case, possibly many independent frames.
        groups = {}
        for name, (layout, values) in clouds.items():
            p = source_positions(self.options, name, layout["points"])
            w = point_weights(layout)
            send, ptr, geom, mass = self.input_edges(p, w / w.sum())
            edges = send.to(z.device), ptr.to(z.device), geom.to(z), mass.to(z)
            groups[name] = (layout, values, p.to(z), edges)
            n = max(n, len(p))

        def evaluate(frames):
            return self._forward(z[frames], groups, frames)

        return independent_frames(evaluate, torch.arange(len(z), device=z.device), self.base.out_features, (n,))

    def _forward(self, z, groups=None, frames=None):
        values = z.split(self.sizes, 1)
        context = [self.centers.expand(len(z), -1, -1)]
        context.extend(values[i][:, None].expand(-1, len(self.centers), -1) for i in self.controls)
        x = self.base(torch.cat(context, dim=-1))
        for columns, lift, encode in zip(self.columns, self.lifts, self.encoders, strict=True):
            if self.sizes[columns[0]]:
                x = x + encode(lift(torch.stack([values[i] for i in columns], -1)))
            else:
                if groups is None:
                    raise ValueError("case-specific point inputs are missing")
                layout, data, pos, edges = groups[self.options["features"][columns[0]]]
                x = x + encode(lift(data[frames], layout, pos), edges=edges)
        if self.latent:
            x = self.processor(x.transpose(1, 2).reshape(len(z), -1, *self.latent)).flatten(2).transpose(1, 2)
        else:
            x = self.processor(x)
        fields = [self.decode(x), self.query.expand(len(z), -1, -1)]
        fields.extend(values[i].unsqueeze(-1) for i in self.local)
        return self.out(torch.cat(fields, -1)).transpose(1, 2).reshape(len(z), -1, *self.spatial)


def _part_sites(layout, points):
    """Centres set the origins of dilation. Keep individual sites and attributes."""
    owner = layout["parts"]
    mass, total = part_measure(layout)
    fraction = point_weights(layout) / mass[owner]
    # Canonical input order is contiguous by part. Centre relative to one
    # site so repeated samples of a point give exactly zero spread.
    counts = owner.bincount()
    ref = points[counts.cumsum(0) - counts]
    delta = (points - ref[owner]) * fraction[:, None]
    return fraction, ref.index_add(0, owner, delta), total


def _part_scales(training, name, span, frame):
    spreads, totals = [], []
    for sample, _ in training:
        layout = scaled_layout(sample.map_axes[name], frame)
        fraction, center, total = _part_sites(layout, layout["points"])
        delta = (layout["points"] - center[layout["parts"]]) / span
        spreads.append(fraction @ delta.square().sum(-1) / len(center))
        totals.append(total)
    radius = float(torch.stack(spreads).mean().sqrt())
    values = torch.cat(totals)
    scale = float(values.std(correction=0))
    frame.update(mass_mean=float(values.mean()), mass_std=scale if scale > 1e-12 else 1.)
    return radius if radius > 1e-12 else 1.


class PartIntegral(nn.Module):
    """Learn a response kernel per channel and combine contributions from distinct parts."""

    def __init__(self, options, spec, layouts, sizes, spatial, width, k):
        super().__init__()
        self.options = options
        self.spatial, self.sizes = spatial, sizes
        frame = options["graph_layout"]
        self.d = len(frame["span"])
        query, _ = _locations(spec, layouts, options["features"], [], self.d)
        self.register_buffer("query", source_positions(options, None, query), persistent=False)
        self.width = width
        columns = len(sizes) + 1
        self.shift = nn.Linear(columns, width * self.d)
        nn.init.zeros_(self.shift.weight)
        nn.init.zeros_(self.shift.bias)
        self.amplitude = nn.Sequential(nn.Linear(columns, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
        self.logvar = nn.Parameter(torch.linspace(-1.4, .3, width))
        self.dilation = nn.Parameter(torch.linspace(.2, .8, width))
        self.readout = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.SiLU(), nn.Linear(2 * width, k))

    def _field(self, locations, strength, owner, count, queries):
        # The first channels decay locally, the others carry distant effects.
        delta = queries - locations.unsqueeze(-2)
        distance = delta.square().sum(-1) * (.5 * (-self.logvar).exp())[:, None]
        near, far = distance.chunk(2, dim=2)
        response = torch.cat(((-near).exp(), (1 + far).rsqrt()), dim=2)
        per_part = strength.new_zeros(len(strength), count, self.width, len(queries))
        per_part.index_add_(1, owner, response * strength.unsqueeze(-1))
        total = per_part.sum(1)
        # Twice the sum of products over distinct parts, without an all-pairs array.
        pairs = 2 * (per_part[:, :-1].cumsum(1) * per_part[:, 1:]).sum(1)
        return self.readout(torch.cat((total, pairs), dim=1).transpose(1, 2))

    def forward(self, z, clouds):
        (key, (layout, values)), = clouds.items()
        points = source_positions(self.options, key, layout["points"]).to(z.dtype).double()
        fraction, centers, total = _part_sites(layout, points)
        owner = layout["parts"]
        amount = part_amount(self.options["point_frames"][key], total)
        center = centers[owner]
        offset = (points - center).to(z)
        sites = center.to(z)[:, None] + offset[:, None] * self.dilation.exp()[:, None]
        weights = fraction.to(z)[:, None]
        mass = amount[owner].to(z)[:, None]
        index = owner.to(z.device)

        def evaluate(frames):
            controls = z[frames, None, :].expand(-1, len(owner), -1)
            x = torch.cat((values[frames], controls, mass.expand(len(frames), -1, -1)), -1)
            strength = self.amplitude(x) * weights
            locations = sites + self.shift(x).unflatten(-1, (self.width, self.d))
            block = max(1, (1 << 20) // locations.numel())

            def integrate(p, a, q):
                return self._field(p, a, index, len(centers), q)

            if block >= len(self.query):
                return integrate(locations, strength, self.query)
            return torch.cat([recompute(integrate, locations, strength, q) for q in self.query.split(block)], 1)

        y = independent_frames(evaluate, torch.arange(len(z), device=z.device), self.width * self.d, (len(owner),))
        return y.transpose(1, 2).reshape(len(z), -1, *self.spatial)
