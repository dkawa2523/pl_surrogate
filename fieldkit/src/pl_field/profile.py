"""Learn a directed change of profile from paired, adjacent operating levels."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def paired_levels(options, training):
    """Pair only equal conditioning inputs, never neighbouring case IDs."""
    axis = options["linear_axis"]
    if options["spatial"]:
        raise ValueError("profile_step needs scalar conditions")
    other = [k for k in options["features"] if k != axis]
    levels = {}
    for i, (s, _) in enumerate(training):
        value = float(s.raw[axis][0, 0, 0])
        key = tuple(float(s.raw[k][0, 0, 0]) for k in other)
        group = levels.setdefault(value, {})
        if key in group:
            raise ValueError("profile_step needs unique selected conditions")
        group[key] = i
    pairs = []
    if len(levels) >= 2:
        edge, inner = sorted(levels, reverse=options["profile_step"]["side"] == "high")[:2]
        pairs = [(levels[inner][k], i) for k, i in levels[edge].items() if k in levels[inner]]
    if not pairs:
        raise ValueError("profile_step needs matched training cases at the two end levels")
    return pairs


def _segments(mask):
    """Flat indices, with neighbours replicated at *each* end of a valid run."""
    padded = F.pad(mask, (1, 1))
    first = ~padded[:, :-2][mask]
    last = ~padded[:, 2:][mask]
    i = torch.arange(len(first), device=mask.device)
    starts = i[first]
    lengths = i[last] - starts + 1
    position = i - torch.cummax(i * first, 0).values
    return i + (~last).long(), i - (~first).long(), position, starts, lengths


def _baseline(v, segments):
    # Gather equal-length profiles together. Never compute a median across a gap.
    starts, lengths = segments[-2:]
    base = torch.empty_like(v)
    for length in lengths.unique():
        idx = starts[lengths == length, None] + torch.arange(int(length), device=v.device)
        base[:, idx] = v[:, idx].quantile(.5, dim=-1, keepdim=True)
    return base


def _stencil(v, segments, position_term):
    up, down, position = segments[:3]
    a, b = v[:, up], v[:, down]
    local = v if position_term == "deviation" else a - b
    return torch.stack((v, a, b, (position.to(v) + .5) * local), dim=-1)


def _edge_weights(mask, sample, dim, target, weight):
    """Forward differences within the mask, normalized by training gradient energy."""
    index = torch.full_like(mask, -1, dtype=torch.long)
    index[mask] = torch.arange(int(mask.sum()))
    points = index[mask]
    offsets = torch.arange(len(target) // len(points))[:, None] * len(points)
    edges = []
    for axis, coord in ((-1, sample.x), (-2, sample.y)):
        d = -1 if axis == dim else -2
        line = index.movedim(d, -1)
        a, b = line[:, :-1], line[:, 1:]
        valid = (a >= 0) & (b >= 0)
        neighbour = points.clone()
        neighbour[a[valid]] = b[valid]
        step = torch.ones_like(points, dtype=target.dtype)
        step[a[valid]] = coord.diff().expand_as(a)[valid]
        j = (offsets + neighbour).flatten()
        w = (weight + weight[j]) * .5 / step.repeat(len(offsets))[:, None].square()
        energy = (w * (target[j] - target).square()).mean()
        if energy > torch.finfo(target.dtype).eps * w.mean():
            edges.append((j, w / energy))
    return edges


class ProfileStep(nn.Module):
    """Learn a field increment from deviations in the target's training space."""

    def __init__(self, options, targets, support, training, area):
        super().__init__()
        step = options["profile_step"]
        self.index = list(targets).index(step["field"])
        self.dim = -1 if step["axis"] == "x" else -2
        self.low = step["side"] == "low"
        self.position_term = step.get("position_term", "difference")
        width = options.get("width", 24)
        self.hidden = nn.Sequential(nn.Linear(4, width, bias=False), nn.SiLU())
        self.out = nn.Linear(width, 1, bias=False)
        self.register_buffer("scale", torch.ones(4, dtype=torch.float64))
        self.register_buffer("gain", torch.ones((), dtype=torch.float64))
        if training is not None:
            mask = support[self.index].movedim(self.dim, -1)
            segments = _segments(mask)
            k = step["field"]
            source, target = zip(*paired_levels(options, training))
            fields = torch.stack([y[k][0].movedim(self.dim, -1)[mask] for _, y in training])
            # The median is an input reference only. Inference adds the
            # increment to the full field, including its moving baseline.
            start = fields[list(source)]
            x = _stencil(start - _baseline(start, segments), segments, self.position_term).reshape(-1, 4)
            y = (fields[list(target)] - start).reshape(-1, 1)
            scale = x.std(0, correction=0)
            self.scale = torch.where(scale > 0, scale, 1.)
            self.gain = y.std(correction=0)
            if not self.gain or not scale[0]:
                raise ValueError("profile_step needs a varying source profile and a change of shape")
            y = y / self.gain
            w = area.movedim(self.dim, -1)[mask]
            w = (w / w.mean()).repeat(len(source))[:, None]
            edges = _edge_weights(mask, training[0][0], self.dim, y, w)
            self.examples = x / self.scale, y, w, edges

    def loss(self):
        x, y, w, edges = self.examples
        ids = torch.randint(len(y), (min(2048, len(y)),))
        pairs = torch.stack([ids] + [j[ids] for j, _ in edges])
        err = self.out(self.hidden(x[pairs].to(self.scale))) - y[pairs].to(self.scale)
        loss = (w[ids].to(err) * err[0].square()).mean()
        for e, (_, weight) in zip(err[1:], edges):
            loss = loss + (weight[ids].to(err) * (e - err[0]).square()).mean() / len(edges)
        return loss

    @torch.no_grad()
    def refit(self, ridge):
        x, y, w, edges = self.examples
        h = self.hidden(x.to(self.scale)).double()
        y, w = y.to(h), w.to(h)
        gram, rhs = h.T @ (w * h), h.T @ (w * y)
        for j, weight in edges:
            dh = h[j] - h
            weighted = (dh * (weight.to(h) / len(edges))).T
            gram += weighted @ dh
            rhs += weighted @ (y[j] - y)
        gram.diagonal().add_(len(x) * ridge)
        self.out.weight.copy_(torch.linalg.solve(gram, rhs).T)

    def forward(self, field, support, distance):
        # Fail explicitly if close conditioning levels would turn a
        # single request into an effectively unbounded recurrence.
        if not math.isfinite(distance) or distance > 32:
            raise ValueError("profile_step extrapolation exceeds 32 training intervals")
        mask = support.movedim(self.dim, -1)
        segments = _segments(mask)
        values = field.movedim(self.dim, -1)[:, mask]
        for i in range(math.ceil(distance)):
            v = values - _baseline(values, segments)
            h = self.hidden(_stencil(v, segments, self.position_term).to(self.scale) / self.scale)
            delta = (self.out(h).squeeze(-1) * self.gain).to(v)
            values = values + delta * min(1., distance - i)
            if not torch.isfinite(values).all():
                raise FloatingPointError("nonfinite profile extrapolation")
        field = field.clone()
        field.movedim(self.dim, -1)[:, mask] = values
        return field
