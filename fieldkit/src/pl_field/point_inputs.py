"""Joint point attributes and optional within-part context for spatial operators."""

import numpy as np
import torch
from torch import nn

from .grid import point_weights


def point_groups(names, layouts):
    """Indices into the selected columns, grouped by declared variable support."""
    groups = {}
    for i, key in enumerate(names):
        layout = layouts.get(key)
        if layout and isinstance(layout.get("points"), str):
            groups.setdefault(id(layout), []).append(i)
    return {names[g[0]]: g for g in groups.values()}


def fit_points(options, training, groups):
    """Freeze spatial scales across designs, without fitting a point-to-point correspondence."""
    frames = {}
    for key in groups:
        rows = [s.map_axes[key] for s, _ in training]
        frame = {}
        if options["kind"] == "gnot":
            # Independent source spaces may have different dimensions from the query.
            lo = torch.stack([r["points"].amin(0) for r in rows]).amin(0)
            hi = torch.stack([r["points"].amax(0) for r in rows]).amax(0)
            frame.update(origin=((lo + hi) / 2).tolist(), scale=float((hi - lo).max()) or 1.)
        if "weight_unit" in rows[0]:
            frame["mass"] = float(torch.stack([r["weights"].sum() for r in rows]).mean())
        frames[key] = frame
    options["point_frames"] = frames


def source_positions(options, key, points):
    frame = options.get("graph_layout") or options["point_frames"][key]
    scale = max(frame["span"]) * frame.get("radius", 1.) if "span" in frame else frame["scale"]
    return (points - points.new_tensor(frame["origin"])) / scale


def scaled_layout(layout, frame):
    if "mass" in frame:
        return dict(layout, mass_scale=layout["weights"].new_tensor(frame["mass"]))
    return layout


def part_measure(layout):
    """Per-part totals in the lift's units. Dividing inside each part preserves its own mean."""
    w = point_weights(layout)
    if "parts" in layout:
        owner = layout["parts"]
        mass = w.new_zeros(int(owner.max()) + 1).index_add_(0, owner, w)
    else:
        mass = w.sum().reshape(1)
    scale = layout["mass_scale"] if "mass_scale" in layout else w.sum()
    return mass, mass.log() - scale.log()


def part_amount(frame, total):
    """A part integral standardizes the log measure before rounding to model precision."""
    return (total - frame["mass_mean"]) / frame["mass_std"] if "mass_mean" in frame else total


def comparison_points(options, clouds):
    """Extract positions, values and part weights at the precision used by this predictor."""
    groups = []
    for key, (layout, values) in clouds.items():
        pos = source_positions(options, key, layout["points"]).to(values.dtype).numpy()
        w = point_weights(layout).numpy()
        owner = layout.get("parts")
        owner = owner.numpy() if owner is not None else np.zeros(len(w), dtype=int)
        rows = values.detach().cpu().numpy()
        if not np.isfinite(rows).all() or not np.isfinite(pos).all():
            raise FloatingPointError("nonfinite point input at the predictor's precision")
        total = None
        if "mass_scale" in layout:
            amount = part_amount(options["point_frames"][key], part_measure(layout)[1])
            total = amount.to(values.dtype).double().numpy()
        groups.append((pos, rows, owner, w, total))
    return groups


def coincident_rows(*columns):
    """Indices and run lengths for repeated rows at the encoder's precision."""
    order = np.lexsort(columns)
    if not len(order):
        return order, order
    same = np.ones(len(order) - 1, dtype=bool)
    for column in columns:
        x = column[order]
        same &= x[1:] == x[:-1]
    counts = np.diff(np.flatnonzero(np.r_[True, ~same, True]))
    return order[np.r_[same, False] | np.r_[False, same]], counts[counts > 1]


def reduce_frames(rows, reduce):
    """Reuse an exact reduction while a channel is unchanged. Keep every frame."""
    cached = None
    for row in rows:
        if cached is None or not np.array_equal(cached[0], row):
            cached = row, reduce(row)
        yield cached[1]


def exact_weights(weights):
    """Drop a common binary denominator, retaining even one-bit differences."""
    ratios = [w.as_integer_ratio() for w in weights.tolist()]
    scale = max((d for _, d in ratios), default=1)
    return [n * (scale // d) for n, d in ratios]


class PointLift(nn.Module):
    """Combine attributes before spatial reduction. Part labels only index weighted means."""

    def __init__(self, layout, d, columns, width):
        super().__init__()
        self.by_part = "parts" in layout
        self.total = self.by_part or "weight_unit" in layout
        size = d + columns
        self.encode = nn.Sequential(nn.Linear(size, width), nn.GELU())
        inputs = size + width
        self.combine = nn.Sequential(nn.Linear(inputs * (1 + self.by_part) + self.total, width),
                                     nn.GELU(), nn.Linear(width, width))

    def forward(self, values, layout, positions):
        pos = positions.to(values).expand(len(values), -1, -1)
        local = torch.cat([pos, values], -1)
        point = torch.cat([local, self.encode(local)], -1)
        features = [point]
        if self.total:
            mass, total = part_measure(layout)
            if self.by_part:
                owner = layout["parts"]
                fraction = (point_weights(layout) / mass[owner]).to(values)
                index = owner.to(values.device)
                pooled = point.new_zeros(len(values), len(mass), point.size(-1))
                pooled.index_add_(1, index, point * fraction[:, None])
                features.append(pooled.index_select(1, index))
                total = total[owner]
            features.append(total.to(values)[None, :, None].expand(len(values), point.size(1), -1))
        return self.combine(torch.cat(features, -1))
