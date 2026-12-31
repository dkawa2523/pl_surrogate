"""Joint point attributes and optional within-part context for spatial operators."""
import torch
from torch import nn

from .data import point_weights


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
