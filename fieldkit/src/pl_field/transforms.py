"""Fit on training trajectories. All field consumers see restored physical units."""

import torch


def input_names(sample):
    return sample.names + (["t"] if sample.signature["timed"] else [])


def _channel(sample, key):
    return sample.t[:, None, None] if key == "t" else sample.raw[key]


def _scale(v):
    std = v.std(unbiased=False)
    return std if std > 1e-12 * v.abs().max() else v.abs().max().clamp_min(1.0)


def statistics(training, targets, scales):
    """Fit one channel at a time, without concatenating full trajectories of all channels."""
    columns = []
    for k in input_names(training[0][0]):
        views = [_channel(s, k) for s, _ in training]
        if all(v.stride()[-2:] == (0, 0) for v in views):
            # Each frame would repeat the same scalar H*W times on this fixed grid.
            views = [v[:, 0, 0] for v in views]
        vals = torch.cat([v.flatten() for v in views])
        columns.append(torch.stack([vals.mean(), _scale(vals), vals.amin(), vals.amax()]))
    result = dict(zip(["in_mean", "in_std", "low", "high"], torch.stack(columns, dim=1)))
    offsets, factors = [], []
    for key in targets:
        observed = [y[key][torch.isfinite(y[key])] for _, y in training if key in y]
        if not any(v.numel() for v in observed):
            if key not in scales:
                raise ValueError(f"{key}: unobserved, set physical_scales and train with physics")
            offsets.append(0.0)
            factors.append(scales[key])
        else:
            vals = torch.cat(observed)
            offsets.append(vals.mean().item())
            factors.append(scales[key] if key in scales else _scale(vals).item())
    result["offset"] = torch.tensor(offsets, dtype=torch.float64)
    result["scale"] = torch.tensor(factors, dtype=torch.float64)
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite training transform; check units and input magnitudes")
    return result


def range_flags(sample, stats):
    tol = stats["in_std"] * 1e-10
    bad = []
    for i, k in enumerate(input_names(sample)):
        z = _channel(sample, k)
        if z.amin() < stats["low"][i] - tol[i] or z.amax() > stats["high"][i] + tol[i]:
            bad.append(k)
    return bad


def standardized(sample, stats, *, vector=False):
    shape = (len(sample.t), 1, 1) if vector else sample.shape
    values = []
    for i, k in enumerate(input_names(sample)):
        v = _channel(sample, k)
        if vector:
            v = v[:, :1, :1]
        values.append(((v - stats["in_mean"][i]) / stats["in_std"][i]).expand(shape))
    return torch.stack(values, dim=1)


def normalize_fields(fields, stats):
    return (fields - stats["offset"][:, None, None]) / stats["scale"][:, None, None]


def physical_fields(pred, targets, stats):
    restored = pred * stats["scale"][:, None, None] + stats["offset"][:, None, None]
    if not torch.isfinite(restored).all():
        raise FloatingPointError("nonfinite physical prediction")
    return dict(zip(targets, restored.unbind(1), strict=True))
