"""Spatial and temporal quadrature. Invalid predictions never reduce error."""

import math
from collections import defaultdict

import torch

from .grid import space_weights, widths


def errors(spec, sample, fields, truth):
    area = space_weights(spec, sample.x, sample.y)
    weights = widths(sample.t)[:, None, None] * area
    report = {}
    for name, ref in truth.items():
        valid = torch.isfinite(ref)
        if not valid.any():
            continue
        delta = fields[name] - ref
        diff = delta[valid]
        if not torch.isfinite(diff).all():
            raise ValueError(f"{name}: nonfinite error")
        w = weights[valid]
        w = w / w.sum()
        idx = torch.nonzero(valid)[diff.abs().argmax()]
        frames = []
        for i, time in enumerate(sample.t):
            m = valid[i]
            if m.any():
                mse = (area[m] * delta[i, m].square()).sum() / area[m].sum()
                frames.append(
                    {"time": float(time), "rmse": math.sqrt(mse.item()), "count": int(m.sum())}
                )
        report[name] = dict(
            unit=spec["targets"][name],
            count=len(diff),
            rmse=math.sqrt((diff.square() * w).sum().item()),
            mae=(diff.abs() * w).sum().item(),
            bias=(diff * w).sum().item(),
            max_abs=diff.abs().max().item(),
            worst_tyx=[float(axis[j]) for axis, j in zip((sample.t, sample.y, sample.x), idx)],
            frames=frames,
        )
    return report


def summarize(reports):
    by_name = defaultdict(list)
    for r in reports:
        for name, v in r.items():
            by_name[name].append(v)
    result = {}
    for k, vs in by_name.items():
        result[k] = dict(
            unit=vs[0]["unit"],
            cases=len(vs),
            count=sum(v["count"] for v in vs),
            rmse=math.sqrt(sum(v["rmse"] ** 2 for v in vs) / len(vs)),
            mae=sum(v["mae"] for v in vs) / len(vs),
            max_abs=max(v["max_abs"] for v in vs),
        )
    return result
