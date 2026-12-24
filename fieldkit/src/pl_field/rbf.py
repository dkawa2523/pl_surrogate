"""Gaussian kernel ridge regression of small operating tables on fixed supports."""

import math

import torch
from torch import nn

from .transforms import fixed_support, standardized_channel, support_mask


def validate_rbf(options, spec):
    lengths = options.get("length_scale", 1.0)
    if not isinstance(lengths, list):
        lengths = [lengths] * len(options["features"])
    if len(lengths) != len(options["features"]) or not all(
        type(x) in (float, int) and math.isfinite(x) and x > 0
        for x in [*lengths, options.get("ridge", 1e-6)]
    ):
        raise ValueError("rbf requires positive ridge and length_scale per selected feature")
    weights = options.get("physics_weights")
    if any(weights.values() if weights is not None else (t.get("weight", 0) for t in spec["physics"])):
        raise ValueError("rbf fits observations only, use physics_weights={} for diagnostics")


def prepare_rbf(options, data, spec):
    support = fixed_support(options, data, spec)
    options["matrix_shape"] = [len(data["train"]), int(support.sum())]


class RBF(nn.Module):
    def __init__(self, options, shape, spec):
        super().__init__()
        self.spec = spec
        self.logs = options.get("log_targets", [])
        self.spatial = options.get("spatial", [])
        self.length = torch.tensor(options.get("length_scale", 1.0), dtype=torch.float64)
        self.ridge = options.get("ridge", 1e-6)
        n, size = options["matrix_shape"]
        self.register_buffer("support", torch.empty(shape[1:], dtype=torch.bool))
        pixels = shape[2] * shape[3]
        self.sizes = [pixels if k in self.spatial else 1 for k in options["features"]]
        self.register_buffer("centers", torch.empty(n, sum(self.sizes), dtype=torch.float64))
        self.register_buffer("mean", torch.empty(size, dtype=torch.float64))
        self.register_buffer("coeff", torch.empty(n, size, dtype=torch.float64))

    def encode(self, sample, stats):
        values = []
        for i, key in enumerate(sample.names):
            x = standardized_channel(
                sample, stats, i, key, vector=key not in self.spatial, logs=self.log_features
            )
            values.append(x.flatten())
        return torch.cat(values)

    def _kernel(self, z):
        if not self.spatial:
            delta = (z[:, None] - self.centers) / self.length
            return torch.exp(-0.5 * delta.square().sum(-1))
        # Each map contributes one RMS distance, independent of the number of pixels.
        d2 = z.new_zeros(len(z), len(self.centers))
        for a, b, length in zip(
            z.split(self.sizes, 1), self.centers.split(self.sizes, 1), self.length.expand(len(self.sizes))
        ):
            # Subtract before squaring. Large common map patterns can swamp
            # the inter-case differences in a dot-product distance matrix.
            distances = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
            d2 += distances.square() / (a.shape[1] * length.square())
        return torch.exp(-0.5 * d2)

    def fit(self, training, stats):
        self.support = support_mask(training[0][0], self.spec)
        for row, (sample, _) in zip(self.centers, training):
            row.copy_(self.encode(sample, stats))
        gram = self._kernel(self.centers)
        gram.diagonal().fill_(1.0 + self.ridge)
        factor = torch.linalg.cholesky(gram)
        start, total = 0, 0.0
        for i, k in enumerate(self.spec["targets"]):
            values = torch.stack([y[k][0, self.support[i]] for _, y in training])
            scale = stats["scale"][i]
            fields = values.log() - scale.log() if k in self.logs else values / scale
            end = start + fields.shape[1]
            self.mean[start:end] = fields.mean(0)
            fields -= self.mean[start:end]
            coeff = torch.cholesky_solve(fields, factor)
            self.coeff[:, start:end] = coeff
            total += (fields * coeff).sum().item()
            start = end
        # At the solution, squared residual plus ridge penalty equals ridge * <Y, alpha>.
        return self.ridge * total / self.coeff.numel()

    def forward(self, sample, stats):
        if not torch.equal(support_mask(sample, self.spec), self.support):
            raise ValueError(f"{sample.id}: rbf requires the training target masks")
        values = self.mean + self._kernel(self.encode(sample, stats)[None])[0] @ self.coeff
        result = {}
        start = 0
        for i, k in enumerate(self.spec["targets"]):
            active = self.support[i]
            count = int(active.sum())
            a = values[start : start + count]
            start += count
            scale = stats["scale"][i]
            physical = (a + scale.log()).exp() if k in self.logs else a * scale
            if not torch.isfinite(physical).all() or (k in self.logs and (physical <= 0).any()):
                raise FloatingPointError(f"{k}: rbf prediction outside numeric range")
            # Off-support values have no regression coefficients. A numerical fill
            # would give spurious values to pointwise physics and crossing stencils.
            field = physical.new_full(sample.shape, float("nan"))
            field[0, active] = physical
            result[k] = field
        return result
