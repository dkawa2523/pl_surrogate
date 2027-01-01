"""Gaussian kernel ridge regression of small operating tables on fixed supports."""

import math

import torch
from torch import nn

from .grid import map_shape, space_weights, tensor_weights
from .projection import snapshot_modes
from .transforms import fixed_support, source_widths, standardize, standardized_channel, support_mask, support_weights


def validate_rbf(options):
    if "affine_input" in options:
        key = options["affine_input"]
        if key not in options["features"] or key in options.get("log_features", ()) or options.get("log_targets"):
            raise ValueError("affine_input requires a selected feature and no log of that feature or the outputs")
    lengths = options.get("length_scale", 1.0)
    if not isinstance(lengths, list):
        lengths = [lengths] * len(options["features"])
    if len(lengths) != len(options["features"]) or not all(
        type(x) in (float, int) and math.isfinite(x) and x > 0
        for x in [*lengths, options.get("ridge", 1e-6)]
    ):
        raise ValueError("rbf requires positive ridge and length_scale per selected feature")


def prepare_rbf(options, data, spec):
    support = fixed_support(options, data, spec)
    if options["spatial"]:
        options["center_maps"] = True
    if options.get("weighted") and not options["spatial"] and "rank" not in options:
        raise ValueError("weighted rbf requires a map or output rank")
    options["matrix_shape"] = [len(data["train"]), int(support.sum())]
    if "rank" in options:
        n, size = options["matrix_shape"]
        if n < 2:
            raise ValueError("rbf rank requires at least two training cases")
        options["rank"] = min(options["rank"], n - 1, size)


class RBF(nn.Module):
    def __init__(self, options, shape, spec, layouts):
        super().__init__()
        self.spec = spec
        self.options = options
        self.logs = options.get("log_targets", [])
        self.spatial = options.get("spatial", [])
        self.length = torch.tensor(options.get("length_scale", 1.0), dtype=torch.float64)
        self.ridge = options.get("ridge", 1e-6)
        n, size = options["matrix_shape"]
        self.register_buffer("support", torch.empty(shape[1:], dtype=torch.bool))
        self.sizes = [math.prod(map_shape(layouts[k]) if k in layouts else shape[2:])
                      if k in self.spatial else 1 for k in options["features"]]
        self.map_scale = {}
        if options.get("weighted"):
            # map_layouts shares the same axes across all columns on a source.
            scales = {}
            for key in self.spatial:
                source = layouts.get(key)
                if id(source) not in scales:
                    if source is None:
                        axes = (self.length.new_tensor(spec["grid"][k]) for k in "xyz" if k in spec["grid"])
                        area = space_weights(spec, *axes)
                    else:
                        area = tensor_weights(*source_widths(spec, key, source))
                    scales[id(source)] = (area / area.mean()).sqrt()
                self.map_scale[key] = scales[id(source)]
        self.affine = options.get("affine_input")
        width = sum(n for key, n in zip(options["features"], self.sizes) if key in self.spatial)
        self.register_buffer("map_center", self.length.new_empty(width) if options.get("center_maps") else None)
        self.register_buffer("centers", torch.empty(n, sum(self.sizes), dtype=torch.float64))
        self.register_buffer("mean", torch.empty(size, dtype=torch.float64))
        rank = options.get("rank")
        self.register_buffer("basis", self.mean.new_empty(rank, size) if rank else None)
        self.register_buffer("coeff", self.mean.new_empty(n, rank or size))

    def encode(self, sample, stats):
        if not torch.equal(support_mask(sample, self.spec), self.support):
            raise ValueError(f"{sample.id}: rbf requires the training target masks")
        values = []
        start = 0
        for i, key in enumerate(sample.names):
            if key in self.spatial:
                raw = sample.raw[key]
                end = start + self.sizes[i]
                center = self.map_center[start:end].view_as(raw) if self.map_center is not None else None
                x = standardize(raw, stats, self.options, i, key, sample.id, center=center)
                start = end
            else:
                x = standardized_channel(sample, stats, self.options, i, key, vector=True)
            if key in self.map_scale:
                x = x * self.map_scale[key]
            values.append(x.flatten())
        return torch.cat(values)

    def _kernel(self, z):
        if not self.spatial and self.affine is None:
            delta = (z[:, None] - self.centers) / self.length
            return torch.exp(-0.5 * delta.square().sum(-1))
        # Each map contributes one RMS distance, independent of the number of pixels.
        d2 = z.new_zeros(len(z), len(self.centers))
        response = None
        for key, a, b, length in zip(
            self.options["features"], z.split(self.sizes, 1), self.centers.split(self.sizes, 1),
            self.length.expand(len(self.sizes)),
        ):
            if key == self.affine:
                # The origin is the training mean at each site. Keep the intercept.
                response = 1 + (a @ b.T) / (a.shape[1] * length.square())
                continue
            # Subtract before squaring. Large common map patterns can swamp
            # the inter-case differences in a dot-product distance matrix.
            distances = torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist")
            d2 += distances.square() / (a.shape[1] * length.square())
        kernel = torch.exp(-0.5 * d2)
        return kernel if response is None else kernel * response

    def fit(self, training, stats):
        self.support = support_mask(training[0][0], self.spec)
        if self.map_center is not None:
            # Store the fitted offsets alongside the other arrays, outside JSON.
            self.map_center = stats.pop("map_center")
        for row, (sample, _) in zip(self.centers, training):
            row.copy_(self.encode(sample, stats))
        gram = self._kernel(self.centers)
        gram.diagonal().add_(self.ridge)
        factor = torch.linalg.cholesky(gram)
        # Only a joint output basis needs all right-hand sides at once.
        snapshots = self.mean.new_empty(len(training), len(self.mean)) if self.basis is not None else None
        start, total = 0, 0.0
        for i, k in enumerate(self.spec["targets"]):
            values = torch.stack([y[k][0, self.support[i]] for _, y in training])
            scale = stats["scale"][i]
            fields = values - scale.log() if k in self.logs else values / scale
            end = start + fields.shape[1]
            if snapshots is None:
                self.mean[start:end] = fields.mean(0)
                fields -= self.mean[start:end]
                coeff = torch.cholesky_solve(fields, factor)
                self.coeff[:, start:end] = coeff
                total += (fields * coeff).sum().item()
            else:
                snapshots[:, start:end] = fields
            start = end
        if snapshots is not None:
            weight = 1 / len(self.mean)
            if self.options.get("weighted"):
                weight = support_weights(space_weights(self.spec, *training[0][0].axes.values()), self.support)
            self.mean, self.basis, z = snapshot_modes(snapshots, self.options["rank"], weight)
            self.options["rank"] = len(self.basis)
            self.coeff = torch.cholesky_solve(z, factor)
            total = (z * self.coeff).sum().item()
        # At the solution, squared residual plus ridge penalty equals ridge * <Y, alpha>.
        return self.ridge * total / self.coeff.numel()

    def fields(self, x, stats):
        z = self._kernel(x[None])[0] @ self.coeff
        values = self.mean + (z @ self.basis if self.basis is not None else z)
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
            field = physical.new_full((1, *active.shape), float("nan"))
            field[0, active] = physical
            result[k] = field
        return result
