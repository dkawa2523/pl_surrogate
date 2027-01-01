"""Neural regression in training-only input and output subspaces on fixed supports."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import check_keys
from .grid import space_weights, widths
from .projection import map_modes, project_maps, snapshot_modes
from .transforms import (fit_fields, fixed_support, normalize_fields, physical_fields,
                         standardized_channel, support_mask, support_weights)


def validate_pod(options, spec):
    if "profile_step" in options:
        if sum(k in spec["grid"] for k in "xyz") != 2:
            raise ValueError("profile_step requires a 2D grid")
        step = options["profile_step"]
        check_keys(step, {"field", "axis", "side", "position_term"}, "profile_step")
        if step.get("position_term", "difference") not in ("difference", "deviation"):
            raise ValueError("profile_step position_term must be difference or deviation")
        if (step.get("field") not in list(spec["targets"]) or step.get("axis") not in ("x", "y")
                or step.get("side") not in ("low", "high") or "linear_axis" not in options):
            raise ValueError("profile_step needs a field, axis x/y, side low/high and a linear_axis")
        if options.get("variable_projection"):
            raise ValueError("profile_step uses joint gradient training")
    if type(options.get("variable_projection", False)) is not bool:
        raise ValueError("variable_projection must be boolean")
    if options.get("variable_projection") and "ridge" not in options:
        raise ValueError("variable_projection needs a positive ridge")
    weights = options.get("feature_weights", {})
    check_keys(weights, options["features"], "feature_weights")
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0
               for v in [*weights.values(), options.get("ridge", 1)]):
        raise ValueError("POD ridge and feature_weights must be positive")
    if "linear_axis" in options and not isinstance(options["linear_axis"], str):
        raise ValueError("linear_axis must name a scalar condition")


def prepare_pod(options, data, spec):
    # Each decomposition limits this request to its numerically supported rank.
    options.setdefault("rank", 16)
    if options.get("feature_weights") or any(k in options for k in ("input_rank", "linear_axis", "ridge")):
        prepare_branch(options, data, spec)
        return "coefficients"
    for s, y in data["train"]:
        if y.keys() != spec["targets"].keys() or not all(
            torch.isfinite(v[s.requested]).all() for v in y.values()
        ):
            raise ValueError("POD requires complete training fields")
    return "field"


def prepare_branch(options, data, spec):
    fixed_support(options, data, spec)
    if options.get("variable_projection") and options.get("batch_size", len(data["train"])) < len(data["train"]):
        raise ValueError("variable_projection needs a full batch, use microbatch to split the gradient")
    maps = options["spatial"]
    axis = options.get("linear_axis")
    if axis is not None and (axis not in options["features"] or axis in maps):
        raise ValueError("linear_axis must name a selected scalar condition")
    if axis and len(options["features"]) == 1:
        raise ValueError("linear_axis needs other inputs to condition the response")
    if "profile_step" in options:
        from .profile import paired_levels

        paired_levels(options, data["train"])
        coord = torch.tensor(spec["grid"][options["profile_step"]["axis"]], dtype=torch.float64)
        if not torch.allclose(coord.diff(), coord.diff()[0].expand_as(coord.diff()), atol=0):
            raise ValueError("profile_step needs uniform spacing along the profile")
    if "input_rank" in options and not maps:
        raise ValueError("input_rank requires an input map")
    if (options.get("loss", "mse") != "mse" or options.get("loss_scales")
            or options.get("gradient_length") or options.keys() & {"loss_measure", "loss_space", "loss_average"}):
        raise ValueError("the reduced branch fits normalized POD coefficients by MSE")


def field_basis(training, spec, stats, weighted, rank):
    sample = training[0][0]
    targets = spec["targets"]
    fields = torch.cat([torch.stack([y[k][s.requested] for k in targets], dim=1) for s, y in training])
    y = normalize_fields(fields, stats).flatten(1)
    # Center differences so identical snapshots give exactly zero variance.
    origin = y[0].clone()
    y.sub_(origin)
    root = None
    if weighted:
        area = space_weights(spec, *sample.axes.values())
        root = (area / area.sum()).sqrt().flatten().repeat(len(targets))
        intervals = [widths(s.t[s.requested]) for s, _ in training]
        time = torch.cat([v / v.sum() for v in intervals])
        center = (time @ y) / time.sum()
        data = (y - center) * time[:, None].sqrt() * root
    else:
        center = y.mean(0)
        data = y - center
    _, singular, vectors = torch.linalg.svd(data, full_matrices=False)
    # Null-space vectors are arbitrary, even for an unweighted basis.
    threshold = max(data.shape) * torch.finfo(data.dtype).eps * singular[0]
    rank = min(rank, int((singular > threshold).sum()))
    if rank == 0:
        raise ValueError("POD needs variation between training fields")
    return center + origin, vectors[:rank] / root if root is not None else vectors[:rank]


def _channels(s, stats, options, names, scalar):
    return torch.cat([
        standardized_channel(s, stats, options, s.names.index(k), k, vector=scalar).flatten()
        * options.get("feature_weights", {}).get(k, 1.0)
        for k in names
    ])


def build_branch(options, shape, spec, training, stats):
    """Determine the retained ranks and decoder before creating the trainable layers."""
    area = None
    if training is not None:
        first = training[0][0]
        support = support_mask(first, spec)
        area = space_weights(spec, *first.axes.values()) if options.get("weighted") else torch.ones_like(
            support[0], dtype=torch.float64
        )
        w = support_weights(area, support)
        fields = torch.empty(len(training), len(w), dtype=torch.float64)
        start = 0
        for i, (key, mask) in enumerate(zip(spec["targets"], support)):
            end = start + int(mask.sum())
            values = torch.stack([y[key][0, mask] for _, y in training])
            scale = stats.get("fit_scale", stats["scale"])[i]
            fields[:, start:end] = (values - stats["offset"][i]) / scale
            start = end
        center, basis, coefficients = snapshot_modes(fields, options["rank"], w)
        del fields
        options["rank"] = len(basis)
        options["active"] = len(center)
        # Keep the first Adam step from exciting weak modes at full strength.
        gain = coefficients.square().mean(0).sqrt()
    else:
        coefficients = None
        support = torch.empty(shape[1:], dtype=torch.bool)
        center = torch.empty(options["active"])
        basis = torch.empty(options["rank"], len(center))
        gain = torch.empty(len(basis))
    buffers = dict(support=support, gain=gain, center=center, basis=basis)
    maps = options["spatial"]
    if maps:
        z = torch.stack([_channels(s, stats, options, maps, False) for s, _ in training]) if training else None
        pixels = math.prod(shape[2:]) * len(maps)
        measure = None
        if area is not None and options.get("weighted"):
            # One frame per case. Keep the fitted per-map scale and feature weights.
            measure = (area / area.sum()).flatten().repeat(len(maps)) / len(maps)
        mean, modes, coupling = map_modes(
            z, training, options, spec, stats, pixels,
            weighted=options.get("weighted", False), scaled_maps=len(maps), measure=measure,
        )
        buffers.update(map_mean=mean, projection=modes, coupling=coupling)
    if "linear_axis" in options:
        if training is None:
            knots = torch.empty(options["levels"])
        else:
            knots = torch.cat([
                _channels(s, stats, options, [options["linear_axis"]], True) for s, _ in training
            ]).unique()
            if len(knots) < 2:
                raise ValueError("linear_axis needs at least two training levels")
            if options.get("precision") == "float32" and (knots.float().diff() <= 0).any():
                raise ValueError("linear_axis levels coincide in float32, use float64")
            options["levels"] = len(knots)
        buffers["knots"] = knots
    model = PODBranch(options, spec, buffers, coefficients)
    if training is not None and model.step is not None:
        model.step.prepare(options, support, training, area)
    return model


class PODBranch(nn.Module):
    """A learned branch with a fixed POD decoder, optionally linear between knots."""

    support: torch.Tensor
    gain: torch.Tensor
    center: torch.Tensor
    basis: torch.Tensor

    def __init__(self, options, spec, buffers, coefficients: torch.Tensor | None):
        super().__init__()
        self.spec = spec
        self.options = options
        self.coefficients = coefficients
        self.maps = options["spatial"]
        self.scalars = [k for k in options["features"] if k not in self.maps]
        self.axis = self.scalars.index(options["linear_axis"]) if "linear_axis" in options else None
        for key, value in buffers.items():
            self.register_buffer(key, value)
        width = options.get("width", 24)
        n = len(self.scalars) + options.get("input_rank", 0) - int(self.axis is not None)
        self.hidden = nn.Sequential(nn.Linear(n, width), nn.SiLU())
        self.readout = nn.Linear(width, options.get("levels", 1) * options["rank"])
        # Begin at the training mean. Random coefficients of weak modes can
        # make inverse log predictions enormous on the very first update.
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.step = None
        if "profile_step" in options:
            from .profile import ProfileStep

            self.step = ProfileStep(options, spec["targets"])

    def encode(self, s, stats, resolution=None):
        if not torch.equal(support_mask(s, self.spec), self.support.cpu()):
            raise ValueError(f"{s.id}: POD requires the training target masks")
        values = []
        if self.scalars:
            values.append(_channels(s, stats, self.options, self.scalars, True).to(self.center))
        if self.maps:
            z = _channels(s, stats, self.options, self.maps, False).to(self.get_buffer("map_mean"))
            controls = values[0][None] if self.scalars else None
            values.append(project_maps(self, z[None], controls, resolution, direct=controls)[0])
        return torch.cat(values)

    def _features(self, x):
        if self.axis is None:
            return self.hidden(x), None
        knots = self.get_buffer("knots")
        pos = x[:, self.axis].contiguous()
        i = torch.searchsorted(knots, pos).clamp(1, len(knots) - 1)
        # Only the interval is bounded. Extrapolate the slope, never clip the value.
        t = (pos - knots[i - 1]) / (knots[i] - knots[i - 1])
        mix = x.new_zeros(len(pos), len(knots))
        mix.scatter_(1, torch.stack([i - 1, i], 1), torch.stack([1 - t, t], 1))
        return self.hidden(torch.cat([x[:, :self.axis], x[:, self.axis + 1:]], 1)), mix

    def forward(self, x):
        h, mix = self._features(x)
        y = self.readout(h)
        if mix is not None:
            y = (y.reshape(len(x), mix.size(1), -1) * mix[:, :, None]).sum(1)
        return self.gain * y

    def fit_coefficients(self, training, stats):
        """Expose a checkpoint only after the required full-data readout fit."""
        from .optimization import accumulate, gradient_epochs

        if self.coefficients is None:
            raise ValueError("POD coefficient fitting requires training fields")
        n = len(training)
        micro = self.options.get("microbatch", n)
        x = torch.stack([self.encode(s, stats) for s, _ in training])
        y = self.coefficients.to(x)
        project = self.options.get("variable_projection", False)
        if project:
            # Minimize over the linear parameters before differentiating the
            # reduced objective. Only the hidden layers take optimizer steps.
            self.readout.requires_grad_(False)
            self.refit(x, y, self.options["ridge"])

        def loss(indices):
            ids = list(indices)
            return F.mse_loss(self(x[ids]), y[ids])

        def backward(indices, current):
            # Draw pairs once per optimizer update, independently of memory chunks.
            if self.step is not None:
                paired = self.step.loss()
                if not torch.isfinite(paired):
                    raise FloatingPointError("nonfinite profile loss")
                paired.backward()
                current += paired.item() * len(indices) / n
            return accumulate(loss, indices, micro, n, current)

        for progress in gradient_epochs(self, n, backward):
            if project or ("ridge" in self.options and progress["epoch"] == self.options["epochs"]):
                self.refit(x, y, self.options["ridge"])
            yield progress

    @torch.no_grad()
    def refit(self, x, y, ridge):
        h, mix = self._features(x)
        a = torch.cat([h, torch.ones_like(h[:, :1])], 1)
        if mix is not None:
            a = (mix[:, :, None] * a[:, None, :]).flatten(1)
        a = a.double()
        dual = a.size(0) < a.size(1)
        gram = a @ a.T if dual else a.T @ a
        gram.diagonal().add_(ridge)
        target = y.double() / self.gain.double()
        w = torch.linalg.solve(gram, target if dual else a.T @ target)
        if dual:
            w = a.T @ w
        w = w.reshape(-1, h.size(1) + 1, y.size(1)).transpose(1, 2).flatten(0, 1)
        self.readout.weight.copy_(w[:, :-1])
        self.readout.bias.copy_(w[:, -1])
        if self.step is not None:
            self.step.refit(ridge)

    def _decode(self, x):
        y = self.center + self(x[None])[0] @ self.basis
        z = torch.zeros_like(self.support, dtype=y.dtype)
        z[self.support] = y
        return z

    def fields(self, x, stats):
        z = self._decode(x)
        step = self.step
        distance = 0
        if step is not None:
            knots = self.get_buffer("knots")
            edge, inner = (0, 1) if step.low else (-1, -2)
            distance = float((x[self.axis] - knots[edge]) / (knots[edge] - knots[inner]))
            if distance > 0:
                x = x.clone()
                x[self.axis] = knots[edge]
                # Other targets keep their normal extrapolation.
                z[step.index] = self._decode(x)[step.index]
        native = fit_fields(z[None].to(stats["scale"]), stats)
        if step is not None and distance > 0:
            native[:, step.index] = step(native[:, step.index], self.support[step.index].cpu(), distance)
        result = physical_fields(native, self.spec["targets"], stats, self.options)
        return {k: v.masked_fill(~m.cpu(), float("nan")) for (k, v), m in zip(result.items(), self.support)}
