"""Neural regression in training-only input and output subspaces on fixed supports."""

import torch
from torch import nn

from .grid import space_weights
from .profile import ProfileStep, paired_levels
from .transforms import fit_fields, fixed_support, physical_fields, standardized_channel, support_mask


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
        paired_levels(options, data["train"])
        coord = torch.tensor(spec["grid"][options["profile_step"]["axis"]], dtype=torch.float64)
        if not torch.allclose(coord.diff(), coord.diff()[0].expand_as(coord.diff()), atol=0):
            raise ValueError("profile_step needs uniform spacing along the profile")
    if "input_rank" in options and not maps:
        raise ValueError("input_rank requires an input map")
    if (options.get("loss", "mse") != "mse" or options.get("loss_scales")
            or options.get("gradient_length") or "loss_measure" in options):
        raise ValueError("the reduced branch fits normalized POD coefficients by MSE")
    weights = options.get("physics_weights")
    if any(weights.values() if weights is not None else (t.get("weight", 0) for t in spec["physics"])):
        raise ValueError("coefficient regression fits data only, use physics_weights={} for diagnostics")


def _modes(gram, rank, floor=0.0):
    values, u = torch.linalg.eigh(gram)
    keep = values > max(floor, values[-1] * torch.finfo(values.dtype).eps * len(values))
    if not keep.any():
        raise ValueError("no resolvable variation between training fields for projection")
    scale = values[keep][-rank:].flip(0).sqrt()
    u = u[:, keep][:, -rank:].flip(1)
    # Fix arbitrary signs so that initial NN weights see consistent coordinates.
    u = u * u[u.abs().argmax(0), torch.arange(len(scale))].sign()
    return u, scale


def _center(x):
    """Center in place. Identical rows must give exactly zero variation."""
    origin = x[0].clone()
    x -= origin
    center = x.mean(0)
    x -= center
    return origin + center


def snapshot_modes(x, rank, weight):
    """Method of snapshots. The Gram matrix is only cases by cases."""
    center = _center(x)
    u, scale = _modes((x * weight) @ x.T, rank)
    return center, (u / scale).T @ x, u * scale


def _products(z, c):
    # First order in the map, second order in the controls. Avoid duplicate products.
    i, j = torch.triu_indices(c.size(1), c.size(1), device=c.device)
    return torch.cat((z, (c[:, :, None] * z[:, None, :]).flatten(1), c[:, i] * c[:, j]), 1)


def project_maps(model, maps, controls):
    z = (maps - model.map_mean) @ model.projection.T
    if model.coupling is not None:
        z = torch.cat((_products(z, controls), controls, torch.ones_like(controls[:, :1])), 1)
        z = z @ model.coupling.T
    return z


def map_modes(x, training, options, spec, stats, pixels):
    """Fit once, or allocate the same buffers for a saved predictor."""
    method = options.get("input_basis", "variance")
    rank = options.get("input_rank", 8)
    if training is None:
        mean = torch.empty(pixels, dtype=torch.float64)
        basis = mean.new_empty(options.get("map_rank", rank), pixels)
        coupling = None
        if method == "interaction":
            c = len(options["interacting"])
            coupling = mean.new_empty(rank, (len(basis) + 1) * (c + 1) + c * (c + 1) // 2)
        return mean, basis, coupling
    scale = 1
    area = pixels
    dtype = torch.float32 if options.get("precision") == "float32" else x.dtype
    if options["kind"] == "pod":
        area //= len(options["spatial"])
    else:
        scale = (x - x.mean(0)).square().mean().sqrt()
        if scale <= torch.finfo(dtype).eps**.5:
            raise ValueError("input map variation lost on the operator grid; check latent_grid")
    if method == "variance":
        mean, basis, _ = snapshot_modes(x, rank, 1 / area)
        basis /= area * scale
        coupling = None
    elif method == "interaction":
        # Use stable spatial coordinates before fitting conditional sensitivities.
        mean = _center(x)
        u, s = _modes(x @ x.T, rank, x.square().sum() * torch.finfo(dtype).eps)
        basis = ((u / s.square()).T @ x) * len(x)**.5
        options["map_rank"] = len(basis)
        controls = _controls(training, options, stats)
        z = _products(x @ basis.T, controls)
        _, weights = response_modes(z, training, options, spec, stats, controls)
        # Preserve geometric distances within the retained subspace. Give
        # geometry and the estimated response equal total training variance.
        direct = weights.new_zeros(len(s), weights.size(1))
        direct[:, :len(s)] = torch.diag(s / s.norm())
        coupling = torch.cat((direct, weights)) / 2**.5
    else:
        mean, basis = response_modes(x, training, options, spec, stats, _controls(training, options, stats))
        coupling = None
    options["input_rank"] = len(basis if coupling is None else coupling)
    return mean, basis, coupling


def _controls(training, options, stats):
    sample = training[0][0]
    indices = [j for j, k in enumerate(sample.names) if k in sample.signature["conditions"]]
    if indices:
        return torch.stack([torch.stack([
            standardized_channel(s, stats, j, s.names[j], vector=True,
                                 logs=options.get("log_features", ()))[0, 0, 0]
            for j in indices]) for s, _ in training])


def response_modes(x, training, options, spec, stats, controls):
    """Reduced-rank regression directions on training maps, conditional on scalar inputs."""
    sample = training[0][0]
    n = len(training)
    mean = _center(x)
    centered = x
    interaction = options["input_basis"] == "interaction"
    dtype = torch.float32 if options.get("precision") == "float32" else x.dtype
    floor = x.square().sum() * torch.finfo(dtype).eps
    # Residualize against available controls. Do not attribute their linear effect to a map.
    if controls is not None:
        center = controls.mean(0)
        q, singular, vt = torch.linalg.svd(controls - center, full_matrices=False)
        keep = singular > singular[0] * torch.finfo(dtype).eps**.5
        q = q[:, keep]
        projected = q.T @ x
        if interaction:
            # Remove the same fitted control trend at inference. Test resolvability
            # against the original product features, before subtracting that trend.
            trend = (vt[keep].T / singular[keep]) @ projected
            offset = mean - center @ trend
        x = x - q @ projected
        if interaction:
            centered = x

    # X = U S V'. The dominant left singular vectors of U'Y select
    # combinations of whitened input scores. Never construct a pixels x pixels matrix.
    u, singular = _modes(x @ x.T, n, floor)
    # Reproject on the label side, too. Small singular values can spoil U's
    # orthogonality to the controls in a snapshot eigendecomposition.
    left = u - q @ (q.T @ u) if controls is not None else u
    area = space_weights(spec, sample.x, sample.y)
    if options.get("loss_measure") == "points" or (
        options["kind"] == "pod" and not options.get("weighted")
    ):
        area = torch.ones_like(area)
    gram = x.new_zeros(u.size(1), u.size(1))
    energy = 0.0
    scales = stats.get("fit_scale", stats["scale"])
    for i, name in enumerate(spec["targets"]):
        values = torch.cat([y[name] for _, y in training])
        active = torch.isfinite(values).all(0)
        if not active.any():
            raise ValueError(f"{name}: response projection needs common observed points")
        y = values[:, active]
        scale = options.get("loss_scales", {}).get(name, scales[i])
        w = area[active]
        y -= y[0].clone()
        y -= y.mean(0)
        y *= (w / w.sum()).sqrt() / scale
        energy += y.square().sum()
        scores = left.T @ y
        gram += scores @ scores.T
    rotation, strength = _modes(gram, options["input_rank"], energy * torch.finfo(x.dtype).eps * n)
    # X^+ U R = V S^-1 R. One inverse factor converts X' U to V.
    basis = ((u / singular.square()) @ rotation).T @ x
    # Normalize on the same distribution seen at inference.
    signs = basis[torch.arange(len(basis)), basis.abs().argmax(1)].sign()
    rms = (centered @ basis.T).square().mean(0).sqrt()
    gain = signs * (strength / strength.norm()) / rms
    basis = basis * gain[:, None]
    if interaction:
        basis = torch.cat((basis, -basis @ trend.T, -basis @ offset[:, None]), 1)
    return mean, basis


class PODBranch(nn.Module):
    """A learned branch with a fixed POD decoder, optionally linear between knots."""

    def __init__(self, options, shape, spec, training, stats):
        super().__init__()
        self.spec = spec
        self.options = options
        self.maps = options["spatial"]
        self.scalars = [k for k in options["features"] if k not in self.maps]
        self.axis = self.scalars.index(options["linear_axis"]) if "linear_axis" in options else None
        self.register_buffer("support", torch.empty(shape[1:], dtype=torch.bool))
        pixels = shape[-2] * shape[-1]
        area = None
        if training is not None:
            first = training[0][0]
            self.support = support_mask(first, spec)
            area = space_weights(spec, first.x, first.y) if options.get("weighted") else torch.ones_like(
                self.support[0], dtype=torch.float64
            )
            w = torch.cat([area[m] / area[m].sum() for m in self.support]) / len(self.support)
            fields = torch.empty(len(training), len(w), dtype=torch.float64)
            start = 0
            for i, (key, mask) in enumerate(zip(spec["targets"], self.support)):
                end = start + int(mask.sum())
                values = torch.stack([y[key][0, mask] for _, y in training])
                scale = stats.get("fit_scale", stats["scale"])[i]
                fields[:, start:end] = (values - stats["offset"][i]) / scale
                start = end
            center, basis, self.coefficients = snapshot_modes(fields, options.get("rank", 16), w)
            del fields
            options["rank"] = len(basis)
            options["active"] = len(center)
            if self.axis is not None:
                knots = torch.stack([self._conditions(s, stats)[self.axis] for s, _ in training]).unique()
                if len(knots) < 2:
                    raise ValueError("linear_axis needs at least two training levels")
                if options.get("precision") == "float32" and (knots.float().diff() <= 0).any():
                    raise ValueError("linear_axis levels coincide in float32, use float64")
                options["levels"] = len(knots)
        else:
            center = torch.empty(options["active"])
            basis = torch.empty(options["rank"], len(center))
            if self.axis is not None:
                knots = torch.empty(options["levels"])
        # Scale each readout by the RMS of that training coefficient. This
        # keeps the first Adam step from exciting weak modes at full strength.
        gain = self.coefficients.square().mean(0).sqrt() if training is not None else torch.empty(len(basis))
        self.register_buffer("gain", gain)
        self.register_buffer("center", center)
        self.register_buffer("basis", basis)
        if self.maps:
            z = torch.stack([self._maps(s, stats) for s, _ in training]) if training else None
            mean, modes, coupling = map_modes(z, training, options, spec, stats, pixels * len(self.maps))
            self.register_buffer("map_mean", mean)
            self.register_buffer("projection", modes)
            self.register_buffer("coupling", coupling)
        if self.axis is not None:
            self.register_buffer("knots", knots)
        width = options.get("width", 24)
        n = len(self.scalars) + options.get("input_rank", 0) - int(self.axis is not None)
        self.hidden = nn.Sequential(nn.Linear(n, width), nn.SiLU())
        self.readout = nn.Linear(width, options.get("levels", 1) * options["rank"])
        # Begin at the training mean. Random coefficients of weak modes can
        # make inverse log predictions enormous on the very first update.
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.step = (ProfileStep(options, spec["targets"], self.support, training, area)
                     if "profile_step" in options else None)

    def _channel(self, s, stats, key, scalar):
        return standardized_channel(
            s, stats, s.names.index(key), key, vector=scalar, logs=self.options.get("log_features", ())
        ).flatten() * self.options.get("feature_weights", {}).get(key, 1.0)

    def _conditions(self, s, stats):
        return torch.cat([self._channel(s, stats, k, True) for k in self.scalars])

    def _maps(self, s, stats):
        return torch.cat([self._channel(s, stats, k, False) for k in self.maps])

    def encode(self, s, stats):
        if not torch.equal(support_mask(s, self.spec), self.support.cpu()):
            raise ValueError(f"{s.id}: POD requires the training target masks")
        values = []
        if self.scalars:
            values.append(self._conditions(s, stats).to(self.center))
        if self.maps:
            z = self._maps(s, stats).to(self.map_mean)
            values.append(project_maps(self, z[None], values[0][None] if self.scalars else None)[0])
        return torch.cat(values)

    def _features(self, x):
        if self.axis is None:
            return self.hidden(x), None
        pos = x[:, self.axis].contiguous()
        i = torch.searchsorted(self.knots, pos).clamp(1, len(self.knots) - 1)
        # Only the interval is bounded. Extrapolate the slope, never clip the value.
        t = (pos - self.knots[i - 1]) / (self.knots[i] - self.knots[i - 1])
        mix = x.new_zeros(len(pos), len(self.knots))
        mix.scatter_(1, torch.stack([i - 1, i], 1), torch.stack([1 - t, t], 1))
        return self.hidden(torch.cat([x[:, :self.axis], x[:, self.axis + 1:]], 1)), mix

    def forward(self, x):
        h, mix = self._features(x)
        y = self.readout(h)
        if mix is not None:
            y = (y.reshape(len(x), mix.size(1), -1) * mix[:, :, None]).sum(1)
        return self.gain * y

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

    def fields(self, s, stats):
        x = self.encode(s, stats)
        z = self._decode(x)
        step = self.step
        distance = 0
        if step is not None:
            edge, inner = (0, 1) if step.low else (-1, -2)
            distance = float((x[self.axis] - self.knots[edge]) / (self.knots[edge] - self.knots[inner]))
            if distance > 0:
                x[self.axis] = self.knots[edge]
                # Other targets keep their normal extrapolation.
                z[step.index] = self._decode(x)[step.index]
        native = fit_fields(z[None].to(stats["scale"]), stats)
        if distance > 0:
            native[:, step.index] = step(native[:, step.index], self.support[step.index].cpu(), distance)
        result = physical_fields(native, self.spec["targets"], stats, self.options)
        return {k: v.masked_fill(~m.cpu(), float("nan")) for (k, v), m in zip(result.items(), self.support)}
