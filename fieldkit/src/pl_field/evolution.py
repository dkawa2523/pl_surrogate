"""Driven field evolution from a known origin on a fixed clock."""

import math

import torch
from torch import nn

from .blocks import independent_frames
from .data import feature_names
from .grid import closed_laplacian, widths
from .transforms import normalize_fields, standardized_channel


def check_settings(options, spec, signature, ndim, built):
    kind = options["kind"]
    if signature.get("forecast_start") != "origin":
        raise ValueError(f"{kind} needs origin_time with forecast_start=origin")
    try:
        initial = feature_names(options.get("initial_features"), options["features"])
    except ValueError as exc:
        raise ValueError(f"{kind} initial_features: {exc}") from exc
    if built:
        step = options.get("time_step")
        frames = options.get("max_frames")
        if type(step) not in (float, int) or not math.isfinite(step) or step <= 0:
            raise ValueError(f"{kind} needs the fitted time_step")
        if type(frames) is not int or frames < 2:
            raise ValueError(f"{kind} needs the fitted max_frames")

    if kind == "periodic_step":
        if ndim > 2:
            raise ValueError("periodic_step needs a fixed 1D/2D grid")
        return

    if ("x_edges" not in spec["grid"] or spec.get("measure", "cartesian") != "cartesian"
            or spec.get("masks") or "surface" in spec):
        raise ValueError("diffusion_reaction needs a full Cartesian cell grid with explicit faces")
    units = spec.get("units", {})
    targets = spec["targets"]
    if len(initial) != len(targets) or any(
        unit is None or units.get(name) != unit for name, unit in zip(initial, targets.values())
    ):
        raise ValueError("initial_features must match targets in order and declared units")
    coeff = options.get("diffusivity")
    if not isinstance(coeff, list) or len(coeff) != len(targets) or any(
        not isinstance(k, str) or k not in options["features"] or k in initial or units.get(k) != "m2/s"
        for k in coeff
    ):
        raise ValueError("diffusivity needs one selected m2/s input per target, separate from initial_features")
    ratio = options.get("source_ratio")
    if (not isinstance(ratio, list) or len(ratio) != len(targets)
            or any(type(x) not in (float, int) or not math.isfinite(x) for x in ratio)
            or len({u for u, x in zip(targets.values(), ratio) if x}) != 1):
        raise ValueError("source_ratio needs one number per target and nonzero entries with a common unit")
    if type(options.get("one_step", False)) is not bool:
        raise ValueError("one_step must be boolean")
    if set(options.get("log_features", ())).intersection(initial + coeff):
        raise ValueError("log_features cannot transform initial states or diffusivity")


def fit_clock(options, training):
    clocks = [s.t for s, _ in training if len(s.t) > 1]
    # Estimate the common physical step from the best resolved full span.
    t = min(clocks, key=lambda v: math.ulp(float(v.abs().max())) / (len(v) - 1))
    options["time_step"] = float(t[-1] - t[0]) / (len(t) - 1)
    options["max_frames"] = max(map(len, clocks))


def check_step(options, sample):
    step = options["time_step"]
    tol = 2 * math.ulp(float(sample.t.abs().max()))
    dt = sample.t.diff()
    if tol >= step / 4 or not torch.allclose(dt, dt.new_full(dt.shape, step), rtol=1e-7, atol=tol):
        raise ValueError(f"{sample.id}: {options['kind']} needs the training time step from origin_time")


def check_history(options, sample):
    if len(sample.t) > options["max_frames"]:
        raise ValueError(f"{sample.id}: {options['kind']} exceeds the trained horizon")
    check_step(options, sample)
    for name in options["initial_features"]:
        field = sample.raw[name]
        if not torch.equal(field, field[:1].expand_as(field)):
            raise ValueError(f"{sample.id}: initial feature {name} must be constant in time")

    for name in set(options.get("diffusivity", ())):
        values = sample.raw[name][:-1]
        if values.numel():
            lo, hi = torch.aminmax(values)
            if lo < 0 or hi != lo:
                raise ValueError(f"{sample.id}: diffusivity {name} must be nonnegative and constant per case")
            if hi > 0:
                dtype = torch.float32 if options.get("precision") == "float32" else torch.float64
                factor = hi.to(dtype) * options["time_step"]
                if not torch.isfinite(factor) or factor == 0:
                    raise ValueError(f"{sample.id}: {name} times the step is outside the model precision")


def frames(sample, stats, options):
    """Align the actual model inputs before casting and comparing design alternatives."""
    initial = options["initial_features"]
    coeff = options.get("diffusivity", [])
    drives = [i for i, k in enumerate(sample.names) if k not in initial and k not in coeff]
    k = len(initial)
    z = sample.t.new_zeros((len(sample.t), k + len(drives), *sample.shape[1:]))
    if coeff:
        # Diffusion commutes with the per-component affine map. D stays in m2/s.
        u = torch.stack([sample.raw[name][0] for name in initial])
        z[0, :k] = normalize_fields(u[None], stats)[0]
        for j, name in enumerate(coeff):
            z[1:, j] = sample.raw[name][:-1]
    else:
        for j, name in enumerate(initial):
            z[0, j] = standardized_channel(sample, stats, options, sample.names.index(name), name)[0]
    for j, i in enumerate(drives, k):
        z[1:, j] = standardized_channel(sample, stats, options, i, sample.names[i])
    return z, sample.t - sample.t[0]


class PeriodicStep(nn.Module):
    """Advance the normalized field. Use no future labels or absolute positions."""

    def __init__(self, features, initial, outputs, width, shape, conv, history):
        super().__init__()
        self.history = history
        self.initial_count = len(initial)
        self.start = conv(self.initial_count, outputs, 1)
        n = outputs + len(features) - self.initial_count
        modes = (*shape[:-1], shape[-1] // 2 + 1)
        self.kernel = nn.Parameter(torch.randn(n, outputs + width, *modes, 2) * (.1 / math.sqrt(n)))
        self.mix = conv(width, outputs, 1)
        # Start from a decaying linear step. Learn both mode coupling and forcing response.
        with torch.no_grad():
            nn.init.dirac_(self.start.weight)
            self.start.bias.zero_()
            self.mix.weight.zero_()
            self.mix.bias.zero_()
            self.kernel[:, :outputs].zero_()
            for i in range(outputs):
                self.kernel[i, i, ..., 0] = .65

    def _step(self, frames, _dt, state):
        axes = tuple(range(2, frames.ndim))
        weights = torch.view_as_complex(self.kernel)
        split = self.initial_count
        output = []
        for x in frames.split(1):
            if state is None:
                state = self.start(x[:, :split])
            else:
                z = torch.cat((state, x[:, split:]), dim=1)
                spectrum = torch.fft.rfftn(z, dim=axes)
                mixed = (spectrum[0, :, None] * weights).sum(0, keepdim=True)
                field = torch.fft.irfftn(mixed, s=z.shape[2:], dim=axes)
                linear, a = field.split((self.mix.out_channels, self.mix.in_channels), dim=1)
                # A smooth interaction, quadratic near zero with linear growth for large inputs.
                state = linear + self.mix(a * torch.tanh(a))
            output.append(state)
        return torch.cat(output), state

    def forward(self, z, tau):
        return self.history(self._step, z, tau, self.mix.in_channels + self.mix.out_channels)


class DiffusionReaction(nn.Module):
    """Closed cell transport and one learned local rate in a known source direction."""

    def __init__(self, options, grid, width, stats, history):
        super().__init__()
        self.history = history
        self.width = width
        self.step = options["time_step"]
        self.k = len(options["initial_features"])
        inputs = len(options["features"]) - len(set(options["diffusivity"]))
        self.rate = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
                                  nn.SiLU(), nn.Linear(width, 1))
        # A common physical source must keep its ratios under different output scales.
        source = torch.tensor(options["source_ratio"], dtype=torch.float64)
        if stats is not None:
            direction = source / stats["scale"]
            dtype = torch.float32 if options.get("precision") == "float32" else torch.float64
            direction = (direction / direction.abs().max()).to(dtype)
            if not torch.isfinite(direction).all() or ((source != 0) & (direction == 0)).any():
                raise ValueError("source_ratio cannot be represented at the fitted scales and precision")
            source = direction
        self.register_buffer("direction", source)
        self.axes = [a for a in "xyz" if a in grid]
        self.bound = 0.
        for a in self.axes:
            centers = torch.tensor(grid[a], dtype=torch.float64)
            spacing = centers.diff()
            size = widths(centers, grid[a + "_edges"])
            self.register_buffer(a, spacing, persistent=False)
            self.register_buffer(a + "_width", size, persistent=False)
            self.bound += 2 / float(spacing.min() * size.min())

    def _advance(self, batch, steps):
        u, drive = batch[:, :self.k], batch[:, 2 * self.k:]
        diffusivity = batch[:, self.k:2 * self.k]
        factor = diffusivity * (self.step / steps)

        def change(state):
            lap = sum(closed_laplacian(state, getattr(self, a), getattr(self, a + "_width"), -i)
                      for i, a in enumerate(self.axes, 1))
            features = torch.cat((state, drive), 1).movedim(1, -1)
            # The network predicts a rate in units of one reference change per fitted interval.
            source = (self.rate(features) * self.direction).movedim(-1, 1)
            return factor * lap + source / steps

        for _ in range(steps):
            u = u + change(u + .5 * change(u))
        return u

    def forward(self, z, tau, previous=None):
        initial = z[:1, :self.k]
        if len(z) == 1:
            return initial
        # Constant D per trajectory. Bound the outgoing diffusion weights per substep.
        dmax = float(z[1, :self.k].flatten(1)[:, 0].max().detach())
        required = self.step * self.bound * dmax / .9
        if not math.isfinite(required) or required > 1024:
            raise ValueError("diffusion_reaction needs more than 1024 substeps per interval, reduce the time step")
        steps = max(1, math.ceil(required))
        if previous is not None:
            starts = torch.cat((initial, previous))
            intervals = torch.cat((starts, z[1:]), 1)
            values = independent_frames(lambda x: self._advance(x, steps), intervals, self.width, z.shape[2:])
            return torch.cat((initial, values))

        def advance(frames, _dt, state):
            outputs = []
            for x in frames.split(1):
                state = x[:, :self.k] if state is None else self._advance(torch.cat((state, x), 1), steps)
                outputs.append(state)
            return torch.cat(outputs), state

        return self.history(advance, z, tau, self.width)
