"""One-step operator for driven fields on a periodic grid."""

import math

import torch
from torch import nn

from .data import feature_names


def check_settings(options, signature, ndim, built):
    if ndim > 2 or signature.get("forecast_start") != "origin":
        raise ValueError("periodic_step needs a fixed 1D/2D grid and origin_time with forecast_start=origin")
    try:
        feature_names(options.get("initial_features"), options["features"])
    except ValueError as exc:
        raise ValueError(f"periodic_step initial_features: {exc}") from exc
    if built:
        step = options.get("time_step")
        frames = options.get("max_frames")
        if type(step) not in (float, int) or not math.isfinite(step) or step <= 0:
            raise ValueError("periodic_step needs the fitted time_step")
        if type(frames) is not int or frames < 2:
            raise ValueError("periodic_step needs the fitted max_frames")


def fit_clock(options, training):
    clocks = [s.t for s, _ in training if len(s.t) > 1]
    # Estimate the common physical step from the best resolved full span.
    t = min(clocks, key=lambda v: math.ulp(float(v.abs().max())) / (len(v) - 1))
    options["time_step"] = float(t[-1] - t[0]) / (len(t) - 1)
    options["max_frames"] = max(map(len, clocks))


def check_step(step, sample):
    tol = 2 * math.ulp(float(sample.t.abs().max()))
    dt = sample.t.diff()
    if tol >= step / 4 or not torch.allclose(dt, dt.new_full(dt.shape, step), rtol=1e-7, atol=tol):
        raise ValueError(f"{sample.id}: periodic_step needs the training time step from origin_time")


def check_history(options, sample):
    if len(sample.t) > options["max_frames"]:
        raise ValueError(f"{sample.id}: periodic_step exceeds the trained horizon")
    check_step(options["time_step"], sample)
    for name in options["initial_features"]:
        field = sample.raw[name]
        if not torch.equal(field, field[:1].expand_as(field)):
            raise ValueError(f"{sample.id}: initial feature {name} must be constant in time")


class PeriodicStep(nn.Module):
    """Advance the normalized field. Use no future labels or absolute positions."""

    def __init__(self, features, initial, outputs, width, shape, conv, history):
        super().__init__()
        self.history = history
        self.initial = [features.index(k) for k in initial]
        self.drives = [i for i, k in enumerate(features) if k not in initial]
        self.start = conv(len(initial), outputs, 1)
        n = outputs + len(self.drives)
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

    def frames(self, columns, shape):
        # Align before casting and design comparison. A change at t affects t+1 onwards.
        aligned = columns[0].new_zeros((shape[0], len(columns), *shape[1:]))
        for pos, index in enumerate(self.initial):
            aligned[0, pos] = columns[index][0]
        for pos, index in enumerate(self.drives, len(self.initial)):
            aligned[1:, pos] = columns[index]
        return aligned

    def _step(self, frames, _dt, state):
        axes = tuple(range(2, frames.ndim))
        weights = torch.view_as_complex(self.kernel)
        split = len(self.initial)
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
