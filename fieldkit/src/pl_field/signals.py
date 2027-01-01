"""Causal features of asynchronous command and observation records. All times in s."""

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from numpy.typing import ArrayLike

from .units import valid_unit

# Decimal event times can round in differences, slopes and integrals.
_LIMIT_RTOL = 1e-12


def _vector(values, label):
    if np.iscomplexobj(values):
        raise ValueError(f"{label}: real values required")
    try:
        v = np.asarray(values, dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label}: expected numbers") from exc
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError(f"{label}: expected a nonempty finite vector")
    return v


def _number(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (float, int, np.integer, np.floating)):
        raise ValueError(f"{label}: expected a number")
    if not np.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"{label}: expected a finite{' positive' if positive else ''} value")
    return float(value)


def _check_keys(obj, allowed, label):
    if not isinstance(obj, dict):
        raise ValueError(f"{label}: expected a mapping")
    if extra := obj.keys() - allowed:
        raise ValueError(f"{label}: unknown keys {extra}")


def _event_times(time, offset, delay, tick):
    # Decimal avoids moving an event at 3 * 0.1 s past a query at 0.3 s.
    if not (offset or delay or tick):
        return time
    shift = Decimal(str(offset)) + Decimal(str(delay))
    step = Decimal(str(tick))
    result = []
    for t in time:
        v = Decimal(str(t))
        if tick:
            v = (v / step).to_integral_value(rounding=ROUND_HALF_UP) * step
        result.append(float(v + shift))
    return np.array(result)


def _elapsed(end, start):
    """Recover short decimal intervals when the clock resolution dominates the limit tolerance."""
    dt = end - start
    ulp = np.spacing(np.maximum(np.abs(end), np.abs(start)))
    for i in np.flatnonzero((dt > 0) & (ulp > dt * _LIMIT_RTOL)):
        dt[i] = float(Decimal(str(end[i])) - Decimal(str(start[i])))
    return dt


def _advance(dt, u, slope, y, tau):
    """Response and its integral for tau*y' + y = u + slope*t over [0, dt]."""
    if not tau:
        return u + slope * dt, (u + slope * dt / 2) * dt
    z = dt / tau
    beta = -np.expm1(-z)
    first = dt - tau * beta
    second = dt**2 / 2 - tau * first
    # Use the series where subtracting similar terms destroys precision.
    small = z < 1e-3
    q = np.minimum(z, 1e-3)
    first = np.where(small, dt * q * (1 / 2 - q / 6 + q * q / 24 - q**3 / 120), first)
    second = np.where(small, dt**2 * q * (1 / 6 - q / 24 + q * q / 120 - q**3 / 720), second)
    return y + (u - y) * beta + slope * first, y * dt + (u - y) * first + slope * second


@dataclass
class _Trace:
    time: np.ndarray  # events in the common clock, after delay
    measured: np.ndarray  # source timestamps for observation age
    drive: np.ndarray  # scheduled command or filtered measurements
    slope: np.ndarray
    output: np.ndarray  # right-hand values at events
    integrals: np.ndarray  # output integral per complete event interval
    cfg: dict
    kind: str
    unit: str | None

    def sample(self, t):
        i = np.searchsorted(self.time, t, side="right") - 1
        early = i < 0
        if early.any() and "initial" not in self.cfg:
            raise ValueError("no available sample at query time, specify initial or move query")
        if "max_energy" in self.cfg and np.any(t > self.time[-1]):
            raise ValueError("query after the energy accounting horizon")
        i = i.clip(min=0)
        dt = np.maximum(0, _elapsed(t, self.time[i]))
        y, area = _advance(dt, self.drive[i], self.slope[i], self.output[i], self.cfg.get("tau", 0))
        return np.where(early, self.cfg.get("initial", 0), y), i, area

    def window_area(self, start, duration, last, tail):
        # Subtracting two lifetime integrals can erase an entire short pulse.
        # Integrate the first fragment locally, then add whole intervals and the tail.
        y, first, _ = self.sample(start)
        offset = _elapsed(start, self.time[first])
        drive = self.drive[first] + self.slope[first] * offset
        end = self.time[np.minimum(first + 1, last)]
        dt = np.where(first == last, duration, _elapsed(end, start))
        _, area = _advance(dt, drive, self.slope[first], y, self.cfg.get("tau", 0))
        area += np.where(first == last, 0, tail)
        for k in np.flatnonzero(last > first + 1):
            area[k] += self.integrals[first[k] + 1:last[k]].sum()
        return area

    def age(self, t):
        i = np.searchsorted(self.time, t, side="right") - 1
        if np.any(i < 0):
            raise ValueError("no timestamp for the initial state")
        age = _elapsed(t, self.measured[i])
        if "max_age" in self.cfg:
            # Do not bridge an unobserved interval with a stale filter state.
            gap = _elapsed(self.time[1:], self.measured[:-1])
            limit = self.cfg["max_age"] * (1 + _LIMIT_RTOL)
            if np.any(age > limit) or np.any(gap[: i.max()] > limit):
                raise ValueError("observation age or gap exceeds max_age, split the trajectory")
        return age


def _samples(record):
    kind = record.get("kind", "command")
    if kind not in ("command", "observed"):
        raise ValueError("kind must be command or observed")
    _check_keys(
        record,
        {"unit", "kind", "time", "value"} | ({"arrival", "valid"} if kind == "observed" else set()),
        "record",
    )
    t = _vector(record.get("time"), "time")
    if np.any(np.diff(t) <= 0):
        raise ValueError("time must be strictly increasing")
    raw = np.asarray(record.get("value"))
    if raw.shape != t.shape:
        raise ValueError("one value required per time")
    samples = {**record, "kind": kind}
    if kind == "observed":
        arrival = _vector(record.get("arrival", t), "arrival")
        if arrival.shape != t.shape or np.any(arrival < t):
            raise ValueError("arrival must match time and not precede measurement")
        if "valid" in samples:
            valid = np.asarray(samples.pop("valid"))
            if valid.shape != t.shape or valid.dtype.kind != "b":
                raise ValueError("valid must be a boolean per observation")
            t, raw, arrival = t[valid], raw[valid], arrival[valid]
        samples["arrival"] = arrival
    samples.update(time=t, value=_vector(raw, "value"))
    return samples


def waveform_inputs(waves):
    """Resolve available samples once for both feature generation and input matching."""
    result = {}
    for name, record in waves.items():
        try:
            result[name] = _samples(record)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    return result


def _arrivals(arrival, cfg):
    return _event_times(arrival, cfg.get("offset", 0), cfg.get("delay", 0), 0)


def observation_events(waves, options, through):
    """Separate known commands and channel metadata from jointly received samples."""
    fixed = waves.copy()
    events = {}
    for name in sorted(waves):
        wave = waves[name]
        if wave["kind"] != "observed":
            continue
        fixed[name] = {k: v for k, v in wave.items() if k not in ("time", "arrival", "value")}
        cfg = options.get("channels", {}).get(name, {})
        arrivals = _arrivals(wave["arrival"], cfg)
        for i in np.flatnonzero(arrivals <= through):
            sample = tuple(float(wave[k][i]) or 0. for k in ("time", "arrival", "value"))
            events.setdefault(float(arrivals[i]), []).append((name, *sample))
    return fixed, sorted(events.items())


def history_waveforms(waves, options, *, through=None):
    """Keep the original recording and, if shorter, its observable part."""
    channels = options.get("channels", {})
    changes = {}
    received = {}
    for name, record in waves.items():
        cfg = channels.get(name, {})
        if record["kind"] == "observed":
            if through is not None:
                available = _arrivals(record["arrival"], cfg) <= through
                if not available.all():
                    received[name] = dict(record, time=record["time"][available],
                                          arrival=record["arrival"][available], value=record["value"][available])
            continue
        if cfg.get("interpolation", "step") != "step":
            continue
        values = record["value"]
        if len(values) < 3:
            continue
        transitions = values[1:-1] != values[:-2]
        if not transitions.all():
            keep = np.r_[True, transitions, True]
            changes[name] = dict(record, time=record["time"][keep], value=values[keep])
    commands = waves | changes if changes else waves
    return commands, commands | received if received else commands


def _trace(record, cfg):
    kind = record["kind"]
    observed = kind == "observed"
    controls = {
        "tick",
        "min",
        "max",
        "min_hold",
        "max_energy",
        "max_slew",
        "interpolation",
    }
    _check_keys(
        cfg,
        {"unit", "kind", "initial", "offset", "delay", "tau"}
        | ({"median", "max_age", "age"} if observed else controls),
        "channel options",
    )
    if cfg.get("kind", kind) != kind:
        raise ValueError("kind does not match channel options")
    for k in cfg.keys() - {"unit", "kind", "age", "interpolation", "median"}:
        _number(cfg[k], k, positive=k in {"tick", "min_hold", "max_age"})
    if cfg.get("delay", 0) < 0 or cfg.get("tau", 0) < 0:
        raise ValueError("delay and tau must be nonnegative")
    t, u = record["time"], record["value"]
    arrival = record.get("arrival", t)
    n = cfg.get("median", 1)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1 or not n % 2:
        raise ValueError("median must be a positive odd number of samples")
    if not isinstance(cfg.get("age", False), bool):
        raise ValueError("age must be boolean")
    if n > 1:
        u = np.array([np.median(u[max(0, i + 1 - n) : i + 1]) for i in range(len(u))])

    offset, tau = cfg.get("offset", 0), cfg.get("tau", 0)
    events = _event_times(arrival, offset, cfg.get("delay", 0), cfg.get("tick", 0))
    intervals = _elapsed(events[1:], events[:-1])
    if not np.isfinite(events).all() or np.any(intervals <= 0):
        raise ValueError("non-increasing arrival times or tick collision")
    mode = cfg.get("interpolation", "step")
    if mode not in ("linear", "step"):
        raise ValueError("interpolation must be step or linear")
    slope = np.zeros_like(u)
    if mode == "linear":
        slope[:-1] = np.diff(u) / intervals

    initial = cfg.get("initial", u[0])
    y = u.copy()
    if tau:
        y[0] = initial
        for i, dt in enumerate(intervals):
            y[i + 1], _ = _advance(dt, u[i], slope[i], y[i], tau)
    _, integrals = _advance(intervals, u[:-1], slope[:-1], y[:-1], tau)
    if not np.isfinite(y).all() or not np.isfinite(integrals).all() or not np.isfinite(slope).all():
        raise ValueError("non-finite realized response")
    if not observed:
        _power_limits(u, slope, intervals, initial, cfg)
    return _Trace(events, _event_times(t, offset, 0, 0), u, slope, y, integrals, cfg, kind, record.get("unit"))


def _power_limits(u, slope, dt, initial, cfg):
    if min(u.min(), initial) < cfg.get("min", -np.inf) or max(u.max(), initial) > cfg.get(
        "max", np.inf
    ):
        raise ValueError("command or initial value outside min/max")
    if "min_hold" in cfg:
        if cfg.get("interpolation") == "linear" or np.any(dt < cfg["min_hold"] * (1 - _LIMIT_RTOL)):
            raise ValueError("min_hold requires step commands with adequate spacing")
    if "max_energy" in cfg:
        if u.min() < 0 or len(dt) == 0:
            raise ValueError("max_energy needs nonnegative power and two or more knots")
        energy = np.sum(dt * (u[:-1] + slope[:-1] * dt / 2))
        if energy > cfg["max_energy"] * (1 + _LIMIT_RTOL):
            raise ValueError("command energy exceeds max_energy")
    if "max_slew" in cfg:
        tau = cfg.get("tau", 0)
        if tau:
            # Propagate y' directly. Subtracting two nearly equal levels
            # and dividing by a short tau loses the slope of a ramp.
            rate = (u[0] - initial) / tau
            peak = abs(rate)
            for i, fraction in enumerate(-np.expm1(-dt / tau)):
                rate += (slope[i] - rate) * fraction
                peak = max(peak, abs(rate))
                if cfg.get("interpolation") != "linear":
                    rate += (u[i + 1] - u[i]) / tau
                    peak = max(peak, abs(rate))
        elif initial != u[0] or np.any(np.diff(u) != 0) and cfg.get("interpolation") != "linear":
            peak = np.inf
        else:
            peak = np.max(np.abs(slope))
        if peak > cfg["max_slew"] * (1 + _LIMIT_RTOL):
            raise ValueError("realized slew exceeds max_slew")


def _pairs(options, key, signals):
    items = options.get(key, [])
    if not isinstance(items, list):
        raise ValueError(f"{key}: expected pairs of channels")
    for pair in items:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or pair[0] == pair[1]
            or any(not isinstance(k, str) or k not in signals for k in pair)
        ):
            raise ValueError(f"{key}: expected two different existing channels")
        yield pair


def declared_signals(signals, options):
    """Apply channel declarations before clipping, pairing or feature construction."""
    _check_keys(
        options,
        {"channels", "windows", "integral", "products", "product_integrals", "exclusive", "relaxations"},
        "signals options",
    )
    if not isinstance(signals, dict):
        raise ValueError("signals must be a mapping")
    channels = options.get("channels", {})
    if not isinstance(channels, dict):
        raise ValueError("channels must be a mapping")
    waves = dict(signals)
    for name, record in waves.items():
        cfg = channels.get(name, {})
        if not isinstance(record, dict) or not isinstance(cfg, dict):
            raise ValueError(f"{name}: expected signal and channel mappings")
        if "unit" in record or "unit" in cfg:
            unit = record.get("unit", cfg.get("unit"))
            if not valid_unit(unit) or cfg.get("unit", unit) != unit:
                raise ValueError(f"{name}: invalid or inconsistent unit")
            if "unit" not in record:
                waves[name] = dict(record, unit=unit)
    return waves


def _traces(signals, options):
    channels = options.get("channels", {})
    _check_keys(channels, set(signals), "channels")
    traces = {}
    for name, record in signals.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", name):
            raise ValueError("channel name must match [A-Za-z_][A-Za-z0-9_-]*")
        try:
            tr = _trace(record, channels.get(name, {}))
            if "max_energy" in tr.cfg and tr.unit != "W":
                raise ValueError("max_energy requires unit W")
            traces[name] = tr
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    for a, b in _pairs(options, "exclusive", traces):
        x, y = traces[a], traces[b]
        if any(z.kind != "command" or z.cfg.get("interpolation") == "linear" for z in (x, y)):
            raise ValueError("exclusive requires two step commands")
        t = np.union1d(x.time, y.time)
        active = []
        for z in (x, y):
            i = np.searchsorted(z.time, t, side="right") - 1
            if i[0] < 0 and "initial" not in z.cfg:
                raise ValueError("exclusive requires an initial level before the first command")
            active.append(np.where(i < 0, z.cfg.get("initial", 0), z.drive[i]) != 0)
        if np.any(active[0] & active[1]):
            raise ValueError(f"exclusive: overlapping commands {a} and {b}")
    return traces


def realize_signals(signals: dict, options: dict) -> dict:
    """Return JSON-ready realized knot values, schedule and response parameters."""
    return _knots(_traces(waveform_inputs(declared_signals(signals, options)), options))


def _knots(traces):
    return {
        name: {
            "time": tr.time.tolist(),
            "value": tr.output.tolist(),
            "unit": tr.unit,
            "kind": tr.kind,
            "drive": tr.drive.tolist(),
            "tau": tr.cfg.get("tau", 0),
            "interpolation": tr.cfg.get("interpolation", "step"),
            "initial": tr.cfg.get("initial"),
        }
        for name, tr in traces.items()
    }


def encode_signals(signals: dict, times: ArrayLike, options: dict) -> dict[str, np.ndarray]:
    """Evaluate causal inputs at the requested physical times, retaining channel names."""
    traces = _traces(waveform_inputs(declared_signals(signals, options)), options)
    features, _ = _features(traces, times, options)
    return features


def known_waveforms(spec, row):
    """Forecasts can use planned commands, but only measurements received by the origin."""
    options = spec.get("signal_options", {})
    waves = declared_signals(row.get("signals", {}), options)
    if "origin_time" not in row or not waves:
        return waves
    channels = options.get("channels", {})
    for name, record in waves.items():
        if record.get("kind") != "observed":
            continue
        cfg = channels.get(name, {})
        t = np.asarray(record["time"], dtype=float)
        arrival = np.asarray(record.get("arrival", t), dtype=float)
        if arrival.shape != t.shape or t.ndim != 1 or not np.isfinite(arrival).all() or np.any(arrival < t):
            raise ValueError(f"{name}: invalid observation arrival")
        known = _arrivals(arrival, cfg) <= row["origin_time"]
        if not known.any():
            raise ValueError(f"{name}: no measurement available at origin")
        clipped = dict(record)
        for key in ("time", "arrival", "value", "valid"):
            if key in record:
                values = np.asarray(record[key])
                if values.shape != t.shape:
                    raise ValueError(f"{name}: require one {key} per sample")
                clipped[key] = values[known].tolist()
        waves[name] = clipped
    return waves


def signal_data(signals, times, options, *, omitted=(), selected=None):
    if omitted:
        # Only absent observations may be omitted. Never relax command constraints.
        channels = {k: v for k, v in options.get("channels", {}).items() if k not in omitted}
        options = {**options, "channels": channels}
        for key in ("products", "product_integrals"):
            options[key] = [p for p in options.get(key, []) if omitted.isdisjoint(p)]
    traces = _traces(signals, options)
    features, skipped = _features(traces, times, options, selected)
    return features, skipped, _knots(traces)


def _relaxation(tr, t, tau):
    """Exact process memory of the realized response, including inter-query events."""
    # h'=(y-h)/tau, actuator y'=(drive-y)/delay_tau, linear drive per interval.
    # Matrix exponential handles equal and nearly equal time constants.
    from scipy.linalg import expm

    actuator = tr.cfg.get("tau", 0)
    if actuator:
        generator = np.array(
            [
                [-1 / tau, 1 / tau, 0, 0],
                [0, -1 / actuator, 1 / actuator, 0],
                [0, 0, 0, 1],
                [0, 0, 0, 0],
            ]
        )

    def step(i, dt, h):
        if not actuator:
            return _advance(dt, tr.drive[i], tr.slope[i], h, tau)[0]
        return expm(dt * generator)[0] @ [h, tr.output[i], tr.drive[i], tr.slope[i]]

    state = [tr.cfg.get("initial", tr.output[0])]
    for i, dt in enumerate(_elapsed(tr.time[1:], tr.time[:-1])):
        state.append(step(i, dt, state[-1]))
    indices = np.searchsorted(tr.time, t, side="right") - 1
    elapsed = _elapsed(t, tr.time[indices.clip(min=0)])
    return np.array(
        [state[0] if i < 0 else step(i, dt, state[i]) for i, dt in zip(indices, elapsed)]
    )


def _product_area(dt, x, y):
    """One interval per row. Each response starts at y0 with drive u + slope*t."""
    lags = sorted({tau for tau in (x[-1], y[-1]) if tau})
    if not lags:
        # The product of affine ramps is quadratic, including for step commands.
        dx, dy = x[1] * dt, y[1] * dt
        return dt * ((x[0] + dx / 2) * (y[0] + dy / 2) + dx * dy / 12)

    # A settled channel is a constant factor. Quadrature noise here can make
    # reordering identical pulses look like a design change.
    area = dt * (x[2] * y[2])
    changing = dt > 0
    for (u, slope, y0, _), other in ((x, y), (y, x)):
        fixed = (slope == 0) & (u == y0)
        if fixed.any():
            area[fixed] = u[fixed] * _advance(dt, *other)[1][fixed]
            changing &= ~fixed
    if not changing.any():
        return area

    # Resolve each transient even when tau << dt. After 40 tau its remaining
    # fraction is below double precision relative to its original amplitude.
    nodes, weights = np.polynomial.legendre.leggauss(32)
    result = np.zeros_like(dt)
    lo = np.zeros_like(dt)
    for tau in [*lags, np.inf]:
        hi = np.minimum(dt, 40 * tau)
        if np.any(hi > lo):
            half = (hi - lo) / 2
            for node, weight in zip(nodes, weights):
                h = lo + half * (1 + node)
                result += half * weight * (_advance(h, *x)[0] * _advance(h, *y)[0])
        lo = hi
    area[changing] = result[changing]
    return area


def _product_integral(a, b, t):
    """Integrate from the first common event interval, independent of the query grid."""
    start = max(a.time[0], b.time[0])
    if t.max() <= start:
        return np.zeros_like(t)
    knots = np.union1d(a.time, b.time)
    knots = knots[(knots >= start) & (knots <= t.max())]
    end = np.maximum(t, start)
    last = np.searchsorted(knots, end, side="right") - 1
    # Complete intervals and each query's own tail, never split at other queries.
    left = np.r_[knots[:-1], knots[last]]
    dt = _elapsed(np.r_[knots[1:], end], left)

    def segment(tr):
        y, i, _ = tr.sample(left)
        slope = tr.slope[i]
        u = tr.drive[i] + slope * _elapsed(left, tr.time[i])
        return u, slope, y, tr.cfg.get("tau", 0)

    area = _product_area(dt, segment(a), segment(b))
    whole = len(knots) - 1
    prefix = np.r_[0., area[:whole].cumsum()]
    # Compensate each addition, including the query tail (TwoSum). Small
    # signed pulses can otherwise disappear between opposite large amounts.
    prev = np.r_[prefix[:-1], prefix[last]]
    total = np.r_[prefix[1:], prefix[last] + area[whole:]]
    delta = total - prev
    error = (prev - (total - delta)) + (area - delta)
    return total[whole:] + (np.r_[0., error[:whole].cumsum()][last] + error[whole:])


def signal_unit(channel, feature, waves):
    """Resolve the unit from the same channel used to form this feature."""
    if channel and channel.count("*") == 1:
        a, b = (waves.get(k, {}).get("unit") for k in channel.split("*"))
        if a is None or b is None:
            return None
        unit = b if a == "1" else a if b == "1" else f"({a})*({b})"
        if not feature:
            return unit
    elif channel in waves:
        unit = waves[channel].get("unit")
        if feature == "age":
            return "s"
        if feature == "value" or feature.startswith(("mean_", "memory_")):
            return unit
    else:
        return None
    if feature == "integral" and unit is not None:
        return {"W": "J", "1": "s"}.get(unit, f"({unit})*s")
    return None


def _features(traces, times, options, selected=None):
    # Retain declared names for input validation without computing unused histories.
    skipped = set()

    def needed(key):
        if selected is None or key in selected:
            return True
        skipped.add(key)
        return False

    t = _vector(times, "query times")
    windows = options.get("windows", [])
    if not isinstance(windows, list):
        raise ValueError("windows must be a list in seconds")
    windows = [_number(w, "window", positive=True) for w in windows]
    if len(set(windows)) != len(windows):
        raise ValueError("duplicate windows")
    starts = {}
    if not isinstance(options.get("integral", False), bool):
        raise ValueError("integral must be boolean")
    relax = options.get("relaxations", [])
    if not isinstance(relax, list):
        raise ValueError("relaxations must be a list of times in seconds")
    relax = [_number(a, "relaxation", positive=True) for a in relax]
    if len(set(relax)) != len(relax):
        raise ValueError("duplicate relaxation time")
    features = {}
    for name, tr in traces.items():
        try:
            value, last, tail = tr.sample(t)
            features[name + ".value"] = value
            if "max_age" in tr.cfg or tr.cfg.get("age"):
                age = tr.age(t)
                if tr.cfg.get("age"):
                    features[name + ".age"] = age
            if options.get("integral") and needed(name + ".integral"):
                features[name + ".integral"] = np.r_[0.0, tr.integrals.cumsum()][last] + tail
            for tau in relax:
                key = f"{name}.memory_{np.format_float_positional(tau, trim='-')}s"
                if needed(key):
                    features[key] = _relaxation(tr, t, tau)
            for w in windows:
                key = f"{name}.mean_{np.format_float_positional(w, trim='-')}s"
                if not needed(key):
                    continue
                if w not in starts:
                    starts[w] = _event_times(t, -w, 0, 0)
                start = np.maximum(starts[w], tr.time[0])
                known = np.maximum(0, _elapsed(t, start))
                if np.any((known == 0) & (t > tr.time[0])):
                    raise ValueError("window below clock resolution, shift the time origin")
                area = tr.window_area(start, known, last, tail)
                if "initial" in tr.cfg:
                    avg = (area + tr.cfg["initial"] * np.maximum(0, w - known)) / w
                else:
                    avg = np.divide(area, known, out=value.copy(), where=known > 0)
                features[key] = avg
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
    for a, b in _pairs(options, "products", traces):
        key = f"{a}*{b}"
        if needed(key):
            features[key] = features[a + ".value"] * features[b + ".value"]
    for a, b in _pairs(options, "product_integrals", traces):
        key = f"{a}*{b}.integral"
        if needed(key):
            features[key] = _product_integral(traces[a], traces[b], t)
    if not all(np.isfinite(v).all() for v in features.values()):
        raise ValueError("non-finite signal features")
    return features, skipped
