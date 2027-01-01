"""Identify resolved trajectories, keeping reference pairing distinct from fitted history."""

import json
import re
import sys
from hashlib import sha256

import numpy as np

from .geometry import history_assembly, used_materials
from .grid import map_shape, point_sources
from .signals import history_waveforms, observation_events

INPUT_KEYS = {"times", "origin_time", "map_times", "grid", "conditions", "geometry", "signals"}


def input_digest(spec, row, maps, *, legacy=False, ordered_links=False, normalize_zero=True):
    """Hash already resolved sources. Reference matching keeps the original clock and point weights."""
    supplied = {k: row[k] for k in INPUT_KEYS if k in row}
    geometry = supplied.get("geometry", {})
    if not legacy:
        supplied = {k: v for k, v in supplied.items() if v != {}}
        if "parts" in geometry:
            geometry = {k: v for k, v in geometry.items() if v != {}}
            if "materials" in geometry:
                geometry["materials"] = used_materials(geometry)
            supplied["geometry"] = geometry
    if not ordered_links and geometry.get("links"):
        # All supported links are undirected, keyed by a unique pair of part IDs.
        links = []
        for link in geometry["links"]:
            a, b = sorted((link["a"], link["b"]))
            links.append(dict(link, a=a, b=b))
        supplied["geometry"] = dict(geometry, links=sorted(links, key=lambda e: (e["a"], e["b"])))
    scope = {
        k: spec[k] for k in ("grid", "units", "measure", "geometry_units", "drives", "map_grids", "surface") if k in spec
    }
    channels = spec.get("signal_options", {}).get("channels", {})
    scope["channels"] = {k: v for k, v in channels.items() if k in row.get("signals", {})}

    def canonical(value):
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, list):
            return [canonical(v) for v in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    return array_digest(maps, json.dumps(canonical([scope, supplied]), sort_keys=True,
                                        allow_nan=False).encode(), normalize_zero=normalize_zero)


def array_digest(maps, prefix=b"", *, normalize_zero=False, dtype="<f8"):
    """Identify named numeric values independently of their JSON/NPZ transport."""
    digest = sha256(prefix)
    for name in sorted(maps):
        arr = np.asarray(maps[name], dtype=dtype)
        if normalize_zero:
            arr = np.add(arr, 0., order="C")
        digest.update(json.dumps([name, arr.shape]).encode())
        digest.update(np.ascontiguousarray(arr).data)
    return digest.hexdigest()


def legacy_id(row, raw):
    """Only pre-0.2 results relied on derived channels for pairing."""
    digest = sha256(
        json.dumps(
            {k: row[k] for k in INPUT_KEYS if k in row},
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    )
    for k in sorted(raw):
        digest.update(k.encode())
        digest.update(raw[k].numpy().astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def _history_tag(rolling, relative):
    return ("v7" if rolling else "v6") + ("-relative" if relative else "")


def saved_history(info, signature):
    """Only a complete, current history can establish that an input is new."""
    ids = info.get("trajectory_ids")
    if isinstance(ids, list) and all(isinstance(k, str) for k in ids):
        ids = dict.fromkeys(ids)
    if not isinstance(ids, dict) or not ids:
        return {}
    rolling = not signature.get("forecast") and any(
        kind == "observed" for _, kind in signature.get("signals", {}).values()
    )
    tag = _history_tag(rolling, relative_point_weights(info["spec"]))
    pattern = re.compile(tag + r":(seen:)?[0-9a-f]{64}")
    has_full = has_terminal = False
    for key, end in ids.items():
        match = pattern.fullmatch(key)
        if not match:
            return {}
        if match[1]:
            if not rolling:
                return {}
            if end is None:
                has_terminal = True
            elif type(end) not in (int, float) or not abs(end) <= sys.float_info.max:
                return {}
        elif end is None:
            has_full = True
        else:
            return {}
    return ids if has_full and has_terminal == rolling else {}


def inherit_history(history, items):
    """Keep the longest visibility of each input used to fit or select either checkpoint."""
    if not items or (history and next(iter(history)).partition(":")[0] != next(iter(items)).partition(":")[0]):
        raise ValueError("initialize_from requires matching input history versions")
    for key, end in items.items():
        if end is None or key not in history:
            history[key] = end
        elif history[key] is not None:
            history[key] = max(history[key], end)


def _visible_match(spec, row, maps, through, known, record, tag):
    """Match only the query's last prefix. Common starts do not imply equal trajectories."""
    fixed, events = observation_events(row["signals"], spec.get("signal_options", {}), through)
    base = input_digest(spec, dict(row, signals=fixed), maps)
    digest = sha256(base.encode())
    for arrival, samples in events:
        if record is not None:
            # A prefix lasts until the next arrival (exclusive). For a shared
            # prefix any matching run suffices. None denotes no further update.
            key = f"{tag}:seen:" + digest.hexdigest()
            previous = record.get(key, arrival)
            if previous is not None:
                record[key] = max(previous, arrival)
        digest.update(json.dumps(samples, separators=(",", ":")).encode())
    key = f"{tag}:seen:" + digest.hexdigest()
    if record is not None:
        record[key] = None
    return key in known and (known[key] is None or through < known[key])


def relative_point_weights(spec):
    """Case-supplied quadrature arrays whose common scale carries no physical unit."""
    return {cols["weights"] for group, cols in point_sources(spec)
            if "weights" in cols and "weight_unit" not in group}


def _relative_weights(weights):
    """Remove exactly one shared scale without rounding ratios or underflow."""
    # Each positive binary64 value is an odd integer times a power of two.
    # Strip the shared odd factor and keep only differences in exponent.
    mantissa, exponent = np.frexp(weights)
    integer = np.ldexp(mantissa, 53).astype(np.int64)
    shift = np.frexp(integer & -integer)[1] - 1
    integer >>= shift
    exponent += shift
    return np.column_stack((integer // np.gcd.reduce(integer), exponent - exponent[0]))


def trajectory_inputs(spec, row, maps, axes, layouts, t, *, known, record=None, sites=None, transferred=False):
    """Build a training history key, or compare a prediction against a fitted history.

    With a predictor (even without known IDs), return the original trajectory
    for design comparisons. History alone ignores inspection limits, redundant
    step commands and observations unavailable throughout the calculation.
    """
    # Only an actually varying map inherits the calculation clock. A separate
    # observation clock is part of the source, even if its values are constant.
    clocks = dict(row.get("map_times", {}))
    single, repeated = {}, {}
    for name in maps.keys() - clocks.keys():
        a = np.asarray(maps[name])
        if a.ndim != 1 + len(map_shape(layouts.get(name, axes))):
            continue
        if len(a) == len(t) == 1:
            single[name] = a[0]
        elif len(a) == len(t) and all(np.array_equal(frame, a[0]) for frame in a[1:]):
            repeated[name] = a[0]
        else:
            clocks[name] = t.tolist()
    grid = row.get("grid")
    row = {k: v for k, v in row.items() if k in INPUT_KEYS - {"times", "grid"} and v != {}}
    # The default mesh is already part of physical_id. A local map moves with
    # a changed case mesh. A separately sampled input keeps its source mesh.
    if grid and maps.keys() - layouts.keys() and any(grid[k] != spec["grid"][k] for k in axes):
        row["grid"] = grid
    if clocks:
        row["map_times"] = clocks
    if sites:
        maps = maps | sites
    current = maps | single | repeated if single or repeated else maps
    if record is None and not known:
        return input_digest(spec, row, current), "unverified", repeated

    signals = row.get("signals", {})
    rolling = "origin_time" not in row and any(w["kind"] == "observed" for w in signals.values())
    relative = relative_point_weights(spec) & sites.keys() if sites else ()
    tag = _history_tag(rolling, relative)
    if record and not next(iter(record)).startswith(tag + ":"):
        raise ValueError("initialize_from requires matching input history versions")

    # Only history ignores clearance checks, redundant commands and common weight scales.
    history_maps = current
    if relative:
        history_maps = current | {k: _relative_weights(current[k]) for k in relative}
    history = row
    if "parts" in row.get("geometry", {}):
        assembly = history_assembly(row["geometry"])
        if assembly is not row["geometry"]:
            history = dict(row, geometry=assembly)
    if signals:
        waves = history_waveforms(signals, spec.get("signal_options", {}))
        if waves is not signals:
            history = dict(history, signals=waves)

    def matches(scope, value, save):
        key = f"{tag}:{value}"
        if save is not None:
            save[key] = None
        if rolling and (save is not None or key not in known):
            if _visible_match(scope, history, history_maps, float(t[-1]), known, save, tag):
                return True
        return key in known

    digest = input_digest(spec, history, history_maps)
    matched = matches(spec, digest, record)
    if transferred and known and not matched and spec.get("measure", "cartesian") == "cartesian":
        # Only look up the alternate spelling. Never change reference pairing.
        other = dict(spec)
        if "measure" in other:
            del other["measure"]
        else:
            other["measure"] = "cartesian"
        matched = matches(other, input_digest(other, history, history_maps), None)
    status = ("known" if matched else "new") if known else "unverified"
    if record is not None:
        return None, status, repeated
    physical = digest if history is row and current is history_maps else input_digest(spec, row, current)
    return physical, status, repeated
