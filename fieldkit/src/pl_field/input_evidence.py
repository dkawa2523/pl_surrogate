"""Search-local input comparisons for ranking and re-scoring saved designs.

A frame carries an exact identity, rounding intervals, or alternatives per part.
Only equality labels and relative endpoint order survive in the saved result.
"""

from hashlib import sha256
from itertools import chain, product

import numpy as np


def frame_keys(arrays, sample, form, *, prefix=b""):
    """One identity per requested frame, including the prefix for recurrent models."""
    first = sample.requested.start or 0
    history = form == "history"
    digest = sha256(prefix)
    for i in range(0 if history else first, len(sample.t)):
        for array in arrays:
            a = array if form == "fixed" else array[i]
            digest.update(f"{a.dtype}:{a.shape}|".encode())
            digest.update(np.ascontiguousarray(np.where(a == 0, 0, a)).data)
        if i >= first:
            yield digest.digest()
        if not history:
            digest = sha256(prefix)


def point_keys(groups, frames):
    """Keep joint sites separate from the rounding intervals of their measures."""
    radius = 4 * np.finfo(groups[0][1].dtype).eps
    for i in frames:
        digest = sha256()
        measures = []
        for pos, rows, owner, w, total in groups:
            x = np.column_stack((pos, rows[i]))
            x[x == 0] = 0.
            order = np.lexsort((*x.T, owner))
            x, part = x[order], owner[order]
            different = (part[1:] != part[:-1]) | (x[1:] != x[:-1]).any(1)
            start = np.r_[0, np.flatnonzero(different) + 1]
            # Repeated identical sites contribute just one joint mass within a part.
            fractions = (np.add.reduceat(w[order], start) / w.sum()).astype(x.dtype)
            cuts = np.flatnonzero(np.diff(part[start])) + 1
            pieces = {}
            for j, (sites, mass) in enumerate(zip(np.split(x[start], cuts), np.split(fractions, cuts), strict=True)):
                v = np.log(mass.astype(float))
                if total is not None:
                    v = np.r_[total[j], v]
                pieces.setdefault(sha256(sites.data).digest(), []).append(v)
            digest.update(len(pieces).to_bytes(8, "little"))
            for label, parts in sorted(pieces.items()):
                digest.update(label)
                digest.update(len(parts).to_bytes(8, "little"))
                # Indistinguishable supports have no stable ordering. Require a
                # difference in some site's multiset, not just a different pairing.
                measures.append(parts[0] if len(parts) == 1 else np.sort(parts, axis=0).ravel())
        # Keep a few rounding units around each log ratio. A change in the
        # common scale of relative weights must not count as a new design.
        yield digest.digest(), (np.concatenate(measures), radius)


def effective_keys(sample, form, arrays, bases, intervals, grouped):
    """Combine the encoder, any direct physical field and its precision per requested frame."""
    first = sample.requested.start or 0
    direct_keys = frame_keys(bases, sample, "grid") if bases else None
    for i, key in enumerate(frame_keys(arrays, sample, form), first):
        if direct_keys is not None:
            key = sha256(key + next(direct_keys)).digest()
        sites, interval = next(intervals)
        if sites is not None:
            key = sha256(key + sites).digest()
        if grouped is not None:
            parts = grouped[i]
            if any(len(p) > 1 for p in parts):
                # Aggregation alternatives and overlapping point measures
                # are independent conditions on the same pair of designs.
                yield {"parts": [(key,), *parts], "interval": interval}
                continue
            key = sha256(key + repr(parts).encode()).digest()
        if interval is None:
            yield key
        else:
            v, r = interval
            yield key, v - r, v + r


def encode_inputs(labels, physical, effective, sources, variants):
    """Use one label space for the search, including placement variants."""
    def frame_key(value):
        if isinstance(value, dict):
            # Keep only equality labels. Tag alternatives to compare each in its own units.
            parts = [[labels.setdefault((i, v), len(labels)) for i, v in enumerate(p)]
                     for p in value["parts"]]
            if value["interval"] is None:
                return {"parts": parts}
            v, r = value["interval"]
            return {"parts": parts, "interval": [parts[0][0], memoryview(v - r), memoryview(v + r)]}
        if isinstance(value, tuple):
            exact, low, high = value
            # Views support exact variant deduplication without copying cells to Python lists.
            return [labels.setdefault(exact, len(labels)), memoryview(low), memoryview(high)]
        return labels.setdefault(value, len(labels))

    key = dict(physical=labels.setdefault(physical, len(labels)), frames=[[frame_key(x) for x in effective]])
    if sources is not None:
        key["source"] = [frame_key(x) for x in sources]
    for local, alternate in variants:
        variant = [frame_key(x) for x in alternate]
        if variant not in key["frames"] and variant not in key.get("nearby", ()):
            key.setdefault("frames" if local else "nearby", []).append(variant)
    return key


def differences(actual, control):
    """Changed physical sources and effective frames, before interval compression."""
    result = {}
    for name, current in actual.items():
        other = control[name]
        if current["physical"] == other["physical"]:
            continue
        pairs = chain(product(current["frames"], other["frames"] + other.get("nearby", [])),
                      product(current.get("nearby", []), other["frames"]))
        effective = [[i for i, (x, y) in enumerate(zip(a, b, strict=True)) if not same_frame(x, y)]
                     for a, b in pairs]
        source = None
        if "source" in current:
            source = [i for i, (x, y) in enumerate(zip(current["source"], other["source"], strict=True))
                      if x != y]
        result[name] = dict(source=source, effective=effective) if source is not None else effective
    return result


def _separating_columns(low, high):
    """Retain a witness for each disjoint pair without a square pair matrix."""
    active = np.flatnonzero(low.max(0) > high.min(0))
    if len(active) <= 1:
        return active.tolist()
    columns = []
    for i in range(1, len(low)):
        peers = np.arange(i)
        for k in columns:
            peers = peers[(low[peers, k] <= high[i, k]) & (low[i, k] <= high[peers, k])]
            if not peers.size:
                break
        while peers.size:
            j, peers = peers[-1], peers[:-1]
            gap = np.maximum(low[i] - high[j], low[j] - high[i])
            k = gap.argmax()
            if gap[k] > 0:
                columns.append(k)
                peers = peers[(low[peers, k] <= high[i, k]) & (low[i, k] <= high[peers, k])]
    return columns


def store_frames(groups, store, inputs):
    """Spool interval bounds only after this design's control comparisons."""
    for name, data in inputs.items():
        for series in chain(data["frames"], data.get("nearby", ())):
            for j, frame in enumerate(series):
                if isinstance(frame, dict):
                    frame = frame.get("interval")
                if isinstance(frame, list):
                    exact, low, high = frame
                    groups.setdefault((name, j, exact), []).append((frame, store.tell(), len(low)))
                    store.write(low)
                    store.write(high)
                    # Release the arrays. compact_frames fills this slot with the saved key.
                    del frame[1:]


def _interval_ranks(group, store):
    if len(group) < 2:
        return None
    bounds = np.empty((len(group), 2, group[0][2]), dtype=np.float64)
    for (_, offset, size), row in zip(group, bounds):
        store.seek(offset)
        row[:] = np.frombuffer(store.read(2 * size * bounds.itemsize)).reshape(row.shape)
    columns = _separating_columns(bounds[:, 0], bounds[:, 1])
    if not columns:
        return None
    kept = bounds[:, :, columns]
    return np.unique(kept, return_inverse=True)[1].reshape(kept.shape)


def compact_frames(groups, store):
    """Preserve pairwise overlap using only ranks, one load/time/exact group in memory."""
    while groups:
        _, group = groups.popitem()
        ranks = _interval_ranks(group, store)
        for i, (frame, _, _) in enumerate(group):
            frame.extend([[0], [0]] if ranks is None else ranks[i].tolist())
        del ranks


def same_frame(a, b):
    """A frame may have several exact representations or one with rounding intervals."""
    if isinstance(a, dict):
        return (all(not set(x).isdisjoint(y) for x, y in zip(a["parts"], b["parts"], strict=True))
                and same_frame(a.get("interval"), b.get("interval")))
    if not isinstance(a, list):
        return a == b
    return (a[0] == b[0] and len(a[1]) == len(b[1])
            and np.less_equal(a[1], b[2]).all() and np.less_equal(b[1], a[2]).all())


def _input_peers(native, nearby):
    """Match different physical inputs. Never compare two placement variants."""
    entries = native + nearby
    if not native or len(entries) < 2:
        return
    if native[0][2] is not None:
        lows = zip(*(key[1] for _, _, key in entries), strict=True)
        highs = zip(*(key[2] for _, _, key in entries), strict=True)
        gaps = (max(lo) - min(hi) for lo, hi in zip(lows, highs, strict=True))
        gap, axis = max((g, i) for i, g in enumerate(gaps))
        if gap > 0:
            # Overlap is not transitive. Sweep the most separated coefficient,
            # then check all coefficients at the requested times for each pair.
            sweep = [(key, label, physical, i < len(native))
                     for i, (label, physical, key) in enumerate(entries)]
            sweep.sort(key=lambda entry: entry[0][1][axis])
            for i, (key, label, physical, direct) in enumerate(sweep):
                for j in range(i + 1, len(sweep)):
                    other, peer, source, original = sweep[j]
                    if other[1][axis] > key[2][axis]:
                        break
                    if (direct or original) and physical != source and same_frame(key, other):
                        yield label, peer
                        yield peer, label
            return
    # Exact keys or a common intersection: one distinct witness suffices.
    for candidates, peers in ((native, entries), (nearby, native)):
        first, initial, _ = peers[0]
        other = next((c for c, physical, _ in peers if physical != initial), None)
        for label, physical, _ in candidates:
            peer = other if physical == initial else first
            if peer is not None:
                yield label, peer


def _part_peers(entries):
    """Find a witness via the most selective part, then verify the same pair over the full window."""
    by_part = {}
    for entry in entries:
        for i, choices in enumerate(chain.from_iterable(frame["parts"] for frame in entry[3])):
            for key in choices:
                by_part.setdefault((i, key), []).append(entry)
    for label, source, kind, frames in entries:
        parts = chain.from_iterable(frame["parts"] for frame in frames)
        matches = ([by_part[i, key] for key in choices] for i, choices in enumerate(parts))
        fewest = min(matches, key=lambda buckets: sum(map(len, buckets)))
        for peer, physical, other, candidate in chain.from_iterable(fewest):
            if (source != physical and (kind == "frames" or other == "frames")
                    and all(same_frame(a, b) for a, b in zip(frames, candidate, strict=True))):
                yield label, peer
                break


def observation_peers(comparisons, load, part, *, whole):
    """Group one observation at a time. Old archives only have whole-window sources."""
    order = sorted(part)
    groups = {}
    entries = []
    for label, data in comparisons.items():
        inputs = data["inputs"].get(load)
        if not inputs or not whole and "source" not in inputs:
            continue
        source = inputs["physical"] if whole else tuple(inputs["source"][i] for i in order)
        for kind in ("frames", "nearby"):
            for keys in inputs.get(kind, ()):
                key = tuple(keys[i] for i in order)
                if key and isinstance(key[0], dict):
                    entries.append((label, source, kind, key))
                    continue
                intervals = None
                if key and isinstance(key[0], list):
                    key, lows, highs = zip(*key, strict=True)
                    intervals = [key, list(chain.from_iterable(lows)), list(chain.from_iterable(highs))]
                group = groups.setdefault(key, {"frames": [], "nearby": []})
                group[kind].append((label, source, intervals))
    for group in groups.values():
        yield from _input_peers(group["frames"], group["nearby"])
    yield from _part_peers(entries)
