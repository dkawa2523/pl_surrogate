"""A case is one trajectory. Only the requested split opens its field files."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .geometry import encode_geometry
from .signals import signal_data

SPEC = {
    "grid",
    "targets",
    "units",
    "features",
    "reciprocals",
    "signal_options",
    "drives",
    "physics",
    "measure",
    "masks",
    "geometry_units",
    "physical_scales",
    "save_inputs",
}
CASE = {"id", "times", "conditions", "geometry", "maps", "signals"}
LABELS = {"truth", "split", "group", "structure_family", "wave_family"}


def check_keys(obj, choices, name):
    if not isinstance(obj, dict):
        raise ValueError(f"{name}: expected object")
    unknown = set(obj) - set(choices)
    if unknown:
        raise ValueError(f"{name}: unknown keys {sorted(unknown)}")


def check_scales(mapping, allowed, label, *, allow_zero=False):
    check_keys(mapping, allowed, label)
    for key, val in mapping.items():
        if (type(val) not in (float, int) or not math.isfinite(val)
                or val < 0 or (val == 0 and not allow_zero)):
            kind = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{label}.{key}: expected a {kind} number")


def load(path):
    return loads(Path(path).read_bytes())


def loads(content):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key}")
            obj[key] = value
        return obj

    obj = json.loads(content.decode("utf-8-sig"), object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


def save(path, obj):
    Path(path).write_text(
        json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def output_dir(path):
    dest = Path(path)
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def vector(values, key, minimum=1):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or len(a) < minimum or not np.isfinite(a).all() or np.any(np.diff(a) <= 0):
        raise ValueError(f"{key} needs >= {minimum} finite increasing coordinates")
    return torch.from_numpy(a.copy())


def arrays(value, root):
    if isinstance(value, str):
        with np.load(Path(root) / value, allow_pickle=False) as z:
            value = {k: z[k] for k in z.files}
    if not isinstance(value, dict):
        raise ValueError("expected name -> array or an NPZ path")
    for key, a in value.items():
        if np.iscomplexobj(a):
            raise ValueError(f"{key}: real arrays required, separate real and imaginary parts")
    return value


def require_names(names, label):
    for name in names:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name) or name in {
            "x",
            "y",
            "t",
            "file",
        }:
            raise ValueError(f"{label}: unsafe or reserved name {name}")


def physics_terms(spec, terms):
    return [{"measure": spec.get("measure", "cartesian"), **term} for term in terms]


def saved_inputs(config):
    names = config.get("save_inputs", [])
    if not isinstance(names, list) or not all(isinstance(k, str) and k for k in names):
        raise ValueError("save_inputs must list input channels")
    return names


def spec_from(config, *, inputs_only=False):
    spec = {k: v for k, v in config.items() if k in SPEC}
    grid = spec["grid"]
    check_keys(grid, {"x", "y", "x_edges", "y_edges"}, "grid")
    x, y = (vector(grid[k], k, 2) for k in ("x", "y"))
    if "x_edges" in grid or "y_edges" in grid:
        for key, centers in (("x_edges", x), ("y_edges", y)):
            faces = vector(grid.get(key), key, 3)
            if len(faces) != len(centers) + 1:
                raise ValueError(f"{key} requires one more face than centers")
            step = (faces[-1] - faces[0]) / len(centers)
            # Accept single-precision coordinates, but never move the samples.
            tol = 1e-4 * step
            if (faces.diff() - step).abs().max() > tol or (
                centers - (faces[1:] + faces[:-1]) / 2
            ).abs().max() > tol:
                raise ValueError(f"{key} requires uniform cells sampled at their centers")
    if spec.get("measure", "cartesian") not in {"cartesian", "axisymmetric"}:
        raise ValueError("measure must be cartesian or axisymmetric")
    if spec.get("measure") == "axisymmetric" and grid.get("x_edges", x)[0] < 0:
        raise ValueError("axisymmetric x is radius >= 0")
    for key in ["targets", "units", "geometry_units"]:
        mapping = spec.get(key, {})
        if not isinstance(mapping, dict) or any(
            not isinstance(u, str) or not u.strip() for u in mapping.values()
        ):
            raise ValueError(f"{key} must specify units by name")
        require_names(mapping, key)
    if inputs_only:
        spec.setdefault("targets", {})
    if not inputs_only and not spec["targets"]:
        raise ValueError("targets cannot be empty")
    saved_inputs(spec)
    check_keys(spec.get("masks", {}), spec["targets"], "target masks")
    check_scales(spec.get("physical_scales", {}), spec["targets"], "physical_scales")
    spec["physics"] = physics_terms(spec, spec.get("physics", []))
    return spec


def rows(config, *, training=False):
    seen = set()
    for row in config["cases"]:
        check_keys(row, CASE | LABELS if training else CASE, "case")
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError(f"empty or duplicate case id: {key}")
        seen.add(key)
        yield row
    if not seen:
        raise ValueError("cases cannot be empty")


def partitions(config, root):
    check_keys(config, SPEC | {"cases", "models", "holdout", "seed", "selection"}, "training")
    groups = ["group", *config.get("holdout", [])]
    if not set(groups) <= {"group", "structure_family", "wave_family"}:
        raise ValueError("holdout must list structure_family and/or wave_family")
    assignment = {}
    owners = {}
    result = {"train": [], "val": [], "test": []}
    for r in rows(config, training=True):
        part = r["split"]
        if part not in result:
            raise ValueError("split must be train/val/test")
        for key in ("maps", "truth"):
            if not isinstance(r.get(key), str):
                continue
            path = (Path(root) / r[key]).resolve()
            owner = part if key == "truth" else "input"
            # A withheld label may not have been delivered yet. Do not open it.
            identities = [path]
            try:
                stat = path.stat()
            except (FileNotFoundError, PermissionError):
                pass
            else:
                if stat.st_ino:
                    identities.append((stat.st_dev, stat.st_ino))
            if any(owners.setdefault(k, owner) != owner for k in identities):
                raise ValueError(f"{r['id']}: shared label across splits or inputs: {r[key]}")
        for name in groups:
            value = r.get("group", r["id"]) if name == "group" else r[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{r['id']}: invalid {name}")
            if assignment.setdefault((name, value), part) != part:
                raise ValueError(f"{name} {value}: split leakage")
        result[part].append(r)
    if not result["train"] or not result["val"]:
        raise ValueError("need independent train and val cases")
    return result


def file_digest(path):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def split_identity(config, root):
    """Bind names, holdout policy and available inputs without reading any label."""
    index = {}
    for row in config["cases"]:
        value = {k: v for k, v in row.items() if k != "truth"}
        if isinstance(row.get("maps"), str):
            value["maps"] = file_digest(Path(root) / row["maps"])
        index[row["id"]] = sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return {"holdout": sorted(config.get("holdout", [])), "inputs": index}


def label_paths(config):
    """Bind declared NPZ references without reading any teacher values."""
    return {
        row["id"]: sha256(os.path.normpath(row["truth"]).replace("\\", "/").encode()).hexdigest()
        for row in config["cases"] if isinstance(row.get("truth"), str)
    }


def _array(a, shape, label, *, target=False):
    v = np.asarray(a, dtype=np.float64)
    if not target and v.shape in ((), shape[1:], (shape[0], 1, 1)):
        if not np.isfinite(v).all():
            raise ValueError(f"{label}: finite inputs required")
        return torch.tensor(v.copy(), dtype=torch.float64).expand(shape)
    if v.shape == shape[1:] and shape[0] == 1:
        v = v[None]
    if v.shape != shape or np.isinf(v).any() or (not target and np.isnan(v).any()):
        raise ValueError(f"{label}: require {shape}, finite inputs, NaN only for missing truth")
    return torch.from_numpy(v.copy())


@dataclass
class Sample:
    id: str
    x: torch.Tensor
    y: torch.Tensor
    t: torch.Tensor
    raw: dict[str, torch.Tensor]
    names: list[str]
    signature: dict
    fingerprint: str
    realized: dict | None = None
    spatial: tuple[str, ...] = ()

    @property
    def shape(self):
        return (len(self.t), len(self.y), len(self.x))


def feature_names(names, raw):
    if (not isinstance(names, list) or not names or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names)) or set(names) - raw.keys()):
        raise ValueError(f"select nonempty unique features from {sorted(raw)}")
    return names


def case_data(spec, row, root=".", signature=None, *, legacy_units=False):
    """Materialize only information available at prediction time."""
    x, y = (vector(spec["grid"][k], k, 2) for k in ("x", "y"))
    t = vector(row.get("times", [0.0]), "times")
    shape = (len(t), len(y), len(x))
    cond, waves = row.get("conditions", {}), row.get("signals", {})
    if waves and "times" not in row:
        raise ValueError("signals require explicit times")
    maps = arrays(row.get("maps", {}), root)
    units = spec.get("units", {})
    if not isinstance(cond, dict) or not isinstance(waves, dict):
        raise ValueError("conditions and signals must be mappings")
    omitted = set()
    sensors = set()
    if signature is not None:
        # A fitted predictor may use a subset of the inputs compared during training.
        # Preserve the origin of every supplied channel and never synthesize a missing one.
        omitted = units.keys() - cond.keys() - maps.keys()
        sensors = {k for k, (_, kind) in signature["signals"].items()
                   if kind == "observed" and k not in waves}
    supplied = cond.keys() | maps.keys()
    if supplied - units.keys() or (signature is None and supplied != units.keys()):
        raise ValueError(f"{row['id']}: conditions + maps must match units {list(units)}")
    raw = {}

    def add(name, v):
        if name in raw or name in omitted or name in spec["targets"] or name in {"x", "y", "t"}:
            raise ValueError(f"duplicate or reserved feature {name}")
        raw[name] = _array(v, shape, name)

    for k, v in cond.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"condition {k} must be a scalar")
        add(k, v)
    inverse = spec.get("reciprocals", {})
    if not isinstance(inverse, dict):
        raise ValueError("reciprocals must map feature names to condition names")
    require_names(inverse, "reciprocals")
    for name, factors in inverse.items():
        if not isinstance(factors, list) or not factors or not all(
            isinstance(k, str) and (k in cond or k in omitted) for k in factors
        ):
            raise ValueError(f"{name}: list the scalar conditions in the denominator")
        if omitted.intersection(factors):
            omitted.add(name)  # No other source may stand in for this derived feature.
            continue
        denominator = math.prod(float(cond[k]) for k in factors)
        if not math.isfinite(denominator) or denominator == 0:
            raise ValueError(f"{row['id']}: invalid denominator for {name}")
        add(name, 1.0 / denominator)
    for k, v in maps.items():
        if np.shape(v) not in (shape, shape[1:]):
            raise ValueError(f"{k}: maps require [H,W] or [T,H,W]")
        add(k, v)
    geom = row.get("geometry", {})
    geometry = encode_geometry(geom, x.numpy(), y.numpy())
    for k, v in geometry.items():
        add(k, v)
    props = {k for material in geom.get("materials", {}).values() for k in material}
    props |= {"link_" + k for link in geom.get("links", []) for k in link.get("couplings", {})}
    if not legacy_units:
        if any(link.get("weight") for link in geom.get("links", [])):
            props.add("link")
        if any(geom.get("terminals", {}).values()):
            props.add("drive")
    missing = props - set(spec.get("geometry_units", {}))
    if missing:
        raise ValueError(f"declare geometry_units for {sorted(missing)}")
    signal_features, realized = signal_data(waves, t.numpy(), spec.get("signal_options", {}), omitted=sensors)
    for k, v in signal_features.items():
        add(k, v[:, None, None])
    for port, channel in spec.get("drives", {}).items():
        if port not in geom.get("terminals", {}) or channel not in waves:
            raise ValueError(f"{row['id']}: drives requires terminal {port} and signal {channel}")
        add(
            "drive_" + port,
            (raw["geom_port_" + port] * raw[channel + ".value"]).numpy(),
        )
    names = feature_names(signature["features"] if signature is not None else spec.get("features", sorted(raw)), raw)
    if missing := set(spec.get("save_inputs", [])) - raw.keys():
        raise ValueError(f"unavailable save_inputs: {sorted(missing)}")
    for k in spec.get("masks", {}).values():
        binary_mask(raw, k)
    sig = {
        "timed": "times" in row,
        "conditions": sorted(set(cond) | (inverse.keys() & raw.keys())),
        "maps": sorted(maps),
        "signals": {k: [v["unit"], v.get("kind", "command")] for k, v in waves.items()},
        "available": sorted(raw),
        "features": names,
    }
    if signature is not None:
        expected = {k: v for k, v in signature["signals"].items() if k not in sensors}
        if (sig["signals"] != expected or sig["timed"] != signature["timed"]
                or set(cond) - set(signature["conditions"]) or set(maps) - set(signature["maps"])):
            raise ValueError(f"{row['id']}: different feature, time or channel definition. Expected {signature}")
    return Sample(row["id"], x, y, t, raw, names, sig, physical_id(spec, row, maps), realized,
                  (*maps, *geometry))


def physical_id(spec, row, maps):
    """Pair raw physical inputs, independently of engineered channels and labels."""
    supplied = {k: row[k] for k in CASE - {"id", "maps"} if k in row}
    scope = {
        k: spec[k] for k in ("grid", "units", "measure", "geometry_units", "drives") if k in spec
    }
    channels = spec.get("signal_options", {}).get("channels", {})
    scope["channels"] = {k: v for k, v in channels.items() if k in row.get("signals", {})}

    def canonical(value):
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, list):
            return [canonical(v) for v in value]
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    digest = sha256(
        json.dumps(canonical([scope, supplied]), sort_keys=True, allow_nan=False).encode()
    )
    for name in sorted(maps):
        arr = np.asarray(maps[name], dtype="<f8")
        digest.update(json.dumps([name, arr.shape]).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def legacy_id(row, raw):
    """Only pre-0.2 results relied on derived channels for pairing."""
    digest = sha256(
        json.dumps(
            {k: row[k] for k in CASE - {"id", "maps"} if k in row},
            sort_keys=True,
            ensure_ascii=False,
        ).encode()
    )
    for k in sorted(raw):
        digest.update(k.encode())
        digest.update(raw[k].numpy().astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def binary_mask(inputs, key):
    mask = inputs.get(key) if isinstance(key, str) else None
    if mask is None:
        raise ValueError(f"mask not available: {key}")
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError(f"not a binary mask: {key}")
    return mask.bool()


def domain_fields(fields, inputs, masks):
    """Mark undefined field values without changing the supplied arrays."""
    if not masks:
        return fields
    result = dict(fields)
    for name, key in masks.items():
        if name in fields:
            result[name] = fields[name].masked_fill(~binary_mask(inputs, key), float("nan"))
    return result


def truth_fields(sample, spec, values):
    check_keys(values, spec["targets"], "truth")
    fields = {k: _array(a, sample.shape, k, target=True) for k, a in values.items()}
    return domain_fields(fields, sample.raw, spec.get("masks"))
