"""A case is one trajectory. Only the requested split opens its field files."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import torch

from .geometry import encode_geometry, surface_frame
from .grid import bracket
from .signals import known_waveforms, signal_data

SPEC = {
    "grid",
    "surface",
    "map_grids",
    "targets",
    "teachers",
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
CASE = {"id", "times", "origin_time", "map_times", "grid", "conditions", "geometry", "maps", "signals"}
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


# Copies of prediction NPZs retain the case tag in their ZIP comment.
PREDICTION = b"pl-field prediction "


def write_npz(file, values, *, compressed=False, comment=b""):
    """Keep quantity names such as allow_pickle out of NumPy's keyword arguments."""
    with ZipFile(file, "w", compression=ZIP_DEFLATED if compressed else ZIP_STORED) as archive:
        archive.comment = comment
        for name, value in values.items():
            with archive.open(name + ".npy", "w", force_zip64=True) as stream:
                np.save(stream, value, allow_pickle=False)


def read_npz(path, *, evaluation=False):
    with np.load(path, allow_pickle=False) as z:
        comment = z.zip.comment
        tag = comment if comment.startswith(PREDICTION) else None
        if evaluation and tag is not None:
            raise ValueError(f"{path}: prediction NPZ cannot serve as validation or held-out truth")
        return dict(z), tag


def arrays(value, root, *, evaluation=False):
    if isinstance(value, str):
        value, _ = read_npz(Path(root) / value, evaluation=evaluation)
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
            "z",
            "t",
            "file",
        }:
            raise ValueError(f"{label}: unsafe or reserved name {name}")


def check_mask_unit(spec, name):
    if spec.get("units", {}).get(name, "1") != "1":
        raise ValueError(f"{name}: mask requires unit '1'")


def physics_terms(spec, terms):
    result = [{"measure": spec.get("measure", "cartesian"), **term} for term in terms]
    for term in result:
        if "mask" in term:
            check_mask_unit(spec, term["mask"])
        coefficients = term.get("coefficients", {})
        if not isinstance(coefficients, dict):
            raise ValueError("coefficients must be an object")
        for name, definition in coefficients.items():
            if not isinstance(definition, dict):
                raise ValueError(f"{name}: expected coefficient definition")
            key = definition.get("argument", definition.get("input"))
            if not isinstance(key, str):
                continue
            unit = spec.get("units", {}).get(key)
            if unit is None and key.startswith("geom_"):
                unit = spec.get("geometry_units", {}).get(key[5:].removeprefix("near_"))
            if "argument" in definition:
                unit = spec.get("targets", {}).get(key, unit)
            declared = definition.get("argument_unit" if "argument" in definition else "unit")
            if unit is not None and unit != declared:
                raise ValueError(f"{name}: coefficient requires {key} in {unit}")
    return result


def saved_inputs(config):
    names = config.get("save_inputs", [])
    if not isinstance(names, list) or not all(isinstance(k, str) and k for k in names):
        raise ValueError("save_inputs must list input channels")
    return names


def _grid_axes(spec):
    """Validate the fixed nodal or cell-centred layout independently of the case clock."""
    grid = spec["grid"]
    check_keys(grid, {"x", "y", "z", "x_edges", "y_edges", "z_edges", "unit", "placement", "order"}, "grid")
    if grid.get("unit", "m") != "m":
        raise ValueError("grid coordinates require length unit m")
    axes = {k: vector(grid[k], k, 2) for k in "xyz" if k in grid}
    if "".join(axes) not in ("x", "xy", "xyz"):
        raise ValueError("grid requires x, x/y or x/y/z")
    cells = any(k + "_edges" in grid for k in "xyz")
    placement = "cell_center" if cells else "node"
    if grid.get("placement", placement) != placement:
        raise ValueError("require nodal point values or cell centers with edges")
    if cells:
        if {k for k in "xyz" if k + "_edges" in grid} != axes.keys():
            raise ValueError("cell centers require faces on every spatial axis")
        for axis, centers in axes.items():
            key = axis + "_edges"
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
    if spec.get("measure") == "axisymmetric":
        if len(axes) != 2 or grid.get("x_edges", axes["x"])[0] < 0:
            raise ValueError("axisymmetric grid requires 2D with x radius >= 0")
    return axes


def _field_axes(spec, row, axes):
    if "grid" in row:
        other = row["grid"]
        check_keys(other, axes, "case grid")
        if other.keys() != axes.keys() or "x_edges" in spec["grid"]:
            raise ValueError("case grid requires the same nodal axes")
        refined = {k: vector(other[k], k, 2) for k in axes}
        for k, axis in refined.items():
            if axis[0] != axes[k][0] or axis[-1] != axes[k][-1]:
                raise ValueError(f"{k}: keep the fitted coordinate bounds")
        axes = refined
    t = vector(row.get("times", [0.0]), "times")
    if "origin_time" in row:
        origin = row["origin_time"]
        if (type(origin) not in (float, int) or not math.isfinite(origin)
                or "times" not in row or origin > t[0]):
            raise ValueError(f"{row['id']}: origin_time must be finite and no later than the first query")
    return axes, t


def point_layout(rule, *, device="cpu"):
    """Ordered input or observation sites in metres, with optional relative weights."""
    try:
        layout = {key: torch.as_tensor(rule[key], dtype=torch.float64, device=device)
                  for key in ("points", "weights") if key in rule}
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError("points and weights must be numeric arrays") from exc
    points = layout["points"]
    if (points.ndim != 2 or not len(points) or not 1 <= points.shape[1] <= 3
            or not torch.isfinite(points).all()):
        raise ValueError("points require ordered finite positions [N, d] in m")
    if "weights" in layout:
        w = layout["weights"]
        if w.shape != (len(points),) or not torch.isfinite(w.sum()) or not (w > 0).all():
            raise ValueError("point weights must be finite, positive and match the points")
    return layout


def map_layouts(spec):
    """Resolve only maps with a declared source mesh. Their order is fixed at fit time."""
    layouts = {}
    groups = spec.get("map_grids", {})
    if not isinstance(groups, dict):
        raise ValueError("map_grids must name source layouts")
    require_names(groups, "map grids")
    parts_grid = False
    for name, group in groups.items():
        check_keys(group, {"grid", "maps", "geometry", "points", "weights"}, f"map_grids.{name}")
        maps, generated = group.get("maps", []), group.get("geometry", [])
        if not all(isinstance(seq, list) and all(isinstance(k, str) for k in seq)
                   for seq in (maps, generated)):
            raise ValueError(f"{name}: specify map or geometry names")
        keys = maps + generated
        if generated:
            if parts_grid or "points" in group or any(not k.startswith("geom_") for k in generated):
                raise ValueError("use one nodal grid for generated geom_ channels")
            parts_grid = True
            for port in spec.get("drives", {}):
                if "geom_port_" + port not in generated:
                    raise ValueError(f"{name}: include geom_port_{port} for the requested drive")
                keys.append("drive_" + port)
        units = spec.get("units", {})
        if (not keys or len(set(keys)) != len(keys) or set(keys) & layouts.keys()
                or not set(maps) <= units.keys() or (set(keys) - set(maps)) & units.keys()):
            raise ValueError(f"{name}: specify distinct maps with units and generated channels")
        if set(keys) & set(spec.get("masks", {}).values()):
            raise ValueError("domain masks must be supplied on the requested grid")
        if "points" in group:
            if "grid" in group:
                raise ValueError(f"{name}: choose points or grid")
            axes = point_layout(group)
        else:
            grid = group.get("grid")
            if not isinstance(grid, dict) or "weights" in group or "x_edges" in grid:
                raise ValueError(f"{name}: supply a nodal grid")
            axes = _grid_axes(group)
            if _permutation(axes, grid):
                raise ValueError(f"{name}: supply maps in canonical order {''.join(reversed(axes))}")
        layouts.update(dict.fromkeys(keys, axes))
    return layouts


def _surface(spec):
    surface = spec["surface"]
    surface_frame(surface)
    axes = _grid_axes(spec)
    if len(axes) != 2 or "x_edges" in spec["grid"] or spec.get("measure") == "axisymmetric":
        raise ValueError("surface needs a nodal 2D grid, world origin [m] and two orthonormal directions")


def spec_from(config, *, inputs_only=False):
    spec = {k: v for k, v in config.items() if k in SPEC}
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
    if "surface" in spec:
        _surface(spec)
    saved_inputs(spec)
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


def task_cases(config, root, *, inputs_only=False):
    """Check all references before opening a map that may be another row's label."""
    check_keys(
        config, SPEC | {"cases", "models", "holdout", "seed", "selection"},
        "features" if inputs_only else "training",
    )
    owners = {}
    cases = []
    for r in rows(config, training=True):
        for key in ("maps", "truth"):
            if not isinstance(r.get(key), str):
                continue
            path = (Path(root) / r[key]).resolve()
            owner = (key, r.get("split") if key == "truth" and not inputs_only else None)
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
        if inputs_only:
            r = {k: v for k, v in r.items() if k in CASE}
        cases.append(r)
    return cases


def partitions(config, root):
    groups = ["group", *config.get("holdout", [])]
    if not set(groups) <= {"group", "structure_family", "wave_family"}:
        raise ValueError("holdout must list structure_family and/or wave_family")
    assignment = {}
    result = {"train": [], "val": [], "test": []}
    for r in task_cases(config, root):
        part = r["split"]
        if part not in result:
            raise ValueError("split must be train/val/test")
        for name in groups:
            value = r.get(name, r["id"] if name == "group" else None)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{r['id']}: invalid {name}")
            if assignment.setdefault((name, value), part) != part:
                raise ValueError(f"{name} {value}: split leakage")
        result[part].append(r)
    if not result["train"] or not result["val"]:
        raise ValueError("need independent train and val cases")
    return result


def stream_digest(handle):
    handle.seek(0)
    digest = sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def file_digest(path):
    with path.open("rb") as handle:
        return stream_digest(handle)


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


def _array(a, shape, label, *, target=False, spatial=False, permutation=None):
    # Tensor inputs can be live model outputs. Preserve their graph and device.
    v = a if isinstance(a, torch.Tensor) else torch.from_numpy(np.array(a, dtype=np.float64))
    if v.is_complex():
        raise ValueError(f"{label}: real values required")
    if permutation and v.ndim in (len(shape), len(shape) - 1):
        v = v.permute(0, *(i + 1 for i in permutation)) if v.ndim == len(shape) else v.permute(permutation)
    if spatial and v.shape not in (shape, shape[1:]):
        raise ValueError(f"{label}: maps require {shape[1:]} or {shape}")
    if not target and v.shape in ((), shape[1:], (shape[0],) + (1,) * (len(shape) - 1)):
        if not torch.isfinite(v).all():
            raise ValueError(f"{label}: finite inputs required")
        return v.expand(shape)
    if v.shape == shape[1:] and shape[0] == 1:
        v = v[None]
    if v.shape != shape or torch.isinf(v).any() or (not target and torch.isnan(v).any()):
        raise ValueError(f"{label}: require {shape}, finite inputs, NaN only for missing truth")
    return v


def _permutation(axes, grid):
    expected = "".join(reversed(axes))
    order = grid.get("order", expected)
    if not isinstance(order, str) or sorted(order) != list(axes):
        raise ValueError("grid order must list each spatial axis once")
    return None if order == expected else tuple(order.index(k) for k in expected)


@dataclass
class Sample:
    id: str
    axes: dict[str, torch.Tensor]
    t: torch.Tensor
    raw: Mapping[str, torch.Tensor]
    names: list[str]
    signature: dict
    fingerprint: str
    domains: dict[str, torch.Tensor]
    realized: dict | None = None
    spatial: tuple[str, ...] = ()
    origin_time: float | None = None
    query_grid: dict | None = None
    requested: slice = field(default_factory=lambda: slice(None))
    map_axes: dict = field(default_factory=dict)

    def at_outputs(self):
        """Discard an initial physics query before reporting or comparing requested frames."""
        if self.requested.start is None:
            return self
        return replace(self, t=self.t[self.requested], requested=slice(None),
                       raw={k: v[self.requested] for k, v in self.raw.items()},
                       domains={k: v[self.requested] for k, v in self.domains.items()})

    @property
    def x(self):
        return self.axes["x"]

    @property
    def y(self):
        return self.axes["y"]

    @property
    def shape(self):
        return _shape(self.axes, self.t)


def _shape(axes, t):
    if "points" in axes:
        return len(t), len(axes["points"])
    return (len(t), *(len(axes[k]) for k in reversed(axes)))


class _FieldMaps(Mapping):
    """Materialize a map on the field grid only when a mask or equation reads it."""

    def __init__(self, maps, shape, permutation, device):
        self.maps = maps
        self.shape = shape
        self.permutation = permutation
        self.device = device
        self.loaded = {}

    def __iter__(self):
        return iter(self.maps)

    def __len__(self):
        return len(self.maps)

    def __getitem__(self, key):
        if key not in self.loaded:
            value = _array(self.maps[key], self.shape, key, spatial=True, permutation=self.permutation)
            self.loaded[key] = value.to(device=self.device)
        return self.loaded[key]


def field_sample(spec, row, maps, *, timed, fingerprint="", device=None, external_fields=None):
    """Restore physical support without generating geometry or signal features."""
    axes, t = _field_axes(spec, row, _grid_axes(spec))
    axes = {k: v.to(device=device) for k, v in axes.items()}
    shape = _shape(axes, t)
    # Archives written here are canonical. External arrays follow their declared order.
    order = _permutation(axes, spec["grid"]) if external_fields is not None else None
    layouts = map_layouts(spec)
    raw = _FieldMaps({k: v for k, v in maps.items() if k not in layouts}, shape, order, device)
    masks = spec.get("masks", {})
    if external_fields is not None:
        check_keys(masks, spec["targets"], "target masks")
        masks = {k: name for k, name in masks.items() if k in external_fields}
    else:
        # Saved support belongs to a specific prediction. Validate the whole asset.
        raw = dict(raw)
        for k in maps.keys() & layouts.keys():
            raw[k] = _array(maps[k], _shape(layouts[k], t), k, spatial=True)
        for k, v in row.get("conditions", {}).items():
            if type(v) not in (float, int):
                raise ValueError(f"condition {k} must be a scalar")
            value = _array(v, shape, k)
            if k in raw and not torch.equal(raw[k], value):
                raise ValueError(f"{row['id']}: inconsistent saved condition {k}")
            raw[k] = value
    domains = domain_masks(raw, spec, masks)
    return Sample(row["id"], axes, t.to(device=device), raw, [], {"timed": timed}, fingerprint, domains,
                  realized=row.get("realized"), origin_time=row.get("origin_time"), query_grid=row.get("grid"), map_axes=layouts)


def feature_names(names, raw):
    if (not isinstance(names, list) or not names or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names)) or set(names) - raw.keys()):
        raise ValueError(f"select nonempty unique features from {sorted(raw)}")
    return names


def map_values(spec, row, name, value, axes, t, layouts):
    """Read values in physical order and align continuous known inputs to real seconds."""
    order = None if name in layouts else _permutation(axes, spec["grid"])
    axes = layouts.get(name, axes)
    clocks = row.get("map_times", {})
    if name not in clocks:
        return _array(value, _shape(axes, t), name, spatial=True, permutation=order)
    if "times" not in row:
        raise ValueError(f"{name}: time-varying input requires explicit query times")
    clock = vector(clocks[name], name + " times", 2)
    if name in spec.get("masks", {}).values():
        raise ValueError(f"{name}: do not interpolate categorical masks")
    a = _array(value, _shape(axes, clock), name, spatial=True, permutation=order)
    if a.stride(0) == 0:
        raise ValueError(f"{name}: omit map_times for static inputs")
    i, j, f = bracket(clock, t)
    return torch.lerp(a[i], a[j], f.reshape(-1, *(1,) * (a.ndim - 1)))


def case_layout(spec):
    axes = _grid_axes(spec)
    _permutation(axes, spec["grid"])
    return axes, map_layouts(spec), {}


def input_times(spec, row, t):
    """Include the initial physics frame when reading maps, not in the returned field."""
    origin = row.get("origin_time")
    if origin is not None and origin < t[0] and any(term.get("region") == "initial" for term in spec.get("physics", [])):
        return torch.cat([t.new_tensor([origin]), t]), slice(1, None)
    return t, slice(None)


def case_data(spec, row, root=".", signature=None, *, legacy_units=False, layout=None):
    """Materialize only information available at prediction time."""
    axes, layouts, previous = layout if layout is not None else case_layout(spec)
    axes, t = _field_axes(spec, row, axes)
    t, requested = input_times(spec, row, t)
    origin = row.get("origin_time")
    shape = _shape(axes, t)
    cond, waves = row.get("conditions", {}), known_waveforms(spec, row)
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
    if wrong := (layouts.keys() & units.keys()) - omitted - maps.keys():
        raise ValueError(f"{row['id']}: expected maps {sorted(wrong)} on declared grids")
    raw = {}

    def add(name, v, *, mapped=False):
        if name in spec.get("teachers", {}):
            raise ValueError(f"{row['id']}: input {name} conflicts with an observation teacher")
        if name in raw or name in omitted or name in spec["targets"] or name in {"x", "y", "z", "t"}:
            raise ValueError(f"duplicate or reserved feature {name}")
        if mapped:
            raw[name] = map_values(spec, row, name, v, axes, t, layouts)
        else:
            raw[name] = _array(v, _shape(layouts[name], t) if name in layouts else shape, name)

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
    check_keys(row.get("map_times", {}), maps, "map_times")
    for k, v in maps.items():
        add(k, v, mapped=True)
    geom = row.get("geometry", {})
    if not isinstance(geom, dict):
        raise ValueError(f"{row['id']}: geometry must be an object")
    sdf = None
    if "sdf" in geom:
        check_keys(geom, {"sdf"}, "supplied geometry")
        sdf = geom["sdf"]
        check_keys(sdf, {"map", "inside", "boundary"}, "geometry.sdf")
        key = sdf.get("map")
        if (not isinstance(key, str) or key not in maps or units[key] != "m"
                or sdf.get("inside") != "negative" or not isinstance(sdf.get("boundary"), str)
                or not sdf["boundary"].strip() or key in row.get("map_times", {})
                or (len(t) > 1 and raw[key].stride(0) != 0)):
            raise ValueError("supply a static SDF map in m, inside negative, with a named boundary")
        geom = {}
    channels = next((g["geometry"] for g in spec.get("map_grids", {}).values() if g.get("geometry")), None)
    if channels and not geom and (signature is None or sdf is not None):
        raise ValueError(f"{row['id']}: generated geometry requires parts")
    surface = None if channels else spec.get("surface")
    if geom:
        source = layouts[channels[0]] if channels else axes
        # Before world-space parts, geometry on a surface used local (u, v) coordinates.
        if surface and isinstance(geom.get("parts"), dict) and geom["parts"]:
            first = next(iter(geom["parts"].values()))
            if isinstance(first, dict) and np.shape(first.get("center")) == (2,):
                surface = None
            if signature is not None and bool(surface) != signature.get("world_parts", False):
                raise ValueError(f"{row['id']}: changed local or world part coordinates")
        # One assembly at a time within a fixed problem. Commands and input maps are never reused.
        key = json.dumps([geom, row.get("grid") if not channels else None], sort_keys=True, allow_nan=False)
        prior, geometry = previous.get("assembly", (None, None))
        if prior != key:
            geometry = encode_geometry(geom, *(a.numpy() for a in source.values()),
                                       channels=channels, surface=surface)
            previous["assembly"] = key, geometry
        for k, v in geometry.items():
            add(k, torch.from_numpy(v))
    else:
        geometry = {}
    props = {k for material in geom.get("materials", {}).values() for k in material}
    props |= {"bc_" + k for part in geom.get("parts", {}).values() for k in part.get("boundary", {})}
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
        add(k, v.reshape(-1, *(1,) * len(axes)))
    for port, channel in spec.get("drives", {}).items():
        if port not in geom.get("terminals", {}) or channel not in waves:
            raise ValueError(f"{row['id']}: drives requires terminal {port} and signal {channel}")
        weight = raw["geom_port_" + port]
        command = torch.from_numpy(signal_features[channel + ".value"])
        add("drive_" + port, weight * command.reshape(-1, *(1,) * (weight.ndim - 1)))
    names = feature_names(signature["features"] if signature is not None else spec.get("features", sorted(raw)), raw)
    if missing := set(spec.get("save_inputs", [])) - raw.keys():
        raise ValueError(f"unavailable save_inputs: {sorted(missing)}")
    sig = {
        "timed": "times" in row,
        "conditions": sorted(set(cond) | (inverse.keys() & raw.keys())),
        "maps": sorted(maps),
        "signals": {k: [v["unit"], v.get("kind", "command")] for k, v in waves.items()},
        "available": sorted(raw),
        "features": names,
    }
    if geom and surface:
        sig["world_parts"] = True
    if sdf is not None:
        sig["sdf"] = sdf
    if row.get("map_times"):
        sig["map_times"] = sorted(row["map_times"])
    if origin is not None:
        sig["forecast"] = True
    if signature is not None:
        expected_sdf = signature.get("sdf")
        if expected_sdf and expected_sdf["map"] in omitted and not geom:
            expected_sdf = None  # An unused map and its declaration can be omitted together.
        if sdf != expected_sdf:
            raise ValueError(f"{row['id']}: changed SDF definition")
        if set(sig.get("map_times", [])) != set(signature.get("map_times", [])) - omitted:
            raise ValueError(f"{row['id']}: supply the fitted map_times channels")
        if sig.get("forecast") != signature.get("forecast"):
            raise ValueError(f"{row['id']}: expected the fitted origin_time convention")
        if "fixed_origin" in signature and origin != signature["fixed_origin"]:
            raise ValueError(f"{row['id']}: expected the fixed training origin_time {signature['fixed_origin']}")
        if signature.get("elapsed"):
            sig["elapsed"] = True
        expected = {k: v for k, v in signature["signals"].items() if k not in sensors}
        if (sig["signals"] != expected or sig["timed"] != signature["timed"]
                or set(cond) - set(signature["conditions"]) or set(maps) - set(signature["maps"])):
            raise ValueError(f"{row['id']}: different feature, time or channel definition. Expected {signature}")
    domains = domain_masks(raw, spec, spec.get("masks", {}))
    return Sample(row["id"], axes, t, raw, names, sig, physical_id(spec, row, maps, waves=waves),
                  domains, realized, (*maps, *geometry), origin, row.get("grid"), requested, layouts)


def physical_id(spec, row, maps, *, waves=None, ordered_links=False):
    """Pair raw physical inputs, independently of engineered channels and labels."""
    supplied = {k: row[k] for k in CASE - {"id", "maps"} if k in row}
    geometry = supplied.get("geometry", {})
    if not ordered_links and geometry.get("links"):
        # All supported links are undirected, keyed by a unique pair of part IDs.
        links = []
        for link in geometry["links"]:
            a, b = sorted((link["a"], link["b"]))
            links.append(dict(link, a=a, b=b))
        supplied["geometry"] = dict(geometry, links=sorted(links, key=lambda e: (e["a"], e["b"])))
    if "signals" in supplied:
        supplied["signals"] = known_waveforms(spec, row) if waves is None else waves
    scope = {
        k: spec[k] for k in ("grid", "units", "measure", "geometry_units", "drives", "map_grids", "surface") if k in spec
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


def domain_masks(inputs, spec, masks):
    """Physical domains are independent of missing truth and scoring regions."""
    check_keys(masks, spec["targets"], "target masks")
    for key in masks.values():
        check_mask_unit(spec, key)
    return {name: binary_mask(inputs, key) for name, key in masks.items()}


def domain_fields(fields, domains):
    """Mark undefined field values without changing the supplied arrays."""
    if not domains:
        return fields
    result = dict(fields)
    for name, domain in domains.items():
        if name in fields:
            result[name] = fields[name].masked_fill(~domain, float("nan"))
    return result


def selection_mask(sample, spec, values, key):
    return _array(values.get(key), sample.shape, key, spatial=True,
                  permutation=_permutation(sample.axes, spec["grid"]))


def truth_fields(sample, spec, values, *, canonical=False):
    teachers = spec.get("teachers", {})
    check_keys(values, spec["targets"].keys() | teachers.keys(), "truth")
    permutation = None if canonical else _permutation(sample.axes, spec["grid"])
    fields = {}
    for k, a in values.items():
        if k in teachers:
            rule = teachers[k]
            if "points" in rule:
                spatial = (len(rule["points"]),)
            else:
                section = rule["section"]
                spatial = tuple(len(section[j]) for j in "vu" if j in section)
            shape = (len(rule.get("times", sample.t)), *spatial)
            fields[k] = _array(a, shape, k, target=True)
        else:
            fields[k] = _array(a, sample.shape, k, target=True, permutation=permutation)
    return domain_fields(fields, sample.domains)
