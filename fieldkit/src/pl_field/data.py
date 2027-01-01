"""Read, validate and materialize the physical inputs and fields of a trajectory."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from decimal import Context, Decimal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import torch

from .geometry import assembly_fields, assembly_inputs, distance_controls, geometry_unit, surface_frame
from .grid import bracket, map_shape, point_sources, read_point_layout
from .history import INPUT_KEYS, input_digest, trajectory_inputs
from .signals import known_waveforms, signal_data, signal_unit, waveform_inputs
from .units import valid_unit

FilePath = str | os.PathLike[str]

if TYPE_CHECKING:
    from jaxtyping import Bool, Float64

    Axis = Float64[torch.Tensor, "_nodes"]  # Different axes need not have equal lengths.
    Clock = Float64[torch.Tensor, "frames"]
    Domain = Bool[torch.Tensor, "frames *space"]
else:
    Axis = Clock = Domain = torch.Tensor

SPEC = {
    "grid",
    "surface",
    "map_grids",
    "targets",
    "teachers",
    "inputs",
    "units",
    "features",
    "differences",
    "reciprocals",
    "signal_options",
    "forecast_start",
    "drives",
    "physics",
    "measure",
    "masks",
    "geometry_units",
    "physical_scales",
    "save_inputs",
}
CASE = {"id", "maps", *INPUT_KEYS}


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


def load(path: FilePath):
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


def save(path: FilePath, obj) -> None:
    Path(path).write_text(
        json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


@contextmanager
def staged_output(path: FilePath):
    """Publish a new result directory only after all files have been written."""
    dest = Path(path)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as work:
        folder = Path(work) / "result"
        folder.mkdir()
        yield folder
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        folder.rename(dest)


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


@contextmanager
def open_npz(path, *, evaluation=False):
    with np.load(path, allow_pickle=False) as z:
        comment = z.zip.comment
        tag = comment if comment.startswith(PREDICTION) else None
        if evaluation and tag is not None:
            raise ValueError(f"{path}: prediction NPZ cannot serve as validation or held-out truth")
        yield z, tag


def arrays(value, root, *, evaluation=False):
    if isinstance(value, str):
        with open_npz(Path(root) / value, evaluation=evaluation) as (archive, _):
            value = dict(archive)
    if not isinstance(value, dict):
        raise ValueError("expected name -> array or an NPZ path")
    for key, a in value.items():
        if np.iscomplexobj(a):
            raise ValueError(f"{key}: real arrays required, separate real and imaginary parts")
    return value


def require_names(names, label):
    for name in names:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", name) or name in {
            "x",
            "y",
            "z",
            "t",
            "file",
        }:
            raise ValueError(f"{label}: unsafe or reserved name {name}")


def check_mask_unit(spec, name, realized=None):
    if not isinstance(name, str) or not name:
        raise ValueError("mask requires an input name")
    if name in spec.get("reciprocals", {}) and realized is None:
        return  # Validate scalar factors first.
    unit = input_unit(spec, name, realized)
    # A waveform can supply its unit at realization. Bare tensor masks have no schema.
    if unit is None and ("targets" not in spec or (
        realized is None and name not in spec.get("units", {})
    )):
        return
    if unit != "1":
        raise ValueError(f"{name}: mask requires unit '1'")


def physics_terms(spec, terms):
    if not isinstance(terms, (list, tuple)):
        raise ValueError("physics must be an array of terms, use [] to skip checks")
    result = [{"measure": spec.get("measure", "cartesian"), **term} for term in terms]
    for term in result:
        if "mask" in term:
            check_mask_unit(spec, term["mask"])
    return result


def input_unit(spec, key, realized):
    """Resolve units from the supplied input, including saved waveforms."""
    if key in spec.get("units", {}):
        return spec["units"][key]
    if key in spec.get("differences", {}):
        return spec["units"][spec["differences"][key][0]]
    if key in spec.get("reciprocals", {}):
        factors = [spec.get("units", {}).get(k) for k in spec["reciprocals"][key]]
        if None in factors:
            return None
        return "1" + "".join(f"/({u})" for u in factors if u != "1")
    # Only assembled cases reserve these identifiers. Bare physics tensors
    # have no field declarations, and waveform features use dotted names.
    if "targets" in spec and key.startswith("geom_") and key.isidentifier():
        return geometry_unit(key, spec)
    channel, _, feature = key.partition(".")
    if key.startswith("drive_") and key.isidentifier():
        channel = spec.get("drives", {}).get(key[6:])
        feature = "value"
    waves = realized or spec.get("signal_options", {}).get("channels", {})
    return signal_unit(channel, feature, waves)


def saved_inputs(config, available=None):
    names = config.get("save_inputs", [])
    if not isinstance(names, list) or not all(isinstance(k, str) and k for k in names):
        raise ValueError("save_inputs must list input channels")
    if available is not None and (missing := set(names) - available.keys()):
        raise ValueError(f"unavailable save_inputs: {sorted(missing)}")
    return names


def grid_axes(spec):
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
    if spec.get("measure", "cartesian") not in ("cartesian", "axisymmetric"):
        raise ValueError("measure must be cartesian or axisymmetric")
    if spec.get("measure") == "axisymmetric":
        if len(axes) != 2 or grid.get("x_edges", axes["x"])[0] < 0:
            raise ValueError("axisymmetric grid requires 2D with x radius >= 0")
    return axes


def _field_axes(spec, row, axes):
    query = None
    if "grid" in row:
        other = row["grid"]
        check_keys(other, axes, "case grid")
        if other.keys() != axes.keys() or "x_edges" in spec["grid"]:
            raise ValueError("case grid requires the same nodal axes")
        refined = {k: vector(other[k], k, 2) for k in axes}
        for k, axis in refined.items():
            if axis[0] != axes[k][0] or axis[-1] != axes[k][-1]:
                raise ValueError(f"{k}: keep the fitted coordinate bounds")
        # A repeated default grid is still the same support. Retain the original
        # request for matching, but only change computational layout if it moved.
        if any(not torch.equal(axis, axes[k]) for k, axis in refined.items()):
            axes = refined
            query = other
    return axes, query


def _query_times(row):
    """Output times before any forecast origin is prepended."""
    t = vector(row.get("times", [0.0]), "times")
    if "origin_time" in row:
        origin = row["origin_time"]
        if (type(origin) not in (float, int) or not math.isfinite(origin)
                or "times" not in row or origin > t[0]):
            raise ValueError(f"{row['id']}: origin_time must be finite and no later than the first query")
    return t


def map_channels(group, drives):
    """Driven distributions share the grid where their terminal weights are generated."""
    generated = group.get("geometry", [])
    keys = group.get("maps", []) + generated
    if generated:
        keys.extend("drive_" + port for port in drives)
    return keys


def map_layouts(spec):
    """Resolve fixed meshes once. Case-specific point groups remain declarations."""
    layouts = {}
    groups = spec.get("map_grids", {})
    if not isinstance(groups, dict):
        raise ValueError("map_grids must name source layouts")
    require_names(groups, "map grids")
    parts_grid = False
    drives = spec.get("drives", {})
    units = spec.get("units", {})
    for name, group in groups.items():
        check_keys(group, {"grid", "maps", "geometry", "points", "weights", "parts", "weight_unit", "measure"},
                   f"map_grids.{name}")
        maps, generated = group.get("maps", []), group.get("geometry", [])
        if not all(isinstance(seq, list) and all(isinstance(k, str) for k in seq)
                   for seq in (maps, generated)):
            raise ValueError(f"{name}: specify map or geometry names")
        if generated:
            if parts_grid or "points" in group or any(not k.startswith("geom_") for k in generated):
                raise ValueError("use one nodal grid for generated geom_ channels")
            parts_grid = True
            for port in drives:
                if "geom_port_" + port not in generated:
                    raise ValueError(f"{name}: include geom_port_{port} for the requested drive")
        keys = map_channels(group, drives)
        if (not keys or len(set(keys)) != len(keys) or set(keys) & layouts.keys()
                or not set(maps) <= units.keys() or (set(keys) - set(maps)) & units.keys()):
            raise ValueError(f"{name}: specify distinct declared maps and generated channels")
        if set(keys) & set(spec.get("masks", {}).values()):
            raise ValueError("domain masks must be supplied on the requested grid")
        variable = isinstance(group.get("points"), str)
        if not variable and ("parts" in group or "weight_unit" in group):
            raise ValueError(f"{name}: parts and weight_unit require points from case maps")
        if "points" in group:
            if "grid" in group:
                raise ValueError(f"{name}: choose points or grid")
            if "measure" in group:
                raise ValueError(f"{name}: use weights for points, measure requires a nodal grid")
            if "weight_unit" in group and ("weights" not in group or group["weight_unit"] not in ("m", "m2", "m3")):
                raise ValueError(f"{name}: specify weights with weight_unit m, m2 or m3")
            axes = group if variable else read_point_layout(group)
        else:
            grid = group.get("grid")
            if not isinstance(grid, dict) or "weights" in group or "x_edges" in grid:
                raise ValueError(f"{name}: supply a nodal grid")
            axes = grid_axes(group)
            if axis_permutation(axes, grid):
                raise ValueError(f"{name}: supply maps in canonical order {''.join(reversed(axes))}")
        layouts.update(dict.fromkeys(keys, axes))
    _point_names(spec, units.keys() | layouts.keys())
    return layouts


def _point_names(spec, reserved):
    names = set()
    for _, refs in point_sources(spec):
        require_names(refs.values(), "point arrays")
        for ref in refs.values():
            _input_name(spec, ref)
            if ref in reserved or ref in names:
                raise ValueError(f"duplicate point array or input {ref}")
            names.add(ref)
    return names


def _point_order(layout, values, owners):
    """Canonical point order, including ties at interfaces. Part numbers are local names."""
    cols = list(layout["points"].numpy().T)
    if "weights" in layout:
        cols.append(layout["weights"].numpy())
    order = np.lexsort(tuple(reversed(cols)))
    different = np.zeros(len(order) - 1, dtype=bool)
    for col in cols:
        different |= col[order[1:]] != col[order[:-1]]
    # Do not sort whole time histories when positions already identify each row.
    if not different.all():
        attributes = [row for name in sorted(values) for row in np.atleast_2d(values[name])]
        order = np.lexsort(tuple(reversed(cols + attributes)))
        for col in attributes:
            different |= col[order[1:]] != col[order[:-1]]
    if owners is None:
        return order
    # Rank each distinct row. A part is identified by the multiset of its rows,
    # even when different parts occupy the very same coordinates.
    ranks = np.r_[0, different.cumsum()].astype(">i8")
    grouped = owners[order]
    group_order = grouped.argsort(kind="stable")
    runs = np.split(group_order, np.flatnonzero(np.diff(grouped[group_order])) + 1)
    runs.sort(key=lambda run: ranks[run].tobytes())
    layout["parts"] = torch.from_numpy(np.repeat(np.arange(len(runs), dtype=np.int64), list(map(len, runs))))
    return order[np.concatenate(runs)]


def _bound_columns(group, refs, keys):
    names = keys & set(group["maps"])
    sites = set(refs.values())
    if (names and sites - keys) or (not names and keys & sites):
        raise ValueError(f"{group['points']}: supply point arrays {list(refs.values())} with their maps")
    return names


def resolve_maps(spec, layouts, maps, *, stored=False, signature=None):
    """Bind an independent layout per case, keeping placement out of feature channels."""
    sites = {}
    for group, refs in point_sources(spec):
        names = _bound_columns(group, refs, maps.keys())
        if not names:
            continue  # A prediction may omit unused inputs.
        if not sites:
            layouts, maps = dict(layouts), dict(maps)
        source = {k: np.asarray(maps.pop(key), order="C") for k, key in refs.items()}
        layout = read_point_layout(source)
        n, d = layout["points"].shape
        if signature is not None and any(signature.get("point_dimensions", {}).get(k) != d for k in names):
            raise ValueError(f"{refs['points']}: changed input point dimension")
        owners = source.get("parts")
        if owners is not None and (owners.shape != (n,) or owners.dtype.kind not in "iu"):
            raise ValueError(f"{refs['parts']}: supply one integer part identifier per point")
        if "weight_unit" in group:
            layout["weight_unit"] = group["weight_unit"]
        if stored:
            # The archive already uses the model's order, even after clock interpolation.
            if owners is not None:
                layout["parts"] = torch.as_tensor(owners, dtype=torch.int64)
        else:
            values = {k: np.asarray(maps[k], dtype=np.float64) for k in names}
            for k, v in values.items():
                if v.ndim not in (1, 2) or v.shape[-1] != n:
                    raise ValueError(f"{k}: maps require [{n}] or [time, {n}]")
            order = _point_order(layout, values, owners)
            for k in ("points", "weights"):
                if k in layout:
                    layout[k] = layout[k][order]
            maps.update({k: v[..., order] for k, v in values.items()})
        layouts.update(dict.fromkeys(group["maps"], layout))
        sites.update({ref: layout[k].numpy() for k, ref in refs.items()})
    return layouts, maps, sites


def point_arrays(spec, sample):
    """Save one copy of each point layout alongside its associated columns."""
    result = {}
    for group, refs in point_sources(spec):
        if sample.raw.keys() & set(group["maps"]):
            layout = sample.map_axes[group["maps"][0]]
            result.update({ref: layout[k].numpy() for k, ref in refs.items()})
    return result


def _surface(spec):
    surface = spec["surface"]
    surface_frame(surface)
    axes = grid_axes(spec)
    if len(axes) != 2 or "x_edges" in spec["grid"] or spec.get("measure") == "axisymmetric":
        raise ValueError("surface needs a nodal 2D grid, world origin [m] and two orthonormal directions")


def named_units(value, key):
    """Resolve external declarations once. None means unknown, "1" means dimensionless."""
    if isinstance(value, list):
        require_names(value, key)
        if len(set(value)) != len(value):
            raise ValueError(f"{key}: duplicate names")
        return dict.fromkeys(value)
    if not isinstance(value, dict) or any(
        u is not None and not valid_unit(u) for u in value.values()
    ):
        raise ValueError(f"{key} must specify units by name")
    require_names(value, key)
    return dict(value)


def _input_units(config):
    units = config.get("units", {})
    if not isinstance(units, dict):
        raise ValueError("units must specify units by name")
    units = named_units(units, "units")
    if "inputs" in config:
        if not isinstance(config["inputs"], list):
            raise ValueError("inputs must list condition and map names")
        declared = named_units(config["inputs"], "inputs")
        check_keys(units, declared, "units")
        units = {**declared, **units}
    return units


def _check_differences(differences, units):
    if not isinstance(differences, dict):
        raise ValueError("differences must map feature names to pairs of scalar conditions")
    require_names(differences, "differences")
    for name, pair in differences.items():
        if not name.isidentifier():
            raise ValueError(f"{name}: use a simple identifier for a difference")
        if name in units:
            raise ValueError(f"duplicate or reserved feature {name}")
        if (not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
                or not all(isinstance(k, str) and k in units for k in pair)):
            raise ValueError(f"{name}: specify two distinct original conditions")
        left, right = pair
        if units[left] is None or units[left] != units[right]:
            raise ValueError(f"{name}: declare the same unit for {left} and {right}")


def spec_from(config, *, inputs_only=False):
    spec = {k: v for k, v in config.items() if k in SPEC and k != "inputs"}
    if "units" in config or "inputs" in config:
        spec["units"] = _input_units(config)
    if "differences" in spec:
        _check_differences(spec["differences"], spec.get("units", {}))
    if "geometry_units" in spec:
        if not isinstance(spec["geometry_units"], dict):
            raise ValueError("geometry_units must specify units by name")
        spec["geometry_units"] = named_units(spec["geometry_units"], "geometry_units")
    targets = spec["targets"] = named_units(spec.get("targets", {}), "targets")
    if not inputs_only and not targets:
        raise ValueError("targets cannot be empty")
    if "teachers" in spec:
        # A profile samples the field itself. Keep the existing saved form.
        teachers = spec["teachers"]
        if not isinstance(teachers, dict) or not all(
            isinstance(r, dict) and isinstance(r.get("field"), str) for r in teachers.values()
        ):
            raise ValueError("teachers must map names to field profiles")
        spec["teachers"] = {
            name: {"unit": targets.get(rule["field"]), **rule}
            for name, rule in teachers.items()
        }
    if "surface" in spec:
        _surface(spec)
    saved_inputs(spec)
    check_scales(spec.get("physical_scales", {}), spec["targets"], "physical_scales")
    spec["physics"] = physics_terms(spec, spec.get("physics", []))
    return spec


def _input_name(config, name):
    if name in config.get("teachers", {}):
        raise ValueError(f"input {name} conflicts with an observation teacher")
    if name in config.get("targets", {}) or name in {"x", "y", "z", "t"}:
        raise ValueError(f"duplicate or reserved feature {name}")


def _check_sources(row, maps, units, *, complete):
    conditions = row.get("conditions", {})
    if not isinstance(conditions, dict):
        raise ValueError("conditions must be a mapping")
    supplied = conditions.keys() | maps
    if conditions.keys() & maps or supplied - units.keys() or (complete and supplied != units.keys()):
        raise ValueError(f"{row['id']}: conditions + maps must match declared inputs {list(units)}")
    return units.keys() - supplied


def file_identities(path):
    """Compare path aliases and hard links without opening a withheld label."""
    path = Path(path).resolve()
    identities: list[Path | tuple[int, int]] = [path]
    try:
        stat = path.stat()
    except (FileNotFoundError, PermissionError):
        return identities
    if stat.st_ino:
        identities.append((stat.st_dev, stat.st_ino))
    return identities


def check_input_headers(config, root, cases):
    # Development exports include held-out inputs. Inspect unique archive headers
    # only after ruling out label aliases, without loading any teacher or grid.
    units = _input_units(config)
    sites = _point_names(config, units)
    for name in units:
        _input_name(config, name)
    archives = {}
    for row in cases:
        maps = row.get("maps", {})
        if isinstance(maps, str):
            if maps not in archives:
                with np.load(Path(root) / maps, allow_pickle=False) as archive:
                    archives[maps] = set(archive.files)
            names = archives[maps]
        elif isinstance(maps, dict):
            names = maps.keys()
        else:
            raise ValueError("maps must be a mapping or an NPZ path")
        for group, refs in point_sources(config):
            _bound_columns(group, refs, names)
        _check_sources(row, names - sites, units, complete=False)


def stream_digest(handle):
    handle.seek(0)
    digest = sha256()
    for block in iter(lambda: handle.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def file_digest(path):
    with path.open("rb") as handle:
        return stream_digest(handle)


def _array(a, shape, label, *, target=False, spatial=False, permutation=None, owned=False):
    # Tensor inputs can be live model outputs. Preserve their graph and device.
    # An array read from our own NPZ needs no second snapshot.
    convert = np.asarray if owned else np.array
    v = a if isinstance(a, torch.Tensor) else torch.from_numpy(convert(a, dtype=np.float64))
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


def axis_permutation(axes, grid):
    expected = "".join(reversed(axes))
    order = grid.get("order", expected)
    if not isinstance(order, str) or sorted(order) != list(axes):
        raise ValueError("grid order must list each spatial axis once")
    return None if order == expected else tuple(order.index(k) for k in expected)


class _FieldViews(Mapping):
    """A mapping of independent arrays. A slice need not pin every parent array."""

    def __init__(self, entries, buffer):
        self.entries = entries
        self.buffer = buffer

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def __contains__(self, name):
        return name in self.entries

    def __getitem__(self, name):
        entry = self.entries[name]
        return entry() if callable(entry) else entry

    def __setitem__(self, name, value):
        self.entries[name] = self.buffer.pack(value)


def field_view(fields, frames=None, *, preserve=(), keys=None):
    """Subset labels or a calculation clock without materializing file-backed fields."""
    names = fields.keys() if keys is None else keys
    if isinstance(fields, _FieldViews):
        entries = {k: fields.entries[k] if frames is None or k in preserve
                   else lambda key=k: fields[key][frames] for k in names}
        return _FieldViews(entries, fields.buffer)
    return {k: fields[k] if frames is None or k in preserve else fields[k][frames] for k in names}


def compact_view(value: torch.Tensor) -> torch.Tensor:
    """Keep one element per broadcast axis, preserving rank and storage order."""
    strides = value.stride()
    if 0 not in strides:
        return value
    return value[tuple(slice(1) if stride == 0 else slice(None) for stride in strides)]


class CaseBuffer:
    """Keep a small working set in RAM, then map private snapshots on demand.

    Keep training inputs compact. For a split prediction, write each CPU
    block directly to its place in a fresh file shared by the output fields.
    """

    def __init__(self):
        self.remaining: int | None = 128 << 20
        self.file = None

    def needs_storage(self, size):
        return self.remaining is not None and size > self.remaining

    def _write(self, array, offset=None):
        if self.file is None:
            from tempfile import TemporaryFile
            from weakref import finalize
            self.file = TemporaryFile(buffering=0)
            finalize(self, self.file.close)
        # Mapping a previous entry can reposition the shared file descriptor.
        offset = self.file.seek(0, os.SEEK_END) if offset is None else self.file.seek(offset)
        view = array.data.cast("B")
        while view:
            written = self.file.write(view)
            if not written:
                raise OSError("incomplete temporary array")
            view = view[written:]
        return offset

    def _map(self, offset, shape, dtype, mode):
        assert self.file is not None
        return torch.from_numpy(np.memmap(self.file, mode=mode, offset=offset, shape=shape, dtype=dtype))

    def write_frames(self, values, start, count):
        """Use one fresh buffer per trajectory. Each quantity occupies a contiguous time series."""
        if not start:
            size = count * sum(v[0].numel() * v.element_size() for v in values.values())
            if not self.needs_storage(size) or any(v.device.type != "cpu" for v in values.values()):
                return None
        entries, offset = {}, 0
        for name, value in values.items():
            stride = value[0].numel() * value.element_size()
            array = value.contiguous().numpy()
            try:
                self._write(array, offset + start * stride)
            except OSError:
                return None
            # Only expose completed frames, so a later failed write can recover the prefix.
            shape = (start + len(value), *value.shape[1:])

            def read(shape=shape, dtype=array.dtype, offset=offset):
                return self._map(offset, shape, dtype, "r+")

            entries[name] = read
            offset += count * stride
        return _FieldViews(entries, self)

    def pack(self, value):
        if value is None or self.remaining is None:
            return value
        shape = value.shape
        compact = compact_view(value)
        size = compact.numel() * value.element_size()
        if size <= self.remaining:
            self.remaining -= size
            return value
        # Keep transposed dense inputs in their original order of storage.
        order = sorted(range(compact.ndim), key=compact.stride, reverse=True)
        restore = tuple(order.index(i) for i in range(len(order)))
        array = compact.permute(order).contiguous().numpy()
        dims, dtype = array.shape, array.dtype
        try:
            offset = self._write(array)
        except OSError:
            # Scratch space is optional. Already mapped entries remain valid.
            self.remaining = None
            return value

        def read():
            return self._map(offset, dims, dtype, "c").permute(restore).expand(shape)

        return read

    def keep(self, fields):
        views = _FieldViews({}, self)
        for name, value in fields.items():
            views[name] = value
        return views if self.file is not None else views.entries

    def overlay(self, fields):
        """Only transformed labels need new storage for a candidate."""
        if isinstance(fields, _FieldViews):
            return _FieldViews(fields.entries.copy(), self)
        return dict(fields)


@dataclass
class Sample:
    id: str
    axes: dict[str, Axis]
    t: Clock
    raw: Mapping[str, torch.Tensor]
    names: list[str]
    signature: dict
    fingerprint: str
    domains: Mapping[str, Domain]
    realized: dict | None = None
    origin_time: float | None = None
    query_grid: dict | None = None
    requested: slice = field(default_factory=lambda: slice(None))
    map_axes: dict = field(default_factory=dict)
    trajectory: str | None = None
    input_history: str = "unverified"
    # Only a shortened predictor view needs a link to its full equation support.
    physics_sample: Sample | None = field(default=None, repr=False)

    def frame_slice(self, section: slice):
        """View an already realized clock, preserving any internal origin in the first block."""
        return replace(self, t=self.t[section], requested=slice(None) if section.start else self.requested,
                       raw=field_view(self.raw, section), domains=field_view(self.domains, section))

    def at_outputs(self):
        """Drop the internal origin frame before reporting or comparing requested frames."""
        return self.frame_slice(self.requested) if self.requested.start else self

    def forecast_metadata(self):
        if self.origin_time is None:
            return {}
        clock = dict(origin_time=self.origin_time, forecast_start=self.signature["forecast_start"])
        if self.requested.start:
            clock["physics_times"] = self.t.tolist()
        return clock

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
    return (len(t), *map_shape(axes))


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
    """Restore physical support. Only maps from a saved archive may share their storage."""
    axes, query = _field_axes(spec, row, grid_axes(spec))
    t = _query_times(row)
    axes = {k: v.to(device=device) for k, v in axes.items()}
    shape = _shape(axes, t)
    layouts, maps, _ = resolve_maps(spec, map_layouts(spec), maps, stored=True)
    masks = spec.get("masks", {})
    if external_fields is not None:
        order = axis_permutation(axes, spec["grid"])
        raw = _FieldMaps({k: v for k, v in maps.items() if k not in layouts}, shape, order, device)
        check_keys(masks, spec["targets"], "target masks")
        masks = {k: name for k, name in masks.items() if k in external_fields}
    else:
        # Saved support is canonical. Validate the whole archive, including source grids.
        raw = {}
        for k, v in maps.items():
            expected = _shape(layouts[k], t) if k in layouts else shape
            raw[k] = _array(v, expected, k, spatial=True, owned=True).to(device=device)
        for k, v in row.get("conditions", {}).items():
            if type(v) not in (float, int):
                raise ValueError(f"condition {k} must be a scalar")
            value = _array(v, shape, k)
            if k in raw and not torch.equal(raw[k], value):
                raise ValueError(f"{row['id']}: inconsistent saved condition {k}")
            raw[k] = value
    domains = domain_masks(raw, spec, masks, row.get("realized"))
    return Sample(row["id"], axes, t.to(device=device), raw, [], {"timed": timed}, fingerprint, domains,
                  realized=row.get("realized"), origin_time=row.get("origin_time"), query_grid=query, map_axes=layouts)


def feature_names(names, available):
    if (not isinstance(names, list) or not names or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names)) or not set(names).issubset(available)):
        raise ValueError(f"select nonempty unique features from {sorted(available)}, got {names}")
    return names


def map_values(spec, row, name, value, axes, t, layouts, *, check_only=False):
    """Validate source data and time coverage before sampling the requested maps."""
    order = None if name in layouts else axis_permutation(axes, spec["grid"])
    axes = layouts.get(name, axes)
    clocks = row.get("map_times", {})
    clock = t
    if name in clocks:
        if "times" not in row:
            raise ValueError(f"{name}: time-varying input requires explicit query times")
        clock = vector(clocks[name], name + " times", 2)
        if name in spec.get("masks", {}).values():
            raise ValueError(f"{name}: do not interpolate categorical masks")
    a = _array(value, _shape(axes, clock), name, spatial=True, permutation=order,
               owned=isinstance(row.get("maps"), str))
    if name not in clocks:
        return None if check_only else a
    if a.stride(0) == 0:
        raise ValueError(f"{name}: omit map_times for static inputs")
    try:
        i, j, f = bracket(clock, t)
    except ValueError as exc:
        raise ValueError(f"{name}: map_times must cover the calculation interval "
                         f"[{float(t[0])}, {float(t[-1])}] s, check forecast_start") from exc
    if check_only:
        return None
    return torch.lerp(a[i], a[j], f.reshape(-1, *(1,) * (a.ndim - 1)))


def case_layout(spec):
    axes = grid_axes(spec)
    axis_permutation(axes, spec["grid"])
    return axes, map_layouts(spec), {}


def input_times(spec, row, t=None, saved=None):
    """Resolve the forecast clock before sampling inputs. Only old assets infer it from physics."""
    if t is None:
        t = _query_times(row)
    origin = row.get("origin_time")
    if origin is None:
        if "forecast_start" in spec:
            raise ValueError("forecast_start requires origin_time")
        return t, slice(None), None
    if saved is None:
        start = spec.get("forecast_start", "origin")
    elif "forecast_start" in saved:
        start = saved["forecast_start"]
        if spec.get("forecast_start", start) != start:
            raise ValueError("changed forecast_start")
    else:
        initial = any(term.get("region") == "initial" for term in spec.get("physics", []))
        start = "origin" if initial else "first_query"
    if start not in ("origin", "first_query"):
        raise ValueError("forecast_start must be origin or first_query")
    if start == "origin" and origin < t[0]:
        return torch.cat([t.new_tensor([origin]), t]), slice(1, None), start
    return t, slice(None), start


def _check_fitted_inputs(row, actual, fitted, omitted, sensors):
    """A prediction can omit unused channels, but cannot change the source of a supplied value."""
    expected_sdf = fitted.get("sdf")
    if expected_sdf and expected_sdf["map"] in omitted and not row.get("geometry"):
        expected_sdf = None
    if actual.get("sdf") != expected_sdf:
        raise ValueError(f"{row['id']}: changed SDF definition")
    if set(actual.get("map_times", ())) != set(fitted.get("map_times", ())) - omitted:
        raise ValueError(f"{row['id']}: supply the fitted map_times channels")
    if actual.get("forecast") != fitted.get("forecast"):
        raise ValueError(f"{row['id']}: expected the fitted origin_time convention")
    if "fixed_origin" in fitted and row.get("origin_time") != fitted["fixed_origin"]:
        raise ValueError(f"{row['id']}: expected the fixed training origin_time {fitted['fixed_origin']}")
    expected = {k: v for k, v in fitted["signals"].items() if k not in sensors}
    if (actual["signals"] != expected or actual["timed"] != fitted["timed"]
            or set(row.get("conditions", ())) - set(fitted["conditions"])
            or set(actual["maps"]) - set(fitted["maps"])):
        raise ValueError(f"{row['id']}: different feature, time or channel definition. Expected {fitted}")


def _scalar_conditions(spec, row, omitted):
    cond = row.get("conditions", {})
    values = dict(cond)
    for k, v in cond.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"condition {k} must be a finite scalar")

    inverse = spec.get("reciprocals", {})
    if not isinstance(inverse, dict):
        raise ValueError("reciprocals must map feature names to condition names")
    require_names(inverse, "reciprocals")
    for name, (left, right) in spec.get("differences", {}).items():
        if name in inverse:
            raise ValueError(f"duplicate or reserved feature {name}")
        if left in omitted or right in omitted:
            omitted.add(name)
            continue
        if left not in cond or right not in cond:
            raise ValueError(f"{name}: {left} and {right} must be scalar conditions")
        # Subtract decimal setpoints before conversion to float so equal steps
        # such as 0.3 - 0.2 and 0.2 - 0.1 remain equal during design comparison.
        a, b = Decimal(str(cond[left])), Decimal(str(cond[right]))
        values[name] = float(Context(prec=34).subtract(a, b))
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
        if name in cond:
            raise ValueError(f"duplicate or reserved feature {name}")
        values[name] = 1.0 / denominator
    return values


def resolved_inputs(spec, row):
    """Resolve declarations once, independently of which features a model sees."""
    geometry = row.get("geometry", {})
    if not isinstance(geometry, dict):
        raise ValueError(f"{row['id']}: geometry must be an object")
    if geometry and "sdf" not in geometry:
        row = dict(row, geometry=assembly_inputs(geometry))
    waves = known_waveforms(spec, row)
    if waves:
        row = dict(row, signals=waveform_inputs(waves))
    return row


def case_sources(spec, row, root, layouts, signature=None):
    """Bind the supplied sources for both prediction and history, before sampling or feature selection."""
    row = resolved_inputs(spec, row)
    if row.get("signals") and "times" not in row:
        raise ValueError("signals require explicit times")
    maps = arrays(row.get("maps", {}), root)
    layouts, maps, sites = resolve_maps(spec, layouts, maps, signature=signature)
    return row, layouts, maps, sites


def _driven(weight, command):
    return torch.from_numpy(weight) * command.reshape(-1, *(1,) * weight.ndim)


def geometry_controls(spec, sample, row, known):
    """Comparison only. Preserve the original sample for prediction and pairing."""
    if not sample.signature.get("parts"):
        return
    selected = set(sample.names) - set(sample.signature["maps"]) - set(sample.signature["conditions"])
    drives = {p: ch for p, ch in spec.get("drives", {}).items() if "drive_" + p in selected}
    columns = {k for k in selected if k.startswith("geom_") and k.isidentifier()}
    columns.update("geom_port_" + p for p in drives)
    if not columns:
        return
    axes = sample.map_axes.get(next(iter(columns)), sample.axes)
    surface = spec["surface"] if sample.signature.get("world_parts") else None
    source = [a.numpy() for a in axes.values()]
    for local, fields in distance_controls(row["geometry"], source, surface, columns, known):
        values = {k: torch.from_numpy(v).expand_as(sample.raw[k]) for k, v in fields.items() if k in selected}
        for port, ch in drives.items():
            command = sample.raw[ch + ".value"][(slice(None),) + (0,) * len(sample.axes)]
            values["drive_" + port] = _driven(fields["geom_port_" + port], command)
        if any(not torch.equal(sample.raw[k], v) for k, v in values.items()):
            yield local, replace(sample, raw={**sample.raw, **values})


def case_data(spec, row, root=".", signature=None, *, legacy_units=False, layout=None, history=None,
              extra_inputs=None, record=None, transferred=False):
    """Materialize one case, optionally comparing prior inputs or recording the fit."""
    axes, layouts, previous = layout if layout is not None else case_layout(spec)
    axes, query = _field_axes(spec, row, axes)
    t, requested, start = input_times(spec, row, saved=signature)
    origin = row.get("origin_time")
    shape = _shape(axes, t)
    row, layouts, maps, sites = case_sources(spec, row, root, layouts, signature)
    waves = row.get("signals", {})
    units = spec.get("units", {})
    omitted = _check_sources(row, maps.keys(), units, complete=signature is None)
    sensors = set()
    if signature is not None:
        sensors = {k for k, (_, kind) in signature["signals"].items()
                   if kind == "observed" and k not in waves}
    if wrong := (layouts.keys() & units.keys()) - omitted - maps.keys():
        raise ValueError(f"{row['id']}: expected maps {sorted(wrong)} on declared grids")
    raw, available = {}, set()

    def reserve(name):
        _input_name(spec, name)
        if name in available or name in omitted or name in sites:
            raise ValueError(f"duplicate or reserved feature {name}")
        available.add(name)

    def add(name, v):
        reserve(name)
        raw[name] = _array(v, _shape(layouts[name], t) if name in layouts else shape, name)

    scalars = _scalar_conditions(spec, row, omitted)
    for k, v in scalars.items():
        add(k, v)
    # None denotes full inspection or a candidate using all available features.
    selected = None
    if extra_inputs is not None:
        selected = set(extra_inputs).union(spec.get("masks", {}).values())
        if signature is not None:
            selected.update(signature["features"])
    drives = spec.get("drives", {})
    geom = row.get("geometry", {})
    sdf = sdf_map = None
    if "sdf" in geom:
        check_keys(geom, {"sdf"}, "supplied geometry")
        sdf = geom["sdf"]
        check_keys(sdf, {"map", "inside", "boundary"}, "geometry.sdf")
        sdf_map = sdf.get("map")
    check_keys(row.get("map_times", {}), maps, "map_times")
    for k, v in maps.items():
        reserve(k)
        # Predictions preserve every supplied map for archives and design comparisons.
        unused = signature is None and selected is not None and k not in selected and k != sdf_map
        value = map_values(spec, row, k, v, axes, t, layouts, check_only=unused)
        if value is not None:
            raw[k] = value
    if sdf is not None:
        if (not isinstance(sdf_map, str) or sdf_map not in maps or units[sdf_map] != "m"
                or sdf.get("inside") != "negative" or not isinstance(sdf.get("boundary"), str)
                or not sdf["boundary"].strip() or sdf_map in row.get("map_times", {})
                or (len(t) > 1 and raw[sdf_map].stride(0) != 0)):
            raise ValueError("supply a static SDF map in m, inside negative, with a named boundary")
        geom = {}
    declared, geometry, world_parts = assembly_fields(
        spec, geom, axes, layouts, query, previous, selected, legacy_units=legacy_units,
        require_parts=signature is None or sdf is not None,
    )
    if geom and signature is not None and world_parts != signature.get("world_parts", False):
        raise ValueError(f"{row['id']}: changed local or world part coordinates")
    for k in declared:
        if selected is None or k in selected:
            add(k, torch.from_numpy(geometry[k]))
        else:
            reserve(k)
    # Always realize and constrain the supplied commands. A prediction that only
    # needs named channels need not integrate the other candidates' histories.
    signal_features, skipped, realized = signal_data(waves, t.numpy(), spec.get("signal_options", {}),
                                                    omitted=sensors, selected=selected)
    for k, v in signal_features.items():
        add(k, v.reshape(-1, *(1,) * len(axes)))
    for port, channel in drives.items():
        if port not in geom.get("terminals", {}) or channel not in waves:
            raise ValueError(f"{row['id']}: drives requires terminal {port} and signal {channel}")
        name = "drive_" + port
        if selected is not None and name not in selected:
            reserve(name)
            continue
        add(name, _driven(geometry["geom_port_" + port], torch.from_numpy(signal_features[channel + ".value"])))
    if signature is not None:
        names = feature_names(signature["features"], raw)
    elif selected is not None and "features" not in spec:
        # A candidate may request a missing channel. Let it report which one.
        names = sorted(raw)
    else:
        # A candidate can override the whole default list. Validate its names
        # against declarations; only candidates that use it need those arrays.
        names = feature_names(spec.get("features", sorted(raw)), available | skipped)
        for k in skipped.intersection(names):
            reserve(k)
    if signature is None:
        saved_inputs(spec, raw)
    sig = {
        "timed": "times" in row,
        "conditions": sorted(scalars),
        "signal_features": sorted(signal_features),
        "maps": sorted(maps),
        "signals": {k: [realized[k]["unit"], v["kind"]] for k, v in waves.items()},
        "available": sorted(available),
        "features": names,
    }
    if sites:
        sig["point_dimensions"] = {k: layouts[k]["points"].shape[1] for g, _ in point_sources(spec)
                                   for k in g["maps"] if k in maps}
    if geom:
        sig["parts"] = True
    if world_parts:
        sig["world_parts"] = True
    if sdf is not None:
        sig["sdf"] = sdf
    if row.get("map_times"):
        sig["map_times"] = sorted(row["map_times"])
    if origin is not None:
        sig["forecast"] = True
        sig["forecast_start"] = start
    if signature is not None:
        _check_fitted_inputs(row, sig, signature, omitted, sensors)
        if signature.get("elapsed"):
            sig["elapsed"] = True
    domains = domain_masks(raw, spec, spec.get("masks", {}), realized)
    # Fitting records the history once per split, without pairing a prediction.
    fingerprint = "" if record is not None else input_digest(spec, row, maps | sites)
    trajectory, input_history = None, "unverified"
    if history is not None or record is not None:
        # Even partial inputs can be compared within a design, but they cannot
        # establish whether the full trajectory was used during fitting.
        if omitted or sensors or (signature is not None and sig.get("parts") != signature.get("parts")):
            history = ()
        trajectory, input_history, repeated = trajectory_inputs(
            spec, row, maps, axes, layouts, t, known=history or (), record=record, sites=sites,
            transferred=transferred
        )
        if signature is None:
            # Fit on identical views for both spellings, after validating the original
            # arrays. Even roundoff in their moments can rotate a tied eigenspace.
            for name in repeated.keys() & raw.keys():
                # Detach the frame's storage from the otherwise retained full movie.
                raw[name] = raw[name][0].clone().expand_as(raw[name])
    return Sample(row["id"], axes, t, raw, names, sig, fingerprint,
                  domains, realized, origin, query, requested, layouts, trajectory, input_history)


def physical_id(spec, row, maps, *, canonical=False, ordered_links=False):
    """Pair references using the input representation recorded with the prediction."""
    if canonical:
        return input_digest(spec, resolved_inputs(spec, row), maps)
    if "signals" in row:
        row = dict(row, signals=known_waveforms(spec, row))
    return input_digest(spec, row, maps, legacy=True, ordered_links=ordered_links, normalize_zero=False)


def _binary(mask, label):
    values = compact_view(mask)
    if not ((values == 0) | (values == 1)).all():
        raise ValueError(f"expected binary {label}")
    return values.bool().expand_as(mask)


def binary_mask(inputs, key, spec, realized):
    """A case may be the only source of units for measured or commanded channels."""
    check_mask_unit(spec, key, realized)
    if key not in inputs:
        raise ValueError(f"mask not available: {key}")
    return _binary(inputs[key], f"mask {key}")


def domain_masks(inputs, spec, masks, realized):
    """Physical domains are independent of missing truth and scoring regions."""
    check_keys(masks, spec["targets"], "target masks")
    return {name: binary_mask(inputs, key, spec, realized) for name, key in masks.items()}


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
    mask = _array(values[key], sample.shape, key, spatial=True,
                  permutation=axis_permutation(sample.axes, spec["grid"]))
    return _binary(mask, f"selection mask {key} in {sample.id}")


def truth_fields(sample, spec, values, *, canonical=False):
    teachers = spec.get("teachers", {})
    check_keys(values, spec["targets"].keys() | teachers.keys(), "truth")
    permutation = None if canonical else axis_permutation(sample.axes, spec["grid"])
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
