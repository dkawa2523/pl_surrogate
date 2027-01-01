"""Check assemblies in metres before sampling them in world coordinates."""

import json
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .units import measure_unit


def _keys(obj, allowed, label):
    if not isinstance(obj, dict) or set(obj) - set(allowed):
        raise ValueError(f"{label}: expected a mapping with keys {sorted(allowed)}")


def _number(value, field):
    if (
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not np.isfinite(float(value))
    ):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _coords(value, label):
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite coordinates")
    return array.astype(float)


def _point(part, key, dim):
    point = _coords(part.get(key), key)
    if point.shape != (dim,):
        raise ValueError(f"{key} needs {dim} coordinates")
    return point


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _distance(points, vertices):
    """Signed Euclidean distance to a simple polygon, negative inside."""
    inside = np.zeros(points.shape[:-1], dtype=bool)
    distance = np.full(inside.shape, np.inf)
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        edge = b - a
        rel = points - a
        fraction = np.clip((rel @ edge) / (edge @ edge), 0, 1)
        delta = rel - fraction[..., None] * edge
        distance = np.minimum(distance, np.hypot(delta[..., 0], delta[..., 1]))
        crosses = (a[1] > points[..., 1]) != (b[1] > points[..., 1])
        inside ^= crosses & ((_cross(edge, rel) > 0) == (edge[1] > 0))
    return np.where(inside, -distance, distance)


def _cuts(a, b, starts, ends, tol):
    """Locations on a→b intersected by other segments, and co-directed overlaps."""
    length = np.linalg.norm(b - a)
    direction = (b - a) / length
    u, v = starts - a, ends - a
    x, z = u @ direction, v @ direction
    y, w = _cross(direction, u), _cross(direction, v)
    y[np.abs(y) <= tol] = 0
    w[np.abs(w) <= tol] = 0
    cross = ((y <= 0) & (w > 0)) | ((w <= 0) & (y > 0))
    t = y[cross] / (y[cross] - w[cross])
    cuts = np.concatenate([x[y == 0], z[w == 0], x[cross] + t * (z[cross] - x[cross])])
    shared = (y == 0) & (w == 0) & (np.minimum(z, length) > np.maximum(x, 0) + tol)
    intersects = (
        (y == 0) & (w == 0) & (np.maximum(x, z) >= -tol) & (np.minimum(x, z) <= length + tol)
    )
    cuts = np.concatenate([cuts[(cuts >= -tol) & (cuts <= length + tol)], x[intersects]])
    return np.clip(cuts / length, 0, 1), np.any(shared)


def _polygon(vertices, tol):
    """Validate a simple polygon and orient its boundary counterclockwise."""
    ends = np.roll(vertices, -1, axis=0)
    edges = ends - vertices
    length = np.linalg.norm(edges, axis=1)
    if np.any(length <= tol):
        raise ValueError("polygon vertices must be distinct, without repeated closing point")
    prev = np.roll(edges, 1, axis=0)
    if np.any((np.abs(_cross(edges, prev)) <= tol * length) & ((edges * prev).sum(axis=1) < 0)):
        raise ValueError("polygon has a reversing edge")
    n = len(vertices)
    for i in range(n):
        other = (np.arange(n) - i) % n
        mask = (other > 1) & (other < n - 1)
        cuts, _ = _cuts(vertices[i], ends[i], vertices[mask], ends[mask], tol)
        if len(cuts):
            raise ValueError("self-intersecting polygon")
    area2 = _cross(vertices - vertices[0], edges).sum()
    if abs(area2) <= tol * length.sum():
        raise ValueError("degenerate polygon")
    return vertices if area2 > 0 else vertices[::-1]


def _enters(p, q, tol):
    # Both boundaries wind counterclockwise. On a shared edge, the same
    # orientation means that both interiors are on the same side.
    ends = np.roll(q, -1, axis=0)
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        cuts, shared = _cuts(a, b, q, ends, tol)
        if shared:
            return True
        if cuts.size:
            knots = np.unique(np.r_[0, cuts, 1])
            mid = (knots[:-1] + knots[1:]) / 2
            if np.any(_distance(a + mid[:, None] * (b - a), q) < -tol):
                return True
    return False


@dataclass
class _Body:
    points: np.ndarray  # polygon, circle centre, or opposite corners in 1D and 3D
    radius: float = 0

    def sdf(self, points):
        if self.points.shape[1] != 2:
            lo, hi = self.points
            # Outside, combine distances to the nearest face along each axis.
            # Inside, the largest signed component gives the nearest exit.
            offsets = [np.maximum(a - p, p - b) for p, a, b in zip(points, lo, hi)]
            if len(offsets) == 1:
                return offsets[0]
            x, y, z = offsets
            outside = np.hypot(np.hypot(x.clip(min=0), y.clip(min=0)), z.clip(min=0))
            return outside + np.minimum(np.maximum(np.maximum(x, y), z), 0)
        if self.radius:
            return np.linalg.norm(points - self.points[0], axis=-1) - self.radius
        return _distance(points, self.points)

    def extent(self):
        return self.points.min(axis=0) - self.radius, self.points.max(axis=0) + self.radius


def _planar_gap(left, right, tol):
    if left.radius:
        return right.sdf(left.points)[0] - left.radius
    if right.radius:
        return left.sdf(right.points)[0] - right.radius
    p, q = left.points, right.points
    dist = min(left.sdf(q).min(), right.sdf(p).min())
    if dist < -tol or _enters(p, q, tol) or _enters(q, p, tol):
        return -np.inf
    return dist


def _rotation(angle, dim):
    if dim == 2:
        a = np.deg2rad(_number(angle, "angle_deg"))
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    if dim == 1:
        return np.eye(1)
    turns = _coords(angle, "angle_deg")
    if turns.ndim == 0:
        turns = np.array([0, 0, turns.item()])
    if turns.shape != (3,) or np.any(turns % 90):
        raise ValueError("3D angle_deg needs quarter turns about z or [x, y, z]")
    basis = np.eye(3)
    for i, turn in enumerate(turns):
        u, v = (i + 1) % 3, (i + 2) % 3
        for _ in range(int((turn % 360) / 90)):
            basis[[u, v]] = -basis[v], basis[u]
    return basis


def assembly_inputs(geometry):
    """Resolve part and connection defaults before sampling or comparing inputs."""
    _keys(geometry, {"parts", "min_gap", "bounds", "links", "materials", "background", "terminals"}, "geometry")
    if not geometry:
        return geometry
    # Check the entire catalogue before omitting unused entries from comparison.
    materials = _mapping(geometry.get("materials", {}), "materials")
    props = None
    for name, values in materials.items():
        values = _mapping(values, name)
        if not values or props is not None and values.keys() != props:
            raise ValueError("all materials need the same set of properties")
        props = values.keys()
        for field, value in values.items():
            _number(value, field)
    if "background" in geometry and (
        not isinstance(geometry["background"], str) or geometry["background"] not in materials
    ):
        raise ValueError("unknown background material")
    parts = {}
    for name, raw in _mapping(geometry.get("parts"), "parts").items():
        part = _mapping(raw, name)
        material = part.get("material")
        if (materials or "material" in part) and (not isinstance(material, str) or material not in materials):
            raise ValueError(f"{name}: unknown material {material}")
        if "gain" in part and "terminal" not in part:
            raise ValueError(f"{name}: gain requires a terminal")
        if "angle_deg" in part and "center" in part and np.shape(part["center"]) == (1,):
            raise ValueError(f"{name}: angle_deg requires at least two dimensions")
        parts[name] = {"angle_deg": 0, "gain": 1, "boundary": {}, **part}
    if not parts:
        raise ValueError("geometry requires parts")
    pairs = geometry.get("links", [])
    if not isinstance(pairs, list) or not all(isinstance(pair, dict) for pair in pairs):
        raise ValueError("links must be a list of objects")
    gap = _number(geometry.get("min_gap", 0), "min_gap")
    links = [{"contact": False, "weight": 0, "min_gap": gap, "couplings": {}, **link} for link in pairs]
    return dict(geometry, parts=parts, links=links, min_gap=gap)


def history_assembly(geometry):
    """Reset clearance checks on the resolved assembly for input history only."""
    links = []
    for link in geometry["links"]:
        # A pair can exist solely to constrain distance. Named couplings, even zero, describe a relation.
        if link["contact"] or link["weight"] or link["couplings"]:
            pair = dict(link, min_gap=0)
            pair.pop("max_gap", None)
            links.append(pair)
    assembly = dict(geometry, min_gap=0, links=links)
    assembly.pop("bounds", None)
    return geometry if assembly == geometry else assembly


def used_materials(geometry):
    """Keep all properties of materials used by a part or the surrounding medium."""
    names = {part.get("material") for part in geometry["parts"].values()}
    names.add(geometry.get("background"))
    return {k: v for k, v in geometry["materials"].items() if k in names}


def _assemble(parts, dim):
    """Resolve parent frames without depending on the order of input parts."""
    dims = {"box": "size"}
    if dim == 2:
        dims.update(circle="radius", polygon="vertices")
    allowed = {"center", "shape", "material", "parent", "boundary", "terminal", "gain", "role", "angle_deg"}
    pending = set(parts)
    frames, bodies = {}, {}
    while pending:
        previous = len(pending)
        for name in sorted(pending):
            part = parts[name]
            shape = part.get("shape")
            if not isinstance(shape, str) or shape not in dims:
                raise ValueError(f"{name}: choose from {sorted(dims)} in {dim}D")
            _keys(part, allowed | {dims[shape]}, name)
            center = _point(part, "center", dim)
            rotation = _rotation(part["angle_deg"], dim)
            if "parent" in part:
                parent = part["parent"]
                if not isinstance(parent, str) or parent not in parts:
                    raise ValueError(f"{name}: unknown parent {parent}")
                if parent not in frames:
                    continue
                origin, basis = frames[parent]
                center = origin + basis @ center
                rotation = basis @ rotation
            frames[name] = center, rotation
            if shape == "circle":
                radius = _number(part.get("radius"), "radius")
                if radius <= 0:
                    raise ValueError(f"{name}: radius must be positive")
                body = _Body(center[None, :], radius)
            elif shape == "box":
                size = _point(part, "size", dim)
                if (size <= 0).any():
                    raise ValueError(f"{name}: size must be positive")
                if dim == 2:
                    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2
                    body = _Body(center + local @ rotation.T)
                else:
                    half = np.abs(rotation) @ size / 2
                    body = _Body(np.stack([center - half, center + half]))
            else:
                local = _coords(part.get("vertices"), "vertices")
                if local.ndim != 2 or local.shape[1] != 2 or len(local) < 3:
                    raise ValueError(f"{name}: expected at least three [x,y] vertices")
                body = _Body(center + local @ rotation.T)
            if not np.isfinite(body.points).all():
                raise ValueError(f"{name}: non-finite assembled coordinates")
            bodies[name] = body
            pending.remove(name)
        if len(pending) == previous:
            raise ValueError(f"cyclic parent relation: {sorted(pending)}")
    return bodies


def _shared_length(left, right, tol):
    """Length of coincident polygon edges after checking disjoint interiors."""
    if left.radius or right.radius:
        return 0.0
    total = 0.0
    for a, b in zip(left.points, np.roll(left.points, -1, axis=0)):
        length = np.linalg.norm(b - a)
        direction = (b - a) / length
        on_line = np.abs(_cross(direction, right.points - a)) <= tol
        shared = on_line & np.roll(on_line, -1)
        if shared.any():
            start = np.clip((right.points - a) @ direction, 0, length)
            total += np.abs(start - np.roll(start, -1))[shared].sum()
    return total


def _clearances(geometry, bodies, tol, dim):
    minimum = geometry["min_gap"]
    if minimum < 0:
        raise ValueError("min_gap cannot be negative")
    links, contacts = {}, {}
    for link in geometry["links"]:
        _keys(link, {"a", "b", "min_gap", "max_gap", "weight", "couplings", "contact"}, "link")
        if not isinstance(link["contact"], bool):
            raise ValueError("contact must be boolean")
        a, b = link.get("a"), link.get("b")
        if a == b or any(not isinstance(k, str) or k not in bodies for k in (a, b)):
            raise ValueError(f"invalid link {a}, {b}")
        key = tuple(sorted((a, b)))
        if key in links:
            raise ValueError(f"duplicate link {key}")
        links[key] = link

    extents = {name: body.extent() for name, body in bodies.items()}
    if "bounds" in geometry:
        limits = _coords(geometry["bounds"], "bounds")
        if limits.shape != (2 * dim,) or np.any(limits[:dim] >= limits[dim:]):
            raise ValueError("bounds need lower coordinates followed by upper coordinates")
        for name, (lo, hi) in extents.items():
            if np.any(lo < limits[:dim] - tol) or np.any(hi > limits[dim:] + tol):
                raise ValueError(f"{name} exceeds bounds")
    for a, b in combinations(sorted(bodies), 2):
        link = links.get((a, b), {})
        lo = _number(link.get("min_gap", minimum), "min_gap")
        hi = _number(link["max_gap"], "max_gap") if "max_gap" in link else np.inf
        if not 0 <= lo <= hi:
            raise ValueError(f"{a}, {b}: inconsistent gap range")
        low_a, high_a = extents[a]
        low_b, high_b = extents[b]
        spans = np.minimum(high_a, high_b) - np.maximum(low_a, low_b)
        contact = link.get("contact")
        if not contact and np.isinf(hi) and np.any(spans < -lo - tol):
            continue
        if dim == 2:
            gap = _planar_gap(bodies[a], bodies[b], tol)
        else:
            gap = -spans.min() if np.all(spans > 0) else np.linalg.norm(spans.clip(max=0))
        if gap < -tol:
            raise ValueError(f"{a}, {b}: parts overlap")
        if not lo - tol <= gap <= hi + tol:
            raise ValueError(f"{a}, {b}: gap {gap:g} m outside [{lo:g}, {hi:g}] m")
        if contact:
            if dim == 2:
                size = _shared_length(bodies[a], bodies[b], tol)
            else:
                shared = spans[spans > tol]
                size = np.prod(shared) if len(shared) == dim - 1 else 0.0
            if gap > tol or size <= (tol if dim == 2 else 0):
                raise ValueError(f"{a}, {b}: contact needs a shared face")
            contacts[a, b] = size
    return links, contacts


def _mapping(value, label):
    if not isinstance(value, dict) or any(not isinstance(k, str) or not k for k in value):
        raise ValueError(f"{label} needs a mapping with non-empty string keys")
    return value


def surface_frame(surface):
    """Return a plane's origin and unit vectors in the assembly's world frame."""
    _keys(surface, {"origin", "basis"}, "surface")
    origin = _coords(surface.get("origin"), "surface origin")
    basis = _coords(surface.get("basis"), "surface basis")
    if (origin.shape != (3,) or basis.shape != (2, 3)
            or not np.allclose(basis @ basis.T, np.eye(2), rtol=1e-10, atol=1e-12)):
        raise ValueError("surface needs world origin [m] and two orthonormal directions")
    return origin, basis


def geometry_unit(key, spec, *, dimension=None):
    """An assembled column inherits its source property or the grid length unit."""
    prop = key[5:]
    units = spec.get("geometry_units", {})
    if prop == "contact":
        if dimension is None:
            grid = next((g["grid"] for g in spec.get("map_grids", {}).values()
                         if key in g.get("geometry", ())), None)
            if grid is None and "surface" in spec:
                # On the same surface, parts can be local (2D) or world (3D).
                return units.get(prop)  # Checked at assembly against the actual parts.
            dimension = len((grid or spec["grid"]).keys() & set("xyz"))
        return measure_unit(dimension - 1)
    prefix, _, suffix = prop.partition("_")
    if prop == "sdf" or (prefix == "sdf" and suffix.isidentifier()):
        return "m"
    if prop in {"solid", "exposure", "count"} or (
        prefix in {"solid", "boundary", "port"} and suffix.isidentifier()
    ):
        return "1"
    if prefix == "near" and suffix.isidentifier():
        prop = suffix
    return units.get(prop)


def _attributes(geometry, links, contacts, unit_names):
    """Resolve channel names and coefficients even for a subset of sampled fields."""
    parts = geometry["parts"]
    materials = geometry.get("materials", {})
    ports = _mapping(geometry.get("terminals", {}), "terminals")
    props = set(next(iter(materials.values()), {}))
    if any(not k.isidentifier() for k in props | set(ports)):
        raise ValueError("property and terminal names must be identifiers")

    roles, connected, boundaries, relations = set(), set(), set(), set()
    for name, part in parts.items():
        if "role" in part:
            if not isinstance(part["role"], str) or not part["role"].isidentifier():
                raise ValueError("role must be an identifier")
            roles.add(part["role"])
        if "terminal" in part:
            port = part["terminal"]
            if not isinstance(port, str) or port not in ports:
                raise ValueError(f"{name}: unknown terminal {port}")
            connected.add(port)
            _number(part["gain"], "gain")
        for key, value in _mapping(part["boundary"], "boundary").items():
            _number(value, key)
            boundaries.add(key)
    for port, value in ports.items():
        if port not in connected:
            raise ValueError(f"terminal {port} not connected")
        _number(value, port)
    coefficients = {}
    for pair, link in links.items():
        row = {"geom_link": _number(link["weight"], "weight")}
        for key, value in _mapping(link["couplings"], "couplings").items():
            row["geom_link_" + key] = _number(value, key)
            relations.add(key)
        if pair in contacts:
            row["geom_contact"] = contacts[pair]
        coefficients[pair] = row
    if any(not k.isidentifier() for k in boundaries | relations):
        raise ValueError("boundaries and coupling names must be identifiers")
    if unit_names is not None:
        required = props | {"bc_" + k for k in boundaries} | {"link_" + k for k in relations}
        if any(row["geom_link"] for row in coefficients.values()):
            required.add("link")
        if any(ports.values()):
            required.add("drive")
        if missing := required - unit_names:
            raise ValueError(f"declare geometry_units for {sorted(missing)}")
    names = ["count", "sdf", "link", "drive", "exposure"]
    groups = {"bc": boundaries, "boundary": boundaries, "link": relations,
              "solid": roles, "sdf": roles, "port": ports}
    # Reserve derived columns even when their source is absent in this assembly.
    for prop in props:
        prefix, _, key = prop.partition("_")
        if (prop in names or prop in {"contact", "solid"}
                or (prefix in groups or prefix == "near") and key.isidentifier()):
            raise ValueError(f"material property {prop!r} conflicts with a geometry channel")
    if contacts:
        names.append("contact")
    names += [f"{prefix}_{k}" for prefix, keys in groups.items() for k in sorted(keys)]
    names += sorted(props) + ["near_" + k for k in sorted(props)]
    names = ["geom_" + name for name in names] + ["geom_solid"]
    return names, props, roles, coefficients


def encode_geometry(geometry: dict, x, y=None, z=None, *, channels=None, surface=None) -> dict[str, np.ndarray]:
    """Sample an assembly at ascending axes (m), returning arrays with x last."""
    return geometry_fields(assembly_inputs(geometry), x, y, z, channels=channels, surface=surface, required=None)[1]


def assembly_fields(spec, geom, axes, layouts, query, previous, selected, *, legacy_units, require_parts):
    """Sample one assembly on the requested mesh, reusing only static geometry."""
    channels = next((g["geometry"] for g in spec.get("map_grids", {}).values() if g.get("geometry")), None)
    if not geom:
        if channels and require_parts:
            raise ValueError("generated geometry requires parts")
        return (), {}, False
    drives = spec.get("drives", {})
    surface = None if channels else spec.get("surface")
    source = layouts[channels[0]] if channels else axes
    # Before world-space parts, geometry on a surface used local (u, v) coordinates.
    if surface and isinstance(geom.get("parts"), dict) and geom["parts"]:
        first = next(iter(geom["parts"].values()))
        if isinstance(first, dict) and "center" in first and np.shape(first["center"]) == (2,):
            surface = None
    # One assembly at a time within a fixed problem. Commands and input maps are never reused.
    required = None
    if selected is not None:
        required = frozenset(k for k in selected if isinstance(k, str) and k.startswith("geom_"))
        required = required.union("geom_port_" + p for p in drives if "drive_" + p in selected)
    key = json.dumps([geom, query if not channels else None], sort_keys=True, allow_nan=False), required
    prior, declared, geometry = previous.get("assembly", (None, None, None))
    if prior != key:
        unit_names = set(spec.get("geometry_units", {}))
        if legacy_units:
            unit_names.update(("link", "drive"))
        declared, geometry = geometry_fields(
            geom, *(a.numpy() for a in source.values()), channels=channels, surface=surface,
            required=required, unit_names=unit_names,
        )
        # World parts on a local surface retain their 3D contact area.
        dim = 3 if surface else len(source)
        for name in declared:
            given = spec.get("geometry_units", {}).get(name[5:])
            expected = geometry_unit(name, {}, dimension=dim)
            if given and expected and given != expected:
                raise ValueError(f"{name}: expected {expected}, got {given}")
        previous["assembly"] = key, declared, geometry
    return declared, geometry, bool(surface)


def _slabs(axes, surface):
    """Bound temporary distances by a slab, including when comparing two meshes."""
    shape = tuple(len(a) for a in reversed(axes))
    step = max(1, 2**18 // (shape[1] * shape[2])) if len(shape) == 3 else shape[0]
    for i in range(0, shape[0], step):
        slab = slice(i, i + step)
        coords = [*axes[:-1], axes[-1][slab]]
        if surface is not None:
            origin, basis = surface
            points = np.moveaxis(origin + np.stack(np.meshgrid(*coords), axis=-1) @ basis, -1, 0)
        elif len(axes) == 2:
            points = np.stack(np.meshgrid(*coords), axis=-1)
        else:
            points = np.meshgrid(*coords[::-1], indexing="ij", sparse=True)[::-1]
        yield slab, points


def _distance_controls(bodies, axes, surface, distance, known):
    """Compare sampled distances in metres. Never round a weight or a drive."""
    scale = max(max(abs(a[0]), abs(a[-1]), np.ptp(a)) for a in axes)
    if surface is not None:
        scale = max(scale, np.abs(surface[0]).max())
    eps = 8 * np.finfo(float).eps
    # A corner filters possible matches cheaply. All nodes must agree.
    _, corner = next(_slabs([a[:1] for a in axes], surface))
    names = sorted(bodies)
    # Index individual bodies, not names. A renamed part or an unused neighbour
    # must not change which distances the selected channels can distinguish.
    placement = tuple((bodies[k].radius, bodies[k].points.tobytes()) for k in names)
    controls = {}
    for name, token in zip(names, placement):
        body = bodies[name]
        d = distance(body.sdf(corner)).item()
        # Relative bins for distant parts, absolute near the mesh. A bin is
        # never itself evidence that the two sampled distances coincide.
        key = int(np.floor(np.arcsinh(d / scale) / (32 * eps)))
        for bucket in (key, key - 1, key + 1):
            for identity, (other, offset, layouts) in known.get(bucket, {}).items():
                tol = eps * max(scale, abs(d), abs(offset))
                if token == identity or abs(d - offset) > tol:
                    continue
                if all(np.all(np.abs(distance(body.sdf(p)) - distance(other.sdf(p))) <= tol)
                       for _, p in _slabs(axes, surface)):
                    # Compare against each matching layout, including mirrored
                    # parts within this one. Near-equality is not transitive.
                    for layout in layouts:
                        if token in layout and layout.index(identity) >= layout.index(token):
                            continue
                        controls.setdefault(layout, {}).setdefault(name, other)
        known.setdefault(key, {}).setdefault(token, (body, d, set()))[2].add(placement)
    # The same substitution may occur in many layouts with other parts moved.
    seen = set()
    for layout in sorted(controls, key=lambda x: x != placement):
        aliases = controls[layout]
        key = tuple((k, id(v)) for k, v in aliases.items())
        if key not in seen:
            seen.add(key)
            yield layout == placement, aliases


def distance_controls(geometry, axes, surface, channels, known):
    """Resample only spatial controls, using the original coefficients and layout."""
    signed = any(k == "geom_sdf" or k.startswith("geom_sdf_") for k in channels)
    boundary = any(k.startswith(("geom_bc_", "geom_boundary_")) for k in channels)
    exterior = any(k in {"geom_link", "geom_contact", "geom_drive", "geom_exposure"}
                   or k.startswith(("geom_link_", "geom_port_", "geom_near_")) for k in channels)
    if not (signed or boundary or exterior):
        return

    def distance(sdf):
        if signed or (boundary and exterior):
            return sdf
        return np.abs(sdf) if boundary else np.maximum(sdf, 0)

    geometry = assembly_inputs(geometry)
    bodies = _assemble(geometry["parts"], 3 if surface else len(axes))
    frame = surface_frame(surface) if surface else None
    for local, aliases in _distance_controls(bodies, axes, frame, distance, known):
        yield local, geometry_fields(geometry, *axes, channels=channels, surface=surface, required=channels,
                                     aliases=aliases)[1]


def geometry_fields(geometry, x, y=None, z=None, *, channels, surface, required, unit_names=None, aliases=None):
    """Validate every declared name, but allocate grids only for requested fields."""
    if not geometry:
        if channels:
            raise ValueError("requested geometry channels without an assembly")
        return [], {}
    if y is None and z is not None:
        raise ValueError("z requires y")
    axes = [_coords(a, k) for a, k in zip((x, y, z), "xyz") if a is not None]
    if any(a.ndim != 1 or not a.size or np.any(np.diff(a) <= 0) for a in axes):
        raise ValueError("geometry axes must be non-empty, strictly increasing vectors in m")
    frame = None
    if surface is not None:
        if len(axes) != 2:
            raise ValueError("surface needs two local axes")
        frame = surface_frame(surface)
    dim = 3 if surface is not None else len(axes)
    parts = geometry["parts"]
    bodies = _assemble(parts, dim)
    scale = max(np.abs(b.points).max() + b.radius for b in bodies.values())
    tol = 64 * np.finfo(float).eps * scale
    for body in bodies.values():
        if dim == 2 and not body.radius:
            body.points = _polygon(body.points, tol)
        elif dim != 2 and np.any(body.points[1] - body.points[0] <= tol):
            raise ValueError("box too small to resolve at this coordinate scale")
    links, contacts = _clearances(geometry, bodies, tol, dim)
    names, props, roles, coefficients = _attributes(geometry, links, contacts, unit_names)
    if channels is not None:
        channels = set(channels)
        if missing := channels - set(names):
            raise ValueError(f"unavailable geometry channels: {sorted(missing)}")
        names = [name for name in names if name in channels]
    shape = tuple(len(a) for a in reversed(axes))
    fields = {k: np.zeros(shape) for k in names if required is None or k in required}
    if not fields:
        return names, fields

    length = max(np.ptp(a) for a in axes) or scale
    for slab, points in _slabs(axes, frame):
        _sample({k: v[slab] for k, v in fields.items()}, points, length, tol, bodies,
                geometry, props, roles, coefficients, aliases)
    return names, fields


def _sample(fields, points, length, tol, bodies, geometry, props, roles, coefficients, aliases):
    parts = geometry["parts"]
    materials = geometry.get("materials", {})
    ports = geometry.get("terminals", {})
    shape = next(iter(fields.values())).shape
    if "geom_count" in fields:
        fields["geom_count"].fill(len(parts))
    for k in ["geom_sdf", *("geom_sdf_" + role for role in roles)]:
        if k in fields:
            fields[k].fill(np.inf)
    if "geom_drive" in fields:
        for port in ports:
            if "geom_port_" + port not in fields:
                fields["geom_port_" + port] = np.zeros(shape)
    if fields.keys() == {"geom_count"}:
        return
    raw_props = [k for k in props if "geom_" + k in fields]
    near_props = [k for k in props if "geom_near_" + k in fields]
    masks = np.zeros(shape) if raw_props else None
    linked = {n for pair, row in coefficients.items() if fields.keys() & row.keys() for n in pair}
    weights = {}
    for name in sorted(parts):
        part = parts[name]
        sdf = bodies[name].sdf(points)
        inside = sdf <= tol
        if aliases and name in aliases:
            # Keep membership, material assignments and all explicit coefficients exact.
            sdf = aliases[name].sdf(points)
        if "geom_solid" in fields:
            fields["geom_solid"][inside] = 1.0
        if "role" in part:
            role = part["role"]
            if "geom_solid_" + role in fields:
                fields["geom_solid_" + role][inside] = 1.0
            if "geom_sdf_" + role in fields:
                target = fields["geom_sdf_" + role]
                np.minimum(target, sdf, out=target)
        if "geom_sdf" in fields:
            np.minimum(fields["geom_sdf"], sdf, out=fields["geom_sdf"])
        if masks is not None:
            masks += inside
            for k in raw_props:
                fields["geom_" + k] += materials[part["material"]][k] * inside
        profile = None
        for k, value in part["boundary"].items():
            target, support = "geom_bc_" + k, "geom_boundary_" + k
            if target in fields or support in fields:
                if profile is None:
                    profile = (1 + np.abs(sdf) / length) ** -2
                if target in fields:
                    fields[target] += value * profile
                if support in fields:
                    fields[support] += profile
        # Geometric descriptors, never a solution of a circuit or field equation.
        port = "geom_port_" + part["terminal"] if "terminal" in part else None
        if not (near_props or name in linked or "geom_exposure" in fields or port in fields):
            continue
        influence = (1 + np.maximum(sdf, 0) / length) ** -2
        if "geom_exposure" in fields:
            fields["geom_exposure"] += influence
        for k in near_props:
            fields["geom_near_" + k] += materials[part["material"]][k] * influence
        if port in fields:
            fields[port] += part["gain"] * influence
        if name in linked:
            weights[name] = influence

    if masks is not None:
        for k in raw_props:
            raw = fields["geom_" + k]
            raw /= np.maximum(masks, 1)
            raw[masks == 0] = materials.get(geometry.get("background"), {}).get(k, 0)
    if "geom_drive" in fields:
        for port in sorted(ports):
            fields["geom_drive"] += ports[port] * fields["geom_port_" + port]
    for a, b in sorted(coefficients):
        row = coefficients[a, b]
        if selected := fields.keys() & row.keys():
            # Multiply endpoints first so their ordering cannot introduce a rounding difference.
            pair = weights[a] * weights[b]
            for key in selected:
                fields[key] += row[key] * pair
    if any(not np.isfinite(v).all() for v in fields.values()):
        raise ValueError("non-finite geometry feature")
