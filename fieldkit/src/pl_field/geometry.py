"""Planar assemblies. Check clearances in metres before sampling at grid points."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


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


def _point(part, key):
    point = _coords(part.get(key), key)
    if point.shape != (2,):
        raise ValueError(f"{key} needs exactly two coordinates")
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
    points: np.ndarray  # polygon vertices, or a single centre for a circle
    radius: float = 0

    def sdf(self, points):
        if self.radius:
            return np.linalg.norm(points - self.points[0], axis=-1) - self.radius
        return _distance(points, self.points)

    def extent(self):
        return self.points.min(axis=0) - self.radius, self.points.max(axis=0) + self.radius


def _gap(left, right, tol):
    if left.radius:
        return right.sdf(left.points)[0] - left.radius
    if right.radius:
        return left.sdf(right.points)[0] - right.radius
    p, q = left.points, right.points
    dist = min(left.sdf(q).min(), right.sdf(p).min())
    if dist < -tol or _enters(p, q, tol) or _enters(q, p, tol):
        return -np.inf
    return dist


def _assemble(parts):
    """Resolve parent frames without depending on the order of input parts."""
    pending = set(parts)
    frames, bodies = {}, {}
    while pending:
        previous = len(pending)
        for name in sorted(pending):
            part = _mapping(parts[name], name)
            shape = part.get("shape")
            dims = {"circle": "radius", "box": "size", "polygon": "vertices"}
            if not isinstance(shape, str) or shape not in dims:
                raise ValueError(f"{name}: expected circle, box or polygon")
            _keys(
                part,
                {
                    "center",
                    "shape",
                    dims[shape],
                    "material",
                    "parent",
                    "angle_deg",
                    "terminal",
                    "gain",
                    "role",
                },
                name,
            )
            center = _point(part, "center")
            angle = np.deg2rad(_number(part.get("angle_deg", 0), "angle_deg"))
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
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
            else:
                if shape == "box":
                    size = _point(part, "size")
                    if (size <= 0).any():
                        raise ValueError(f"{name}: size must be positive")
                    local = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2
                else:
                    local = _coords(part.get("vertices"), "vertices")
                    if local.ndim != 2 or local.shape[1] != 2 or len(local) < 3:
                        raise ValueError(f"{name}: expected at least three [x,y] vertices")
                body = _Body(center + local @ rotation.T)
            bodies[name] = body
            pending.remove(name)
        if len(pending) == previous:
            raise ValueError(f"cyclic parent relation: {sorted(pending)}")
    return bodies


def _clearances(geometry, bodies, tol):
    minimum = _number(geometry.get("min_gap", 0), "min_gap")
    if minimum < 0:
        raise ValueError("min_gap cannot be negative")
    links = {}
    pairs = geometry.get("links", [])
    if not isinstance(pairs, list) or not all(isinstance(pair, dict) for pair in pairs):
        raise ValueError("links must be a list of objects")
    for link in pairs:
        _keys(link, {"a", "b", "min_gap", "max_gap", "weight", "couplings"}, "link")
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
        if limits.shape != (4,) or np.any(limits[:2] >= limits[2:]):
            raise ValueError("expected [xmin, ymin, xmax, ymax] bounds")
        for name, (lo, hi) in extents.items():
            if np.any(lo < limits[:2] - tol) or np.any(hi > limits[2:] + tol):
                raise ValueError(f"{name} exceeds bounds")
    for a, b in combinations(sorted(bodies), 2):
        link = links.get((a, b), {})
        lo = _number(link.get("min_gap", minimum), "min_gap")
        hi = _number(link["max_gap"], "max_gap") if "max_gap" in link else np.inf
        if not 0 <= lo <= hi:
            raise ValueError(f"{a}, {b}: inconsistent gap range")
        low_a, high_a = extents[a]
        low_b, high_b = extents[b]
        if np.isinf(hi) and np.any(np.maximum(low_a - high_b, low_b - high_a) > lo + tol):
            continue
        gap = _gap(bodies[a], bodies[b], tol)
        if gap < -tol:
            raise ValueError(f"{a}, {b}: parts overlap")
        if not lo - tol <= gap <= hi + tol:
            raise ValueError(f"{a}, {b}: gap {gap:g} m outside [{lo:g}, {hi:g}] m")
    return links


def _mapping(value, label):
    if not isinstance(value, dict) or any(not isinstance(k, str) or not k for k in value):
        raise ValueError(f"{label} needs a mapping with non-empty string keys")
    return value


def encode_geometry(geometry: dict, x: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Return float64 (len(y), len(x)) channels. See geometry.md for input and units."""
    _keys(
        geometry,
        {"parts", "min_gap", "bounds", "links", "materials", "background", "terminals"},
        "geometry",
    )
    if not geometry:
        return {}
    parts = _mapping(geometry.get("parts"), "parts")
    if not parts:
        raise ValueError("geometry requires parts")
    bodies = _assemble(parts)
    scale = max(np.abs(b.points).max() + b.radius for b in bodies.values())
    tol = 64 * np.finfo(float).eps * scale
    for body in bodies.values():
        if not body.radius:
            body.points = _polygon(body.points, tol)
    links = _clearances(geometry, bodies, tol)
    materials = _mapping(geometry.get("materials", {}), "materials")
    ports = _mapping(geometry.get("terminals", {}), "terminals")
    props = set()
    for name, values in materials.items():
        values = _mapping(values, name)
        if not values or props and values.keys() != props:
            raise ValueError("all materials need the same set of properties")
        props = set(values)
        for field, value in values.items():
            _number(value, field)
    if "background" in geometry and (
        not isinstance(geometry["background"], str) or geometry["background"] not in materials
    ):
        raise ValueError("unknown background material")
    if any(not k.isidentifier() for k in props | set(ports)):
        raise ValueError("property and terminal names must be identifiers")

    x, y = _coords(x, "x"), _coords(y, "y")
    if any(axis.ndim != 1 or not axis.size or np.any(np.diff(axis) <= 0) for axis in (x, y)):
        raise ValueError("x and y must be non-empty, strictly increasing vectors in m")
    points = np.stack(np.meshgrid(x, y), axis=-1)
    shape = points.shape[:2]
    fields = {
        "geom_count": np.full(shape, float(len(parts))),
        "geom_sdf": np.full(shape, np.inf),
    }
    roles = {p["role"] for p in parts.values() if "role" in p}
    relations = {
        k for link in links.values() for k in _mapping(link.get("couplings", {}), "couplings")
    }
    if any(not isinstance(k, str) or not k.isidentifier() for k in roles | relations):
        raise ValueError("roles and coupling names must be identifiers")
    names = ["link", "drive", "exposure"]
    names += ["link_" + k for k in sorted(relations)]
    names += ["solid_" + k for k in sorted(roles)] + ["sdf_" + k for k in sorted(roles)]
    names += ["port_" + k for k in sorted(ports)]
    names += sorted(props) + ["near_" + k for k in sorted(props)]
    for name in names:
        key = "geom_" + name
        if key in fields or key == "geom_solid":
            raise ValueError(f"property name conflicts with channel {key}")
        fields[key] = np.zeros(shape)

    for role in roles:
        fields["geom_sdf_" + role].fill(np.inf)
    # Smooth geometric descriptors reach grid points outside a part. They do
    # not model fields produced by a unit current or solve a circuit.
    length = max(np.ptp(x), np.ptp(y), scale if shape == (1, 1) else 0)
    masks = np.zeros(shape)
    linked = {name for pair in links for name in pair}
    weights = {}
    connected = set()
    for name in sorted(parts):
        part = parts[name]
        sdf = bodies[name].sdf(points)
        inside = sdf <= tol
        masks += inside
        if "role" in part:
            role = part["role"]
            fields["geom_solid_" + role][inside] = 1.0
            key = "geom_sdf_" + role
            fields[key] = np.minimum(fields[key], sdf)
        fields["geom_sdf"] = np.minimum(fields["geom_sdf"], sdf)
        influence = (1 + np.maximum(sdf, 0) / length) ** -2
        fields["geom_exposure"] += influence
        if materials or "material" in part:
            material = part.get("material")
            if not isinstance(material, str) or material not in materials:
                raise ValueError(f"{name}: unknown material {material}")
            for k, value in materials[material].items():
                fields["geom_" + k] += value * inside
                fields["geom_near_" + k] += value * influence
        if "terminal" in part or "gain" in part:
            port = part.get("terminal")
            if not isinstance(port, str) or port not in ports:
                raise ValueError(f"{name}: unknown terminal {port}")
            connected.add(port)
            fields["geom_port_" + port] += _number(part.get("gain", 1), "gain") * influence
        if name in linked:
            weights[name] = influence

    fields["geom_solid"] = (masks > 0).astype(float)
    for k in sorted(props):
        raw = fields["geom_" + k]
        raw /= np.maximum(masks, 1)
        raw[masks == 0] = materials.get(geometry.get("background"), {}).get(k, 0)
    for port in sorted(ports):
        drive = _number(ports[port], port)
        if port not in connected:
            raise ValueError(f"terminal {port} not connected")
        fields["geom_drive"] += drive * fields["geom_port_" + port]
    for a, b in sorted(links):
        weight = _number(links[a, b].get("weight", 0), "weight")
        fields["geom_link"] += weight * weights[a] * weights[b]
        for kind, coeff in links[a, b].get("couplings", {}).items():
            fields["geom_link_" + kind] += _number(coeff, kind) * weights[a] * weights[b]
    if any(not np.isfinite(v).all() for v in fields.values()):
        raise ValueError("non-finite geometry feature")
    return fields
