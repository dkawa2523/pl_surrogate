"""Point layouts, nodal or cell volumes and derivatives in physical coordinates (m and s)."""

from itertools import product

import torch


def edges(z, faces=None):
    if faces is not None:
        return torch.as_tensor(faces, device=z.device, dtype=z.dtype)
    return torch.cat([z[:1], (z[1:] + z[:-1]) / 2, z[-1:]])


def widths(z, faces=None, *, radial=False, span=None):
    """Nodal or cell weights, optionally clipped to a section of the axis."""
    if radial and (z[0] if faces is None else faces[0]) < 0:
        raise ValueError("radius must be nonnegative")
    if faces is not None:
        bounds = edges(z, faces)
        if span is not None:
            bounds = bounds.clamp(*span)
        w = bounds.diff()
        return torch.pi * w * (bounds[1:] + bounds[:-1]) if radial else w
    if len(z) == 1:
        return torch.ones_like(z)
    # Keep each face relative to its node. Subtracting rounded absolute
    # midpoints can erase a short interval far from the coordinate origin.
    half = z.diff() / 2
    zero = z.new_zeros(1)
    left, right = torch.cat((zero, -half)), torch.cat((half, zero))
    if span is not None:
        left = torch.maximum(left, span[0] - z)
        right = torch.minimum(right, span[1] - z)
    w = (right - left).clamp_min(0)
    return torch.pi * w * (2 * z + left + right) if radial else w


def space_widths(spec, *axes):
    grid = spec.get("grid", {})
    radial = spec.get("measure") == "axisymmetric"
    return tuple(widths(axis, grid.get(f"{k}_edges"), radial=radial and k == "x")
                 for k, axis in zip("xyz", axes))


def cell_dimensions(grid, axis):
    """Cell widths and distances from each centre to its two faces, in metres."""
    z = torch.tensor(grid[axis], dtype=torch.float64)
    bounds = edges(z, grid[axis + "_edges"])
    return torch.stack((bounds.diff(), z - bounds[:-1], bounds[1:] - z))


def tensor_weights(*factors):
    """Factors in physical order (x, y, ...), array axes in reverse order."""
    result = factors[0]
    for factor in factors[1:]:
        result = factor.reshape(-1, *(1,) * result.ndim) * result
    return result


def point_sources(spec):
    """Point coordinates named in the spec live in the same archive as their values."""
    groups = spec.get("map_grids", {})
    if not isinstance(groups, dict):
        raise ValueError("map_grids must name source layouts")
    for group in groups.values():
        if isinstance(group, dict) and isinstance(group.get("points"), str):
            yield group, {k: group[k] for k in ("points", "weights", "parts") if k in group}


def read_point_layout(rule, *, device="cpu"):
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


def point_weights(layout):
    if "weights" in layout:
        return layout["weights"]
    return layout["points"].new_ones(len(layout["points"]))


def map_shape(axes):
    if "points" in axes:
        return (len(axes["points"]),)
    return tuple(len(axes[k]) for k in reversed(axes))


def layout_points(axes):
    if "points" in axes:
        return axes["points"]
    mesh = torch.meshgrid(*reversed(axes.values()), indexing="ij")
    return torch.stack([x.reshape(-1) for x in reversed(mesh)], dim=1)


def space_weights(spec, *axes):
    return tensor_weights(*space_widths(spec, *axes))


def masked_values(values, mask):
    """Preserve logical order and avoid multidimensional indices for boolean selection."""
    flat = values.reshape(-1)
    return flat if mask.all() else flat[mask.reshape(-1)]


def absolute_peak(values, mask):
    """Recover just the first absolute maximum on a nonempty, masked grid."""
    peak, slot = values.abs().max(dim=0)
    if values.numel() != mask.numel():
        # Scatter a single mark, not the field or a table of valid coordinates.
        mark = torch.zeros_like(values, dtype=torch.uint8)
        mark[slot] = 1
        grid = mask.new_zeros(mask.shape, dtype=torch.uint8)
        slot = grid.masked_scatter_(mask, mark).argmax()
    index = []
    offset = int(slot)
    for size in reversed(mask.shape):
        offset, position = divmod(offset, size)
        index.append(position)
    return peak.item(), index[::-1]


def time_widths(sample):
    """Only requested output times contribute to supervised quadrature."""
    times = sample.t[sample.requested]
    if len(times) == len(sample.t):
        return widths(times)
    result = torch.zeros_like(sample.t)
    result[sample.requested] = widths(times)
    return result


def snap_node(axis, q, scale):
    """Remove affine roundoff at a node without erasing resolvable short spans."""
    j = torch.searchsorted(axis, q.contiguous()).clamp(1, len(axis) - 1)
    a, b = axis[j - 1], axis[j]
    nearest = torch.where((q - a).abs() <= (q - b).abs(), a, b)
    tol = torch.minimum(4 * torch.finfo(q.dtype).eps * scale, (b - a) * 1e-6)
    return torch.where((q - nearest).abs() <= tol, nearest, q)


def section_grid(origin, basis, local, axes):
    """Map one or two local axes in metres to physical positions and measures."""
    try:
        start = local[0].new_tensor(origin)
        vectors = local[0].new_tensor(basis)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("section requires a numeric origin and basis") from exc
    dimension = len(axes)
    if (start.shape != (dimension,) or vectors.shape != (len(local), dimension)
            or not torch.isfinite(start).all() or not torch.isfinite(vectors).all()):
        raise ValueError("section origin and each basis vector must match world coordinates")
    lengths = torch.linalg.vector_norm(vectors, dim=1)
    # Product of singular values = sqrt(det(B.T @ B)) without forming the Gram matrix.
    singular = torch.linalg.svdvals(vectors)
    if singular[-1] <= dimension * torch.finfo(vectors.dtype).eps * singular[0]:
        raise ValueError("degenerate section basis")
    jacobian = singular.prod()
    coords = torch.meshgrid(*reversed(local), indexing="ij")
    parameters = torch.stack(coords[::-1], dim=-1)
    points = start + parameters @ vectors
    scale = start.abs() + parameters.abs() @ vectors.abs()
    points = torch.stack([snap_node(axis, points[..., i], scale[..., i])
                          for i, axis in enumerate(axes.values())], dim=-1)
    w = tensor_weights(*(widths(q) for q in local)) * jacobian
    if not torch.isfinite(w.sum()) or not (w > 0).all():
        raise ValueError("invalid section measure")
    # Directional derivatives use distance along each coordinate line.
    arc = [(q - q[0]) * length for q, length in zip(local, lengths)]
    return points, w, arc


def check_extent(axis, at):
    if not ((at >= axis[0]) & (at <= axis[-1])).all():
        raise ValueError("section outside grid")


def bracket(axis, at):
    """On a node the support collapses to that node, including at the endpoints."""
    check_extent(axis, at)
    hi = torch.searchsorted(axis, at.contiguous())
    exact = axis[hi] == at
    lo = torch.where(exact, hi, hi - 1)
    width = torch.where(exact, 1, axis[hi] - axis[lo])
    return lo, hi, (at - axis[lo]) / width


def brackets(axes, points):
    return [bracket(axis, q) for axis, q in zip(axes.values(), points.unbind(-1))]


def _corners(pairs):
    return product(*(pair[:2] for pair in pairs))


def interpolation_nodes(axes, pairs):
    """Unique physical nodes needed by a fixed trace, and indices into that compact array."""
    sizes = list(map(len, axes.values()))
    flat = []
    for corner in _corners(pairs):
        index = corner[-1]
        for i in range(len(sizes) - 2, -1, -1):
            index = index * sizes[i] + corner[i]
        flat.append(index)
    nodes, indices = torch.unique(torch.stack(flat), return_inverse=True)
    coordinates = torch.unravel_index(nodes, sizes[::-1])[::-1]
    xyz = [axis[idx] for axis, idx in zip(axes.values(), coordinates)]
    return torch.stack(xyz, -1), (indices, [f for _, _, f in pairs])


def _blend(values, fractions, slopes=None, i=0):
    """Same order for dense and compact nodes, including optional directional derivatives."""
    if i == len(fractions):
        value, mask = next(values)
        return value, mask, None
    a, m, da = _blend(values, fractions, slopes, i + 1)
    b, n, db = _blend(values, fractions, slopes, i + 1)
    f = fractions[i].to(a)
    d = None
    if slopes is not None:
        d = (b - a) * slopes[i]
        if da is not None and db is not None:
            d = d + torch.lerp(da, db, f.to(da))
    return torch.lerp(a, b, f), m & n if m is not None else None, d


def interpolate_nodes(value, stencil):
    indices, fractions = stencil
    return _blend(((value[:, index], None) for index in indices), fractions)[0]


def interpolate(value, axes, points, selected=None):
    """Multilinear nodal samples. Only nonzero support participates in the mask."""
    return _interpolate(value, brackets(axes, points), selected)


def _interpolate(value, pairs, selected, slopes=None):
    keys = ((slice(None), *reversed(corner)) for corner in _corners(pairs))
    values = ((value[key], selected[key] if selected is not None else None) for key in keys)
    z, mask, derivative = _blend(values, [f for _, _, f in pairs], slopes)
    return (z if derivative is None else derivative), mask


def line_samples(value, axes, ends, selected, *, tangent=False):
    """Quadrature samples of the multilinear field in every crossed cell."""
    start, stop = ends
    delta = stop - start
    length = torch.linalg.vector_norm(delta)
    if not torch.isfinite(length) or length <= 0:
        raise ValueError("invalid line length")
    # Integrate either traversal in the same order, even at a decision limit.
    # Only the directed tangent changes sign under reversal.
    direction = delta[delta.abs().argmax()].sign()
    if direction < 0:
        start, stop, delta = stop, start, -delta
    # Work in path parameter t rather than rounded world coordinates. Each open
    # interval has a single interpolation stencil, including near a grid face.
    cuts = [start.new_tensor([0, 1])]
    tolerance = [start.new_zeros(2)]
    paths = []
    for axis, a, b, d in zip(axes.values(), start, stop, delta):
        lower, upper = torch.minimum(a, b), torch.maximum(a, b)
        if lower < axis[0] or upper > axis[-1]:
            raise ValueError("section outside grid")
        if d == 0:
            paths.append(None)
            continue
        t = (axis - a) / d
        paths.append(t.flip(0) if d < 0 else t)
        inside = (axis[1:-1] > lower) & (axis[1:-1] < upper)
        nodes = t[1:-1][inside]
        step = t.diff().abs()
        spacing = torch.minimum(step[:-1], step[1:])[inside]
        if not ((nodes > 0) & (nodes < 1) & (spacing > 0)).all():
            raise ValueError("line cannot resolve every crossed grid interval")
        cuts.append(nodes)
        tolerance.append((spacing * 1e-6).clamp_max(4 * torch.finfo(t.dtype).eps))
    # Simultaneous crossings at corners may differ by a few ulps. Keep the
    # earliest cut so searchsorted below still visits the incoming cell on
    # every axis. Never merge the endpoints or erase a short grid interval.
    edges, order = torch.cat(cuts).sort()
    tol = torch.cat(tolerance)[order]
    distinct = edges.diff() > torch.minimum(tol[:-1], tol[1:])
    edges = torch.cat((edges[:1], edges[1:][distinct]))
    dt = edges.diff()
    # Four Gauss points integrate even squared trilinear fields (degree six).
    u = start.new_tensor([.06943184420297371, .33000947820757187,
                          .6699905217924281, .9305681557970262])
    w = start.new_tensor([.17392742256872693, .32607257743127307,
                          .32607257743127307, .17392742256872693])
    weights = (length * dt[:, None] * w).flatten()
    pairs, slopes = [], []
    for axis, a, d, t in zip(axes.values(), start, delta, paths):
        if t is None:
            pairs.append(bracket(axis, a.expand_as(weights)))
            slopes.append(0.)
            continue
        hi = torch.searchsorted(t, edges[1:])
        lo = hi - 1
        span = t[hi] - t[lo]
        fraction = ((edges[:-1] - t[lo])[:, None] + dt[:, None] * u) / span[:, None]
        if d < 0:
            lo, hi = len(t) - 1 - lo, len(t) - 1 - hi
        pairs.append((lo.repeat_interleave(len(u)), hi.repeat_interleave(len(u)), fraction.flatten()))
        if tangent:
            slopes.append((direction / (length * span)).repeat_interleave(len(u)))
    z, mask = _interpolate(value, pairs, selected, slopes if tangent else None)
    return z, mask, weights


def gradient(value, axis, dim):
    """Differentiate the local quadratic via secant slopes, cancelling offsets first."""
    if len(axis) < 2:
        raise ValueError("derivative requires two or more samples")
    h = axis.diff()
    v = value.movedim(dim, -1)
    s = v.diff() / h
    if len(axis) == 2:
        return s.expand_as(v).movedim(-1, dim)
    span = h[:-1] + h[1:]
    # Interpolate between the two midpoints, extrapolating only at the ends.
    first = s[..., :1] + (s[..., :1] - s[..., 1:2]) * (h[:1] / span[:1])
    inner = s[..., :-1] * (h[1:] / span) + s[..., 1:] * (h[:-1] / span)
    last = s[..., -1:] + (s[..., -1:] - s[..., -2:-1]) * (h[-1:] / span[-1:])
    return torch.cat((first, inner, last), -1).movedim(-1, dim)


def _face_fraction(axis, faces):
    """Fraction of the centre-to-centre distance on the lower side of a shared face."""
    return (faces[1:-1] - axis[:-1]) / axis.diff()


def flux_balance(v, axis, dim, radial=False, *, faces=None):
    """Divergence of sampled flux, sharing interpolated fluxes across adjacent volumes."""
    if len(axis) == 1:
        return v * 0
    q = v.movedim(dim, -1)
    # Retain small jumps on large backgrounds by working relative to each sample.
    jump = q.diff()
    if faces is None:
        right = left = jump * (torch.pi * edges(axis)[1:-1] if radial else 0.5)
    else:
        # Match quadrature precision before rounding an absolute face to a distant centre.
        axis = axis.double()
        faces = edges(axis, faces)
        fraction = _face_fraction(axis, faces)
        if radial:
            jump = jump * (2 * torch.pi * faces[1:-1])
        right, left = jump * fraction, jump * (1 - fraction)
    delta = torch.cat((right[..., :1], left[..., :-1] + right[..., 1:], left[..., -1:]), -1)
    if radial:
        delta = torch.addcmul(delta, q, 2 * torch.pi * widths(axis, faces))
    return (delta / widths(axis, faces, radial=radial)).movedim(-1, dim)


def interface_pair(axis, position):
    """Lower index of a shared dual face. Do not snap a contact to another plane."""
    i = int(torch.searchsorted(axis, position)) - 1
    if not 0 <= i < len(axis) - 1:
        raise ValueError("interface requires samples on both sides")
    spacing = axis[i + 1] - axis[i]
    tol = min(1e-5 * spacing, 8 * torch.finfo(axis.dtype).eps * (abs(position) + spacing))
    if abs((position - axis[i]) - spacing / 2) > tol:
        raise ValueError("interface must be halfway between adjacent samples")
    return i


def harmonic_mean(a, b, fraction=None):
    """Series resistance including impermeable faces, with fraction of path in a."""
    if fraction is None:
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        weight = .5
    else:
        first = a <= b
        lo, hi = torch.where(first, a, b), torch.where(first, b, a)
        weight = torch.where(first, fraction, 1 - fraction)
    return lo / (weight + (1 - weight) * (lo / torch.where(hi > 0, hi, 1.)))


def face_flux(low, high, a, b, spacing, resistance):
    """Flux density towards the higher coordinate, with resistances in series."""
    return (low - high) / (spacing / (2 * a) + resistance + spacing / (2 * b))


def closed_laplacian(u, spacing, cell_width, dim):
    """Cell averages with shared internal face gradients and zero flux at both walls."""
    v = u.movedim(dim, -1)
    gradient = v.diff() / spacing
    zero = torch.zeros_like(gradient[..., :1])
    return (torch.cat((zero, gradient, zero), -1).diff() / cell_width).movedim(-1, dim)


def _plate_potential(v, spacing, electrode):
    """Uniform-cell Poisson inverse with grounded plates and insulating sides."""
    # Diagonalize the cell balance one axis at a time. Odd reflection at
    # electrodes gives sine modes 1..n, even reflection gives cosines 0..n-1.
    eigenvalue = 0
    phases = []
    for i, h in enumerate(spacing):
        dim = -1 - i
        v = v.movedim(dim, -1)
        n = v.shape[-1]
        odd = i == electrode
        k = torch.arange(n, device=v.device, dtype=v.dtype) + int(odd)
        angle = k * (torch.pi / (2 * n))
        eigenvalue = eigenvalue + (2 * angle.sin() / h).square().reshape(n, *([1] * i))
        phase = torch.exp(-1j * angle)
        if odd:
            phase = 1j * phase
        phases.append(phase)
        mirror = v.flip(-1)
        spectrum = torch.fft.rfft(torch.cat((v, -mirror if odd else mirror), -1))
        modes = spectrum[..., 1:] if odd else spectrum[..., :-1]
        v = (modes * phase).real.movedim(-1, dim)

    v = v / eigenvalue
    for i, phase in enumerate(phases):
        dim = -1 - i
        modes = v.movedim(dim, -1) * phase.conj()
        if i == electrode:
            modes = torch.nn.functional.pad(modes, (1, 0))
        v = torch.fft.irfft(modes, n=2 * len(phase))[..., :len(phase)].movedim(-1, dim)

    return v


def electric_faces(charge_over_eps, spacing, electrode, voltage, cells=()):
    """Return -grad φ on faces (x,y,z). The high plate is at +voltage.

    For rounded coordinates use the uniform inverse to correct the residual
    of the actual finite volumes. Scale the source by relative volume so
    each correction acts on fluxes shared by neighbours.
    """
    volume = tensor_weights(*(width / h for (width, _, _), h in zip(cells, spacing))) if cells else None
    v = _plate_potential(charge_over_eps if volume is None else charge_over_eps * volume, spacing, electrode)
    # Accepted cell widths differ by <= 1e-4 and centre gaps by <= 3e-4.
    # Each area / distance factor thus differs by < 6e-4 in 1..3D.
    if volume is not None:
        for _ in range(4 if v.dtype == torch.float64 else 2):
            residual = charge_over_eps
            for i, (width, left, right) in enumerate(cells):
                dim = -1 - i
                p = v.movedim(dim, -1)
                field = _cell_field(p, left, right, i == electrode)
                residual = residual - (field.diff() / width).movedim(-1, dim)
            v = v + _plate_potential(residual * volume, spacing, electrode)
    fields = []
    for i, h in enumerate(spacing):
        dim = -1 - i
        p = v.movedim(dim, -1)
        if cells:
            _, left, right = cells[i]
            field = _cell_field(p, left, right, i == electrode)
        elif i == electrode:
            field = torch.cat((-2 * p[..., :1], -p.diff(), 2 * p[..., -1:]), -1) / h
        else:
            field = torch.nn.functional.pad(-p.diff() / h, (1, 1))
        if i == electrode:
            field = field - voltage / (p.shape[-1] * h)
        fields.append(field.movedim(-1, dim))
    return tuple(fields)


def _cell_field(p, left, right, plates):
    inner = -p.diff() / (right[:-1] + left[1:])
    if plates:
        return torch.cat((-p[..., :1] / left[0], inner, p[..., -1:] / right[-1]), -1)
    return torch.nn.functional.pad(inner, (1, 1))


def diffusion(u, eps, axis, dim, radial=False, contact=None, *, faces=None):
    """Flux balance with explicit cell faces or nodal dual volumes.

    End entries except r=0 extend the nearest stencil.
    """
    if len(axis) < 3:
        raise ValueError("second derivative needs at least three nodes")
    u = u.movedim(dim, -1)
    if faces is not None:
        axis = axis.double()
        faces = edges(axis, faces)
    flux = u.diff() / axis.diff()
    if eps is not None:
        eps = eps.movedim(dim, -1)
        a, b = eps[..., :-1], eps[..., 1:]
        fraction = None if faces is None else _face_fraction(axis, faces)
        flux = flux * harmonic_mean(a, b, fraction)
    if contact is not None:
        i, resistance = contact
        # The same face enters the two adjacent balances with opposite signs.
        flux[..., i] = -face_flux(u[..., i], u[..., i + 1], eps[..., i], eps[..., i + 1],
                                  axis[i + 1] - axis[i], resistance)
    delta = flux.diff()
    if radial:
        # r_right * flux_right - r_left * flux_left, with the local face spacing.
        delta = torch.addcmul(delta * (2 * torch.pi * edges(axis, faces)[1:-2]),
                             flux[..., 1:], 2 * torch.pi * widths(axis, faces)[1:-1])
    div = delta / widths(axis, faces, radial=radial)[1:-1]
    first = 4 * flux[..., :1] / axis[1] if radial and axis[0] == 0 else div[..., :1]
    return torch.cat((first, div, div[..., -1:]), dim=-1).movedim(-1, dim)
