"""Nodal or cell volumes and derivatives in physical coordinates (m and s)."""

import torch


def edges(z, faces=None):
    if faces is not None:
        return z.new_tensor(faces)
    return torch.cat([z[:1], (z[1:] + z[:-1]) / 2, z[-1:]])


def widths(z, faces=None, *, radial=False, span=None):
    """Nodal or cell weights, optionally clipped to a section of the axis."""
    if radial and (z[0] if faces is None else faces[0]) < 0:
        raise ValueError("radius must be nonnegative")
    if faces is not None:
        bounds = z.new_tensor(faces)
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


def tensor_weights(*factors):
    """Factors in physical order (x, y, ...), array axes in reverse order."""
    result = factors[0]
    for factor in factors[1:]:
        result = factor.reshape(-1, *(1,) * result.ndim) * result
    return result


def space_weights(spec, *axes):
    return tensor_weights(*space_widths(spec, *axes))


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


def bracket(axis, at):
    """On a node the support collapses to that node, including at the endpoints."""
    if not ((at >= axis[0]) & (at <= axis[-1])).all():
        raise ValueError("section outside grid")
    hi = torch.searchsorted(axis, at.contiguous())
    exact = axis[hi] == at
    lo = torch.where(exact, hi, hi - 1)
    width = torch.where(exact, 1, axis[hi] - axis[lo])
    return lo, hi, (at - axis[lo]) / width


def interpolate(value, axes, points, selected=None):
    """Multilinear nodal samples. Only nonzero support participates in the mask."""
    pairs = [bracket(axis, q) for axis, q in zip(axes.values(), points.unbind(-1))]

    def sample(indices):
        if len(indices) == len(pairs):
            key = (slice(None), *reversed(indices))
            return value[key], selected[key] if selected is not None else None
        lo, hi, fraction = pairs[len(indices)]
        a, m = sample((*indices, lo))
        b, n = sample((*indices, hi))
        return torch.lerp(a, b, fraction.to(a)), m & n if m is not None else None

    return sample(())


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


def flux_balance(v, axis, dim, radial=False):
    """Divergence of nodal flux. Adjacent volumes share a single face flux."""
    if len(axis) == 1:
        return v * 0
    q = v.movedim(dim, -1)
    # Each shared face differs from either node by half the adjacent jump.
    jump = q.diff() * (torch.pi * edges(axis)[1:-1] if radial else 0.5)
    delta = torch.cat((jump[..., :1], jump[..., :-1] + jump[..., 1:], jump[..., -1:]), -1)
    if radial:
        delta = torch.addcmul(delta, q, 2 * torch.pi * widths(axis))
    return (delta / widths(axis, radial=radial)).movedim(-1, dim)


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


def face_flux(low, high, a, b, spacing, resistance):
    """Flux density towards the higher coordinate, with resistances in series."""
    return (low - high) / (spacing / (2 * a) + resistance + spacing / (2 * b))


def diffusion(u, eps, axis, dim, radial=False, contact=None):
    """Nodal finite volumes with positive coefficients (None for unit diffusivity).

    End entries except r=0 extend the nearest stencil.
    """
    if len(axis) < 3:
        raise ValueError("second derivative needs at least three nodes")
    u = u.movedim(dim, -1)
    flux = u.diff() / axis.diff()
    if eps is not None:
        eps = eps.movedim(dim, -1)
        a, b = eps[..., :-1], eps[..., 1:]
        # Positive harmonic mean, without forming the possibly unrepresentable a*b.
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        flux = flux * (lo / (.5 + .5 * (lo / hi)))
    if contact is not None:
        i, resistance = contact
        # The same face enters the two adjacent balances with opposite signs.
        flux[..., i] = -face_flux(u[..., i], u[..., i + 1], eps[..., i], eps[..., i + 1],
                                  axis[i + 1] - axis[i], resistance)
    delta = flux.diff()
    if radial:
        # r_right * flux_right - r_left * flux_left, with the local face spacing.
        delta = torch.addcmul(delta * (2 * torch.pi * edges(axis)[1:-2]),
                             flux[..., 1:], 2 * torch.pi * widths(axis)[1:-1])
    div = delta / widths(axis, radial=radial)[1:-1]
    first = 4 * flux[..., :1] / axis[1] if radial and axis[0] == 0 else div[..., :1]
    return torch.cat((first, div, div[..., -1:]), dim=-1).movedim(-1, dim)
