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


def space_widths(spec, x, y):
    grid = spec.get("grid", {})
    wx = widths(x, grid.get("x_edges"), radial=spec.get("measure") == "axisymmetric")
    return wx, widths(y, grid.get("y_edges"))


def space_weights(spec, x, y):
    wx, wy = space_widths(spec, x, y)
    return wy[:, None] * wx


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


def diffusion(u, eps, axis, dim, radial=False):
    """Nodal finite volumes. End entries except r=0 extend the nearest stencil."""
    if len(axis) < 3:
        raise ValueError("second derivative needs at least three nodes")
    u, eps = u.movedim(dim, -1), eps.movedim(dim, -1)
    a, b = eps[..., :-1], eps[..., 1:]
    flux = (2 * a * b / (a + b)) * u.diff() / axis.diff()
    delta = flux.diff()
    if radial:
        # r_right * flux_right - r_left * flux_left, with the local face spacing.
        delta = torch.addcmul(delta * (2 * torch.pi * edges(axis)[1:-2]),
                             flux[..., 1:], 2 * torch.pi * widths(axis)[1:-1])
    div = delta / widths(axis, radial=radial)[1:-1]
    first = 4 * flux[..., :1] / axis[1] if radial and axis[0] == 0 else div[..., :1]
    return torch.cat((first, div, div[..., -1:]), dim=-1).movedim(-1, dim)
