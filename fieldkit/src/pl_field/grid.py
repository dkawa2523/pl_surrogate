"""Nodal control volumes and derivatives in physical coordinates (m and s)."""

import torch


def edges(z):
    return torch.cat([z[:1], (z[1:] + z[:-1]) / 2, z[-1:]])


def widths(z):
    return torch.ones_like(z) if len(z) == 1 else edges(z).diff()


def radial_weights(x):
    if x[0] < 0:
        raise ValueError("radius must be nonnegative")
    return torch.pi * edges(x).square().diff()


def space_weights(spec, x, y):
    wx = radial_weights(x) if spec.get("measure") == "axisymmetric" else widths(x)
    return widths(y)[:, None] * wx[None, :]


def gradient(value, axis, dim):
    if len(axis) < 2:
        raise ValueError("derivative requires two or more samples")
    return torch.gradient(value, spacing=(axis,), dim=(dim,), edge_order=min(2, len(axis) - 1))[0]


def flux_balance(v, axis, dim, radial=False):
    """Divergence of nodal flux. Adjacent volumes share a single face flux."""
    q = v.movedim(dim, -1)
    faces = torch.cat([q[..., :1], (q[..., 1:] + q[..., :-1]) / 2, q[..., -1:]], -1)
    if radial:
        div = (faces * (2 * torch.pi * edges(axis))).diff() / radial_weights(axis)
    else:
        div = faces.diff() / widths(axis)
    return div.movedim(-1, dim)


def diffusion(u, eps, axis, dim, radial=False):
    """Nodal finite volumes. End entries except r=0 extend the nearest stencil."""
    if len(axis) < 3:
        raise ValueError("second derivative needs at least three nodes")
    u, eps = u.movedim(dim, -1), eps.movedim(dim, -1)
    a, b = eps[..., :-1], eps[..., 1:]
    flux = (2 * a * b / (a + b)) * u.diff() / axis.diff()
    faces = (axis[1:] + axis[:-1]) / 2
    if radial:
        flux = flux * faces
        div = 2 * flux.diff() / faces.square().diff()
    else:
        div = flux.diff() / faces.diff()
    first = 2 * flux[..., :1] / faces[0].square() if radial and axis[0] == 0 else div[..., :1]
    return torch.cat((first, div, div[..., -1:]), dim=-1).movedim(-1, dim)
