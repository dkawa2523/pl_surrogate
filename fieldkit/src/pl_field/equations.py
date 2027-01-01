"""Differential operators and the argument samples required at each evaluation point."""

import math
from collections.abc import Callable
from functools import partial, reduce
from operator import add

import torch

from .grid import diffusion, face_flux, flux_balance, gradient

CONDUCTION = ("conduction", "conduction_rz")
FACE_FLUX = "face_flux"
# These operators differentiate their first argument on the sampled clock.
TIME_DERIVATIVES = {"dt", "continuity", "continuity_rz"}


def on_grid(value, key, shape):
    """An equation cannot broadcast another location or frame onto this grid."""
    if not isinstance(value, torch.Tensor) or value.shape != shape:
        raise ValueError(f"{key} requires shape {tuple(shape)}")
    if value.is_complex():
        raise ValueError(f"{key} requires real values")
    return value


def _neighbors(active, dims, *, one_sided=True):
    """Union of the requested stencils, without adding diagonal neighbours."""
    needed = active.clone()
    for dim in dims:
        src = active.movedim(dim, -1)
        dst = needed.movedim(dim, -1)
        dst[..., :-1] |= src[..., 1:]
        dst[..., 1:] |= src[..., :-1]
        if one_sided and src.size(-1) >= 3:
            dst[..., 2] |= src[..., 0]
            dst[..., -3] |= src[..., -1]
    return needed


def _command_breaks(realized):
    """Right-continuous command jumps and changes of slope, in the realized clock."""
    for channel in (realized or {}).values():
        if channel["kind"] != "command":
            continue
        t, u = channel["time"], channel["drive"]
        initial = channel.get("initial")
        if initial is not None and initial != u[0]:
            yield t[0], True
        if channel["interpolation"] == "step":
            for i in range(1, len(t)):
                if u[i] != u[i - 1]:
                    yield t[i], True
        else:
            previous = 0.
            for i, when in enumerate(t):
                slope = (u[i + 1] - u[i]) / (t[i + 1] - when) if i + 1 < len(t) else 0.
                if not math.isclose(slope, previous, rel_tol=1e-12):
                    yield when, False
                previous = slope


def _autograd(active, value, coord, key, order, pointwise):
    if not coord.requires_grad:
        raise ValueError(f"{key} is detached")
    if not value.requires_grad:
        return torch.zeros_like(value)

    def differentiate(v, index=None):
        for _ in range(order):
            if not v.requires_grad:
                return torch.zeros_like(v)
            grad = torch.autograd.grad(v.sum(), coord, create_graph=True, allow_unused=True)[0]
            if grad is None:
                return torch.zeros_like(v)
            v = grad if index is None else grad.flatten()[index]
        return v

    # A sum returns Jacobian column sums. They equal the diagonal only
    # for independent queries. For external tensors hold other points fixed.
    if pointwise:
        return differentiate(value)
    flat = value.flatten()
    ids = active.flatten().nonzero().flatten().tolist()
    diagonal = torch.stack([differentiate(flat[i], i).clone() for i in ids])
    return diagonal.new_zeros(active.shape).masked_scatter(active, diagonal)


def _check_time_stencil(active, t, realized, cropped):
    # Saving requested frames can remove the internal initial condition.
    # A three-point stencil at a later frame may still be unchanged.
    if cropped and (len(t) < 3 or active[0].any()):
        raise ValueError("time derivative needs the missing origin_time in physics_times, "
                         "include it in the prediction times before saving")
    # A continuous ramp can end at the edge of a stencil. A step at
    # the same instant already supplies its right-hand value.
    if realized:
        frames = active.reshape(len(t), -1).any(1)
        first = (torch.arange(len(t), device=t.device) - 1).clamp(0, max(0, len(t) - 3))
        left, right = t[first], t[first + min(2, len(t) - 1)]
        for knot, jump in _command_breaks(realized):
            crosses = (left < knot) & ((right >= knot) if jump else (right > knot))
            if (frames & crosses).any():
                raise ValueError(f"time difference crosses command change at {knot} s")


def _resistance(rc, active, dim, i, read, check_only):
    if not isinstance(rc, str):
        if type(rc) not in (int, float) or not math.isfinite(rc) or rc < 0:
            raise ValueError("interface resistance must be nonnegative or a quantity name")
        return rc
    # The lower node supplies the resistance for both adjacent balances.
    if check_only or active is None:
        return read(rc, active)
    required = torch.zeros_like(active)
    mask = required.select(dim, i)
    mask.copy_(active.select(dim, i) | active.select(dim, i + 1))
    values = read(rc, required)
    if (values < 0).any():
        raise ValueError("negative interface resistance")
    return values.new_zeros(mask.shape).masked_scatter(mask, values)


def _interface_flux(active, args, read, dim, i, axis, rc):
    # This operator lives only on one pair of facing samples.
    if active.sum() != active.select(dim, i).sum():
        raise ValueError("face_flux cannot be differentiated across the interface")
    high = active.roll(1, dim)
    u, k = [read(arg, active) for arg in args]
    v, h = [read(arg, high) for arg in args]
    if (k <= 0).any() or (h <= 0).any():
        raise ValueError("conductivity must be positive")
    if isinstance(rc, torch.Tensor):
        rc = rc[active.select(dim, i)]
    return face_flux(u, v, k, h, axis[i + 1] - axis[i], rc)


def _touches_boundary(active, dims, *, at_axis=False):
    return any(active.select(dim, -1).any() or
               (not (at_axis and dim == -1) and active.select(dim, 0).any())
               for dim in dims)


def _balance(active, v, coeff, axes, grid, radial, contact=None):
    """Conservative flux balance shared by grid Poisson and thermal conduction."""
    dims = (dim for dim, _ in axes.values())
    _, x = axes["x"]
    if _touches_boundary(active, dims, at_axis=radial and x[0] == 0):
        raise ValueError("flux balance needs interior nodes, specify region=interior or axis_interior")
    fluxes = (
        diffusion(v, coeff, axis, dim, radial and key == "x",
                  None if contact is None else contact.get(key), faces=grid.get(key + "_edges"))
        for key, (dim, axis) in axes.items()
    )
    return -reduce(add, fluxes)


def operators(term, space, t, coordinate, *, layout, realized, cropped, pointwise, interface, boundary, check_only, frames):
    """Bind one trajectory. Time differences always act on sampled frames."""
    grid = layout["grid"]
    cells = "x_edges" in grid
    # Equal sample weights do not change the geometry of the differential operator.
    geometry = term.get("measure")
    if geometry in (None, "samples"):
        geometry = layout.get("measure", "cartesian")
    auto = term.get("method") == "autograd"
    axes = {key: (-i, axis) for i, (key, axis) in enumerate(space.items(), 1)}
    # A narrowed clock retains every neighbour of every evaluated time
    # derivative, including the second neighbour at either physical endpoint.
    clock = t if frames is None else t[frames]
    dims = tuple(dim for dim, _ in axes.values())
    x = space["x"]

    def derivative(active, value, key, order=1):
        if key == "t":
            return gradient(value, clock, 0)
        if auto:
            return _autograd(active, value, coordinate(key), key, order, pointwise)
        dim, axis = axes[key]
        return diffusion(value, None, axis, dim) if order == 2 else gradient(value, axis, dim)

    def laplace(active, v):
        return reduce(add, (derivative(active, v, key, 2) for key in space))

    def poisson(active, v, eps, rho, radial=False):
        if (eps <= 0).any():
            raise ValueError("poisson requires positive absolute permittivity")
        if auto:
            samples = eps.flatten(1)
            # Equal samples do not guarantee zero slope at the evaluation points.
            if (not torch.equal(samples, samples[:, :1].expand_as(samples))
                    or (eps.requires_grad and any(
                        derivative(active, eps, key)[active].ne(0).any() for key in space))):
                raise ValueError("spatially varying permittivity requires grid")
            return -eps * laplace(active, v) - rho
        return _balance(active, v, eps, axes, grid, radial) - rho

    def cylindrical(active, jr, jz):
        if cells and _touches_boundary(active, dims):
            raise ValueError("cell-centered flux requires interior support, boundary flux unknown")
        return (flux_balance(jr, x, -1, True, faces=grid.get("x_edges"))
                + flux_balance(jz, space["y"], -2, faces=grid.get("y_edges")))

    def continuity(active, n, *args):
        balance = derivative(active, n, "t")
        for key, flux in zip(space, args[:-1]):
            balance = balance + derivative(active, flux, key)
        return balance - args[-1]

    # Each operand declares its own stencil. An empty string means pointwise.
    spatial = "".join(space)
    eps = "permittivity" if auto else spatial
    functions: dict[str, tuple[tuple[str, ...], Callable[..., torch.Tensor]]] = {
        "dt": ((), partial(derivative, key="t")),
        "laplace": ((spatial,), laplace),
        "poisson": ((spatial, eps, ""), poisson),
        "continuity": ((*space, ""), continuity),
    }
    for key in space:
        functions[f"d{key}"] = ((key,), partial(derivative, key=key))
        functions[f"d{key}{key}"] = ((key,), partial(derivative, key=key, order=2))
    if len(space) == 2:
        functions["poisson_rz"] = ((spatial, spatial, ""), partial(poisson, radial=True))
        functions["div_rz"] = (tuple(space), cylindrical)
        functions["continuity_rz"] = ((*space, ""), lambda a, n, jr, jz, source: (
            derivative(a, n, "t") + cylindrical(a, jr, jz) - source
        ))

    def heat(name, args, active, read):
        face = name == FACE_FLUX
        if auto or cells or len(args) != 2 or face != (term.get("region") == "interface"):
            raise ValueError(f"{name} needs nodal grid differences, field and conductivity on the correct region")
        radial = name == "conduction_rz"
        if radial and (len(space) != 2 or x[0] < 0):
            raise ValueError("conduction_rz requires nonnegative radius and two dimensions")
        contact = {}
        if interface is not None:
            key, i, _ = interface
            dim, axis = axes[key]
            rc = _resistance(term["interface"].get("resistance", 0), active, dim, i, read, check_only)
            if face and active is not None and not check_only:
                return _interface_flux(active, args, read, dim, i, axis, rc)
            contact[key] = i, rc
        if check_only or active is None:
            for arg in args:
                read(arg, active)
            return
        need = _neighbors(active, dims, one_sided=False)
        u, k = (read(arg, need) for arg in args)
        if (k <= 0).any():
            raise ValueError("conductivity must be positive")
        u = u.new_zeros(active.shape).masked_scatter(need, u)
        k = k.new_ones(active.shape).masked_scatter(need, k)
        return _balance(active, u, k, axes, grid, radial, contact)[active]

    def samples(stencil, requested, spatial_diff, radial):
        """Trace time on the original clock, adding spatial neighbours only for values."""
        derivatives, constancy = spatial_diff
        active = None if check_only else requested
        need = requested
        directions, checks = "", constancy
        if stencil == "t":
            # Time differences expand the trace as well as the full sample mask.
            if requested is not None:
                if frames is None:  # Sparse stencils were checked before narrowing.
                    _check_time_stencil(requested, t, realized, cropped)
                need = _neighbors(requested, (0,))
        elif stencil == "permittivity":
            # Check constancy of the combined coefficient on entire frames.
            # Known inputs can cancel, but fields must have live derivatives.
            checks += spatial
            if active is not None:
                need = active.any(dims, keepdim=True).expand_as(active)
        elif stencil:
            directions = stencil
            if active is not None and not auto:
                need = _neighbors(active, (axes[k][0] for k in directions), one_sided=not radial)
        return need, (derivatives + directions, checks), directions

    def apply(name, args, requested, spatial_diff, read, on_face):
        active = None if check_only else requested
        derivatives, _ = spatial_diff
        if name in ("poisson", "conduction", "continuity") and geometry == "axisymmetric":
            raise ValueError(f"choose {name}_rz or explicitly set measure=cartesian")
        if name in CONDUCTION or name == FACE_FLUX:
            # The flux reads both nodal operands, never their face coordinates.
            return heat(name, args, requested, read)
        if name == "normal":
            if boundary is None or boundary[0] not in space or len(args) != len(space):
                raise ValueError("normal requires a spatial boundary and one flux component per axis")
            key, side = boundary
            if key in derivatives or (active is not None and active.sum() != active.select(axes[key][0], side).sum()):
                raise ValueError("normal is defined only on the boundary")
            # Check every component, but sample just the outward one.
            parts = {k: read(arg, requested if k == key else None, spatial_diff) for k, arg in zip(space, args)}
            return parts[key] * (-1 if side == 0 else 1) if active is not None else None
        if name not in functions:
            raise ValueError(f"unsupported function {name}")
        stencils, compute = functions[name]
        if name in TIME_DERIVATIVES:
            if len(t) < 2:
                raise ValueError("time derivative requires at least two times")
            stencils = ("t", *stencils)
        if len(args) != len(stencils):
            raise ValueError(f"{name} expects {len(stencils)} argument(s), got {len(args)}")
        radial = name.endswith("_rz")
        if radial and auto:
            raise ValueError(f"{name} requires grid")
        if radial and x[0] < 0:
            raise ValueError("radius must be nonnegative")
        if auto and derivatives and "t" in stencils:
            raise ValueError("take spatial derivatives before time differences")
        values = []
        for arg, stencil in zip(args, stencils):
            need, derivatives_needed, directions = samples(stencil, requested, spatial_diff, radial)
            # Time and tangent stencils stay on the face. A normal stencil needs nodes.
            part = read(arg, need, derivatives_needed,
                        on_face=on_face and interface[0] not in directions)
            # Fill unused locations only after evaluating on the required
            # samples. In particular, never evaluate a masked singularity.
            if active is not None:
                values.append(part.new_ones(active.shape).masked_scatter(need, part))
        return compute(active, *values)[active] if active is not None else None

    return apply
