"""Differential operators and the argument samples required at each evaluation point."""

import ast
import math
from functools import partial

import torch

from .grid import diffusion, face_flux, flux_balance, gradient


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


def operators(term, space, t, coordinate, *, layout, realized, cropped, pointwise, interface, boundary):
    """Bind one trajectory. Time differences always act on sampled frames."""
    cells = "x_edges" in layout["grid"]
    # Equal sample weights do not change the geometry of the differential operator.
    geometry = term.get("measure")
    if geometry in (None, "samples"):
        geometry = layout.get("measure", "cartesian")
    auto = term.get("method") == "autograd"
    axes = {key: (-i, axis) for i, (key, axis) in enumerate(space.items(), 1)}
    axes["t"] = (0, t)
    dims = tuple(axes[key][0] for key in space)
    x = space["x"]

    def derivative(active, value, key, order=1):
        if not auto or key == "t":
            dim, axis = axes[key]
            if order == 2:
                return diffusion(value, None, axis, dim)
            return gradient(value, axis, dim)
        coord = coordinate(key)
        if not coord.requires_grad:
            raise ValueError(f"{key} is detached")
        if not value.requires_grad:
            return torch.zeros_like(value)

        def partial(v, index=None):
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
            return partial(value)
        flat = value.flatten()
        ids = active.flatten().nonzero().flatten().tolist()
        diagonal = torch.stack([partial(flat[i], i).clone() for i in ids])
        return diagonal.new_zeros(active.shape).masked_scatter(active, diagonal)

    def laplace(active, v):
        return sum(derivative(active, v, key, 2) for key in space)

    def touches_boundary(active, *, at_axis=False):
        return any(active.select(dim, -1).any() or
                   (not (at_axis and dim == -1) and active.select(dim, 0).any())
                   for dim in dims)

    def balance(active, v, coeff, radial, contact=None):
        if touches_boundary(active, at_axis=radial and x[0] == 0):
            raise ValueError("flux balance needs interior nodes, specify region=interior or axis_interior")
        return -sum(diffusion(v, coeff, space[key], dim, radial and key == "x",
                              None if contact is None else contact.get(key))
                    for key, dim in zip(space, dims))

    def poisson(active, v, eps, rho, radial=False):
        if (eps <= 0).any():
            raise ValueError("poisson requires positive absolute permittivity")
        if auto:
            frames = eps.flatten(1)
            # Equal samples do not guarantee zero slope at the evaluation points.
            if (not torch.equal(frames, frames[:, :1].expand_as(frames))
                    or (eps.requires_grad and any(
                        derivative(active, eps, key)[active].ne(0).any() for key in space))):
                raise ValueError("spatially varying permittivity requires grid")
            return -eps * laplace(active, v) - rho
        return balance(active, v, eps, radial) - rho

    def cylindrical(active, jr, jz):
        if cells and touches_boundary(active):
            raise ValueError("cell-centered flux requires interior support, boundary flux unknown")
        return flux_balance(jr, x, -1, True) + flux_balance(jz, space["y"], -2)

    def continuity(active, n, *args):
        balance = derivative(active, n, "t")
        for key, flux in zip(space, args[:-1]):
            balance = balance + derivative(active, flux, key)
        return balance - args[-1]

    # Each operand declares how to expand the requested samples. Pointwise
    # operands never inherit their neighbours' spatial or temporal stencils.
    differentiated = {}

    def spatial(*keys, one_sided=True):
        directions = tuple(axes[k][0] for k in keys)

        def required(active):
            if auto:
                return active
            return _neighbors(active, directions, one_sided=one_sided)

        differentiated[required] = keys, ()
        return required

    def time(active):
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
        return _neighbors(active, (0,))

    def permittivity(active):
        # Check spatial constancy over every frame used by autograd.
        return active.any(dims, keepdim=True).expand_as(active)

    # Check constancy of the combined coefficient. Known inputs can cancel,
    # but fields must still have live derivatives along the checked axes.
    differentiated[permittivity] = (), tuple(space)
    all_axes = spatial(*space)
    partials = tuple(spatial(key) for key in space)
    functions = {
        "dt": ((time,), lambda a, v: derivative(a, v, "t")),
        "laplace": ((all_axes,), laplace),
        "poisson": ((all_axes, permittivity if auto else all_axes, None), poisson),
        "continuity": ((time, *partials, None), continuity),
    }
    for key, stencil in zip(space, partials):
        functions[f"d{key}"] = ((stencil,), lambda a, v, k=key: derivative(a, v, k))
        functions[f"d{key}{key}"] = ((stencil,), lambda a, v, k=key: derivative(a, v, k, 2))
    if len(space) == 2:
        radial = spatial(*space, one_sided=False)
        fluxes = tuple(spatial(key, one_sided=False) for key in space)
        functions.update({
            "poisson_rz": ((radial, radial, None), lambda a, v, eps, rho: poisson(a, v, eps, rho, True)),
            "div_rz": (fluxes, cylindrical),
            "continuity_rz": ((time, *fluxes, None), lambda a, n, jr, jz, source: (
                derivative(a, n, "t") + cylindrical(a, jr, jz) - source
            )),
        })

    def heat(name, args, active, read):
        face = name == "face_flux"
        if auto or cells or len(args) != 2 or face != (term.get("region") == "interface"):
            raise ValueError(f"{name} needs nodal grid differences, field and conductivity on the correct region")
        radial = name == "conduction_rz"
        if radial and (len(space) != 2 or x[0] < 0):
            raise ValueError("conduction_rz requires nonnegative radius and two dimensions")
        contact = {}
        if interface is not None:
            key, i, _ = interface
            dim, axis = axes[key]
            rc = term["interface"].get("resistance", 0)
            if isinstance(rc, str):
                required = None
                if active is not None:
                    required = torch.zeros_like(active)
                    required.select(dim, i).copy_(active.select(dim, i) | active.select(dim, i + 1))
                vals = read(ast.Name(id=rc), required)
                if required is not None:
                    rc = vals.new_zeros(required.select(dim, i).shape).masked_scatter(
                        required.select(dim, i), vals
                    )
            elif type(rc) not in (int, float) or not math.isfinite(rc) or rc < 0:
                raise ValueError("interface resistance must be nonnegative or a quantity name")
            if active is not None:
                if isinstance(rc, torch.Tensor) and (rc < 0).any():
                    raise ValueError("negative interface resistance")
                contact[key] = i, rc
        if active is None:
            for arg in args:
                read(arg, None)
            return
        if face:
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
        need = _neighbors(active, dims, one_sided=False)
        u, k = (read(arg, need) for arg in args)
        if (k <= 0).any():
            raise ValueError("conductivity must be positive")
        u = u.new_zeros(active.shape).masked_scatter(need, u)
        k = k.new_ones(active.shape).masked_scatter(need, k)
        return balance(active, u, k, radial, contact)[active]

    def apply(name, args, active, spatial_diff, read, frames, on_face):
        derivatives, constancy = spatial_diff
        if name in ("poisson", "conduction", "continuity") and geometry == "axisymmetric":
            raise ValueError(f"choose {name}_rz or explicitly set measure=cartesian")
        if name in ("conduction", "conduction_rz", "face_flux"):
            # The flux reads both nodal operands, never their face coordinates.
            return heat(name, args, active, partial(read, frames=frames))
        if name == "normal":
            if boundary is None or boundary[0] not in space or len(args) != len(space):
                raise ValueError("normal requires a spatial boundary and one flux component per axis")
            key, side = boundary
            if key in derivatives or (active is not None and active.sum() != active.select(axes[key][0], side).sum()):
                raise ValueError("normal is defined only on the boundary")
            parts = [read(arg, active, spatial_diff, frames=frames) if k == key else read(arg, None, spatial_diff)
                     for k, arg in zip(space, args)]
            if active is not None:
                return parts[list(space).index(key)] * (-1 if side == 0 else 1)
            return
        if name not in functions:
            raise ValueError(f"unsupported function {name}")
        stencils, compute = functions[name]
        if len(args) != len(stencils):
            raise ValueError(f"{name} expects {len(stencils)} argument(s), got {len(args)}")
        if time in stencils and len(t) < 2:
            raise ValueError("time derivative requires at least two times")
        if name.endswith("_rz"):
            if auto:
                raise ValueError(f"{name} requires grid")
            if x[0] < 0:
                raise ValueError("radius must be nonnegative")
        if auto and derivatives and time in stencils:
            raise ValueError("take spatial derivatives before time differences")
        values = []
        for arg, stencil in zip(args, stencils):
            need = active if active is None or stencil is None else stencil(active)
            # The preflight walk only needs frame membership. Spatial
            # neighbours cannot introduce an earlier time.
            required = time(frames) if frames is not None and stencil is time else frames
            # Time and tangent stencils stay on the face. A normal stencil needs nodes.
            directions, checks = differentiated.get(stencil, ((), ()))
            part = read(arg, need, (derivatives + directions, constancy + checks), frames=required,
                        on_face=on_face and interface[0] not in directions)
            # Fill unused locations only after evaluating on the required
            # samples. In particular, never evaluate a masked singularity.
            if active is not None:
                values.append(part.new_ones(active.shape).masked_scatter(need, part))
        return compute(active, *values)[active] if active is not None else None

    return apply
