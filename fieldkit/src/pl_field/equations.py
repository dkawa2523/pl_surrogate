"""Differential operators and the argument samples required at each evaluation point."""

import torch

from .grid import diffusion, flux_balance, gradient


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


def operators(term, x, y, t, coordinates, *, cells):
    """Bind one trajectory. Time differences always act on sampled frames."""
    auto = term.get("method") == "autograd"
    axes = {"t": (0, t), "y": (1, y), "x": (2, x)}

    def derivative(value, key):
        if auto and key != "t":
            coord = coordinates[key]
            if not coord.requires_grad:
                raise ValueError(f"{key} is detached")
            if not value.requires_grad:
                return torch.zeros_like(value)
            grad = torch.autograd.grad(
                value,
                coord,
                torch.ones_like(value),
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )[0]
            return torch.zeros_like(value) if grad is None else grad
        dim, axis = axes[key]
        return gradient(value, axis, dim)

    def second(value, key):
        if auto:
            return derivative(derivative(value, key), key)
        dim, axis = axes[key]
        return diffusion(value, torch.ones_like(value), axis, dim)

    def poisson(active, v, eps, rho, radial=False):
        if (eps <= 0).any():
            raise ValueError("poisson requires positive absolute permittivity")
        if auto:
            if not torch.equal(eps, eps[:, :1, :1].expand_as(eps)):
                raise ValueError("spatially varying permittivity requires grid")
            return -eps * (second(v, "x") + second(v, "y")) - rho
        at_axis = radial and x[0] == 0
        if (
            active[:, [0, -1], :].any()
            or active[:, :, -1].any()
            or (not at_axis and active[:, :, 0].any())
        ):
            raise ValueError(
                "poisson needs interior nodes, specify region=interior or axis_interior"
            )
        if radial and x[0] < 0:
            raise ValueError("radius must be nonnegative")
        return -diffusion(v, eps, x, 2, radial) - diffusion(v, eps, y, 1) - rho

    def cylindrical(active, jr, jz):
        if cells and (active[:, [0, -1], :].any() or active[:, :, [0, -1]].any()):
            raise ValueError("cell-centered flux requires interior support, boundary flux unknown")
        return flux_balance(jr, x, 2, True) + flux_balance(jz, y, 1)

    def continuity(active, n, jx, jy, source):
        return derivative(n, "t") + derivative(jx, "x") + derivative(jy, "y") - source

    # Each operand declares how to expand the requested samples. Pointwise
    # operands never inherit their neighbours' spatial or temporal stencils.
    def spatial(*dims, one_sided=True):
        def required(active):
            if auto:
                return active
            return _neighbors(active, dims, one_sided=one_sided)
        return required

    def time(active):
        return _neighbors(active, (0,))

    def permittivity(active):
        if auto:
            # Check spatial constancy over every frame used by the equation.
            return active.any((1, 2), keepdim=True).expand_as(active)
        return xy(active)

    dx, dy, xy = spatial(2), spatial(1), spatial(2, 1)
    radial = spatial(2, 1, one_sided=False)
    fluxes = spatial(2, one_sided=False), spatial(1, one_sided=False)
    functions = {
        "dx": ((dx,), lambda a, v: derivative(v, "x")),
        "dy": ((dy,), lambda a, v: derivative(v, "y")),
        "dt": ((time,), lambda a, v: derivative(v, "t")),
        "dxx": ((dx,), lambda a, v: second(v, "x")),
        "dyy": ((dy,), lambda a, v: second(v, "y")),
        "laplace": ((xy,), lambda a, v: second(v, "x") + second(v, "y")),
        "poisson": ((xy, permittivity, None), poisson),
        "poisson_rz": ((radial, radial, None), lambda a, v, eps, rho: poisson(a, v, eps, rho, True)),
        "continuity": ((time, dx, dy, None), continuity),
        "div_rz": (fluxes, cylindrical),
        "continuity_rz": ((time, *fluxes, None), lambda a, n, jr, jz, source: (
            derivative(n, "t") + cylindrical(a, jr, jz) - source
        )),
    }

    def apply(name, args, active, spatial_diff, read):
        if name not in functions:
            raise ValueError(f"unsupported function {name}")
        stencils, compute = functions[name]
        if len(args) != len(stencils):
            raise ValueError(f"{name} expects {len(stencils)} argument(s), got {len(args)}")
        if auto and name in ("poisson_rz", "continuity_rz", "div_rz"):
            raise ValueError(f"{name} requires grid")
        if name == "continuity" and term.get("measure") == "axisymmetric":
            raise ValueError("choose continuity_rz or explicitly set measure=cartesian")
        if auto and spatial_diff and time in stencils:
            raise ValueError("take spatial derivatives before time differences")
        values = []
        for arg, stencil in zip(args, stencils):
            need = active if active is None or stencil is None else stencil(active)
            # Poisson multiplies by the checked coefficient in autograd mode.
            # Sampling a whole frame to verify constancy does not differentiate it.
            part = read(arg, need, spatial_diff or stencil not in (None, time, permittivity))
            # Fill unused locations only after evaluating on the required
            # samples. In particular, never evaluate a masked singularity.
            if active is not None:
                values.append(part.new_ones(active.shape).masked_scatter(need, part))
        return compute(active, *values)[active] if active is not None else None

    return apply
