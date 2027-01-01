"""Nonnegative cell transport with local conversion and optional space charge."""

import math

import torch
from torch import nn

from .blocks import independent_frames, interval_frames
from .data import check_keys, feature_names
from .grid import cell_dimensions, electric_faces, harmonic_mean
from .transforms import input_channel


def _coefficients(options):
    """Coefficient sources, physical units (None for field values), and boundary-only use."""
    for key in options["diffusivity"]:
        yield key, "m2/s", False
    for key in options.get("velocity", ()):
        yield key, "m/s", False
    for reaction in options.get("reactions", ()):
        if "rate" in reaction:
            yield reaction["rate"], "1/s", False
    for boundary in options.get("boundaries", {}).values():
        for key in boundary.get("inflow", ()):
            yield key, None, True
        for reaction in boundary.get("wall", ()):
            yield reaction["rate"], "m/s", True
    if field := options.get("electrostatic"):
        yield field["voltage"], "V", True
        for key in field["mobility"]:
            if key is not None:
                yield key, "m2/(V*s)", False


def physical_inputs(options):
    return set(options["initial_features"]).union(k for k, _, _ in _coefficients(options) if isinstance(k, str))


def _state_rate(row):
    rate = row.get("rate")
    return "rate" not in row or (isinstance(rate, dict) and "learn_from" not in rate)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _integration(options, *, fitting=False):
    """A saved predictor without a scheme used substeps and nominal cell widths."""
    scheme = options.get("integration", "split" if fitting else "substep")
    geometry = options.get("cell_geometry", "faces" if fitting else "mean")
    if scheme not in ("split", "joint", "midpoint", "substep"):
        raise ValueError("transport_reaction integration must be split, joint, midpoint or substep")
    if geometry not in ("faces", "mean"):
        raise ValueError("invalid saved transport cell geometry")
    return scheme, geometry


def inherit_integration(options, prior):
    prior["integration"], prior["cell_geometry"] = _integration(prior)
    options.setdefault("integration", prior["integration"])
    options["cell_geometry"] = prior["cell_geometry"]


def validate_transport(options, spec, ndim, *, built=False):
    scheme, _ = _integration(options, fitting=not built)
    targets = list(spec["targets"])
    units = set(spec["targets"].values())
    if len(units) != 1:
        raise ValueError("transport_reaction needs nonnegative fields in one common unit")
    unit = units.pop()
    axes = "xyz"[:ndim]

    def vector(value, name, length=len(targets)):
        if not isinstance(value, list) or len(value) != length:
            raise ValueError(f"{name}: expected {length} entries")
        return value

    if "velocity" in options:
        vector(options["velocity"], "velocity", ndim)
    charge = [0] * len(targets)
    if "electrostatic" in options:
        field = options["electrostatic"]
        keys = {"axis", "voltage", "charge_numbers", "mobility", "permittivity"}
        check_keys(field, keys, "electrostatic")
        if (field.keys() != keys or field["axis"] not in list(axes) or unit != "m^-3"
                or not _positive(field["permittivity"])):
            raise ValueError("electrostatic needs number densities in m^-3, electrode axis, voltage, "
                             "charge_numbers, mobility and positive permittivity in F/m")
        charge = vector(field["charge_numbers"], "charge_numbers")
        mobility = vector(field["mobility"], "mobility")
        if not any(charge) or any(type(q) is not int or (q == 0) != (mu is None)
                                  for q, mu in zip(charge, mobility)):
            raise ValueError("use integer charge_numbers and mobility names (null only for neutral fields)")

    def conversions(rows, wall=False):
        if not isinstance(rows, list) or not rows:
            raise ValueError("specify a nonempty list of conversions")
        seen = set()
        for row in rows:
            check_keys(row, {"from", "to", "rate"}, "conversion")
            a, b = row.get("from"), row.get("to")
            if (a not in targets or ("to" in row and b not in targets) or a == b or (a, b) in seen
                    or (wall and "rate" not in row)):
                raise ValueError("use distinct from/to pairs or omit to for loss; walls require rate")
            if not wall and charge[targets.index(a)] != (charge[targets.index(b)] if b else 0):
                raise ValueError("bulk conversion must conserve electric charge")
            seen.add((a, b))

    if "reactions" in options:
        conversions(options["reactions"])
    boundaries = options.get("boundaries", {})
    check_keys(boundaries, {a + sign for a in axes for sign in "+-"}, "boundaries")
    for face, boundary in boundaries.items():
        check_keys(boundary, {"inflow", "wall"}, face)
        if len(boundary) != 1:
            raise ValueError(f"{face}: specify either inflow or wall")
        if "wall" in boundary:
            conversions(boundary["wall"], wall=True)
        else:
            vector(boundary["inflow"], "inflow")
            if "velocity" not in options and options.get("electrostatic", {}).get("axis") != face[0]:
                raise ValueError(f"{face}: an open face requires normal velocity or drift")

    vector(options.get("diffusivity"), "diffusivity")
    drivers = set()
    learned = False
    for name, expected, _ in _coefficients(options):
        if isinstance(name, dict) and expected in ("m2/s", "1/s"):
            label = "diffusivity" if expected == "m2/s" else "rate"
            check_keys(name, {"learn_from", "scale"}, label)
            if not _positive(name.get("scale")):
                raise ValueError(f"learned {label} requires positive scale in {expected}")
            if not built and options.get("precision") == "float32":
                if not _positive(torch.tensor(name["scale"], dtype=torch.float32).item()):
                    raise ValueError(f"{label} scale outside float32 range")
            inputs = name.get("learn_from")
            if inputs != [] and (expected == "m2/s" or "learn_from" in name):
                drivers.update(feature_names(inputs, options["features"]))
            learned = True
            continue
        if (not isinstance(name, str) or name not in options["features"]
                or name in options["initial_features"] or spec["units"].get(name) != (expected or unit)):
            raise ValueError(f"select a separate coefficient input {name!r} in {expected or unit}")
    raw = physical_inputs(options)
    if raw.intersection(drivers) or raw.intersection(options.get("log_features", ())):
        raise ValueError("learn_from and log_features cannot include initial fields or physical coefficients")
    if not any(_state_rate(r) for r in options.get("reactions", ())):
        if scheme == "midpoint" and "electrostatic" not in options:
            raise ValueError("midpoint needs a state-dependent reaction or an electrostatic field")
        if not learned:
            raise ValueError("transport_reaction needs a learned diffusivity or conversion rate")
        if extra := set(options["features"]) - raw - drivers:
            raise ValueError(f"unused features without a state-dependent conversion: {sorted(extra)}")


def check_transport(options, sample):
    for key in options["initial_features"]:
        if (sample.raw[key][0] < 0).any():
            raise ValueError(f"{sample.id}: negative initial field {key}")
    for key, unit, uniform in _coefficients(options):
        if isinstance(key, dict):
            continue
        v = input_channel(sample, key, options).flatten(1)
        if options.get("precision") == "float32":
            cast = v.float()
            if not torch.isfinite(cast).all() or ((v != 0) & (cast == 0)).any():
                raise ValueError(f"{sample.id}: {key} outside float32 range")
        if uniform and not torch.equal(v, v[:, :1].expand_as(v)):
            raise ValueError(f"{sample.id}: boundary or voltage input {key} must be spatially constant")
        if unit != "V" and (unit != "m/s" or uniform) and (v < 0).any():
            raise ValueError(f"{sample.id}: negative coefficient or inflow {key}")


def _local(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs), nn.Softplus())


class _Constant(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(()))

    def forward(self, reference):
        return torch.nn.functional.softplus(self.value).expand_as(reference)


def _laws(sources, width):
    """A separate positive law for each coefficient with specified dependencies."""
    return nn.ModuleDict({str(i): _local(len(s["learn_from"]), width, 1) if s["learn_from"] else _Constant()
                          for i, s in enumerate(sources) if isinstance(s, dict) and "learn_from" in s})


def _coefficient(source, laws, index, inputs, reference):
    if isinstance(source, str):
        return inputs[source]
    law = laws[str(index)]
    if names := source["learn_from"]:
        features = torch.cat([inputs[k] for k in names], 1)
        value = law(features.movedim(1, -1)).movedim(-1, 1)
    else:
        value = law(reference)
    return value * source["scale"]


def _faces(v, dim, fraction=None):
    v = v.movedim(dim, -1)
    a, b = v[..., :-1], v[..., 1:]
    inner = .5 * (a + b) if fraction is None else (1 - fraction) * a + fraction * b
    return torch.cat((v[..., :1], inner, v[..., -1:]), -1)


def _exchange(diffusion, velocity, spacing, fraction):
    """Scharfetter-Gummel one-way face speeds, including pure upwind and zero drift."""
    left, right = diffusion[..., :-1], diffusion[..., 1:]
    conductance = harmonic_mean(left, right, fraction) / spacing
    if velocity is None:
        return conductance, conductance
    v = velocity[..., 1:-1]
    speed = v.abs()
    # Symmetric diffusion plus upwind. Avoid both overflow at large Pe and 0/0.
    active = speed < 80 * conductance
    pe = torch.where(active, speed, 0.) / torch.where(active, conductance, 1.)
    small = active & (pe < 1.e-4)
    common = torch.where(active, speed / torch.expm1(torch.where(active & ~small, pe, 1.)), 0.)
    # Keep the signed derivative at zero drift for differentiable field coupling.
    even = conductance * (1 + pe.square() / 12)
    return (torch.where(small, even + v / 2, common + v.relu()),
            torch.where(small, even - v / 2, common + (-v).relu()))


def _balance(diffusion, velocities, inflow, cells, rates=None):
    """Freeze the face speeds, not the donor concentrations, across transport stages."""
    faces = []
    loss = diffusion.new_zeros(())
    for i, ((width, spacing, fraction), speed) in enumerate(zip(cells, velocities)):
        dim = -1 - i
        v = diffusion.movedim(dim, -1)
        forward, back = _exchange(v, speed, spacing, fraction)

        def boundary(side, sign):
            key = "xyz"[i] + side
            if key not in inflow:
                zero = torch.zeros_like(v[..., :1])
                return zero, zero
            out = sign * (speed[..., :1] if sign < 0 else speed[..., -1:])
            exterior = inflow[key].movedim(dim, -1)[..., :1]
            return (-out).relu() * exterior, out.relu().expand_as(v[..., :1])

        a, b = boundary("-", -1)
        c, d = boundary("+", 1)
        faces.append((dim, width, a, forward, back, c))
        outgoing = torch.cat((b, back), -1) + torch.cat((forward, d), -1)
        loss = loss + (outgoing / width).movedim(-1, dim)

    if rates is not None:
        # Diagonal entries represent losses with no receiving species.
        loss = loss + rates.sum(-2).movedim(-1, 1)
        production = rates - torch.diag_embed(rates.diagonal(dim1=-2, dim2=-1))

    def gain(u):
        total = 0 if rates is None else _transfer(u, production)
        for dim, width, a, forward, back, c in faces:
            v = u.movedim(dim, -1)
            incoming = torch.cat((a, forward * v[..., :-1]), -1) + torch.cat((back * v[..., 1:], c), -1)
            total = total + (incoming / width).movedim(-1, dim)
        return total

    return gain, loss


def _implicit_transfer(rhs, transfers):
    """Backward Euler with frozen nonnegative rates, donor columns, sinks on diagonal.

    GTH elimination: keep column sums separate. Constructing 1 + outgoing
    and then subtracting return flows loses the inventory for stiff cycles.
    """
    balance = 1 + transfers.diagonal(dim1=-2, dim2=-1)
    rows = []
    while rhs.shape[-1] > 1:
        outgoing = transfers[..., 1:, 0]
        incoming = transfers[..., 0, 1:]
        pivot = balance[..., :1] + outgoing.sum(-1, keepdim=True)
        rows.append((rhs[..., :1], incoming, pivot))
        fraction = outgoing / pivot
        rhs = rhs[..., 1:] + fraction * rhs[..., :1]
        balance = balance[..., 1:] + (balance[..., :1] / pivot) * incoming
        # Diagonal fill is never read. Remaining pivots use the updated balance.
        transfers = transfers[..., 1:, 1:] + fraction.unsqueeze(-1) * incoming.unsqueeze(-2)
    x = rhs / balance
    for b, incoming, pivot in reversed(rows):
        head = (b + (incoming * x).sum(-1, keepdim=True)) / pivot
        x = torch.cat((head, x), -1)
    return x


def _exp4(v, p, p2, p4):
    """Fourth degree Taylor of exp(P-I)v using nonnegative weights on P^j v."""
    return (9 * v + 8 * p + 6 * p2 + p4) / 24


def _split_step(u, retained, dt, gain, transfer):
    """Apply the same half transfer before and after the frozen flux update."""
    if transfer is not None:
        u = _transfer(u, transfer)
    first = retained * u + dt * gain(u)
    second = retained * first + dt * gain(first)
    third = retained * second + dt * gain(second)
    fourth = retained * third + dt * gain(third)
    u = _exp4(u, first, second, fourth)
    return _transfer(u, transfer) if transfer is not None else u


def _joint_step(u, retained, dt, gain):
    """Eighth degree Taylor of exp(P-I), P the joint nonnegative Euler update.

    Weight of P^i is sum((-1)^j/j!, j=0..8-i) / i!. The weights sum to 1,
    so an affine inlet is handled by exactly the same stages as a closed face.
    """
    # Incremental averaging leaves unchanged cells and completed clocks exact.
    result = u
    total = 14833
    for weight in (14832, 7420, 2464, 630, 112, 28, 0, 1):
        u = retained * u + dt * gain(u)
        if weight:
            total += weight
            result = torch.lerp(result, u, weight / total)
    return result


def _midpoint(u, dt, gain, loss, coefficients):
    """Predict all species at a common half time, independently per batch row."""
    # A higher outgoing rate or conductivity at the midpoint can invalidate
    # the start-state time step. Retry from u, never from a rejected state.
    for _ in range(11):
        half = dt * .5
        state = _joint_step(u, 1 - half * loss, half, gain)
        flux, decay, bound, _, _, velocity = coefficients(state)
        accepted = (dt * bound.detach() <= .9).all(tuple(range(1, u.ndim)), keepdim=True)
        if accepted.all():
            return dt, flux, decay, velocity
        dt = torch.where(accepted, dt, half)
    raise ValueError("transport_reaction cannot bound the midpoint update; reduce time_step")


def _transition(transfers, coupled):
    """Propagate frozen rates, including losses in an absorbing last state."""
    sink = transfers.diagonal(dim1=-2, dim2=-1)
    flow = torch.cat((transfers - torch.diag_embed(sink), sink.unsqueeze(-2)), -2)
    flow = torch.nn.functional.pad(flow, (0, 1))
    outgoing = flow.sum(-2)
    # Scale to <= 1/32 departure per column. P is a stochastic Euler step.
    size = (outgoing[..., None, :-1].detach() * coupled).amax(-1)
    size = torch.nn.functional.pad(size, (0, 1))
    if not torch.isfinite(size).all():
        raise FloatingPointError("nonfinite reaction rate times interval")
    levels = (size.log2().ceil() + 5).clamp_min(0)
    h = torch.exp2(-levels)
    eye = torch.eye(flow.shape[-1], device=flow.device, dtype=flow.dtype)
    p = torch.diag_embed(1 - h * outgoing) + h.unsqueeze(-2) * flow
    p2 = p @ p
    step = _exp4(eye, p, p2, p2 @ p2)
    for i in range(int(levels.max())):
        square = step @ step
        # Remove roundoff before it can be amplified by repeated squaring.
        step = torch.where((levels > i).unsqueeze(-2), square / square.sum(-2, keepdim=True), step)
    return step[..., :-1, :-1]


def _reaction_step(rates, dt, coupled):
    """Bound local matrix work after computing the global field and shared species clocks."""
    batch, species = rates.size(0), rates.size(-1)
    half = .5 * dt.reshape(batch, 1, species)

    def solve(chunk):
        return _transition(half * chunk, coupled)

    cells = rates.flatten(1, -3).transpose(0, 1)
    step = independent_frames(solve, cells, (species + 1) ** 2, (batch,))
    return step.transpose(0, 1).reshape_as(rates)


def _transfer(state, step):
    return (step @ state.movedim(1, -1).unsqueeze(-1)).squeeze(-1).movedim(-1, 1)


class TransportReaction(nn.Module):
    """Resolve transport on shared faces and solve local transfers together."""

    options: dict

    def __init__(self, options, spec, width, stats, *, fitting):
        super().__init__()
        self.options = options
        self.width = width
        self.step = options["time_step"]
        integration, geometry = _integration(options, fitting=fitting)
        if fitting:
            options.update(integration=integration, cell_geometry=geometry)
        self.legacy = integration == "substep"
        self.midpoint = integration == "midpoint"
        self.joint = integration == "joint" or self.midpoint
        self.k = len(options["initial_features"])
        grid = spec["grid"]
        self.spacing = tuple((grid[a + "_edges"][-1] - grid[a + "_edges"][0]) / len(grid[a])
                             for a in "xyz" if a in grid)
        # Older predictors used nominal spacing throughout. New ones retain the
        # geometry of the accepted grid, including single-precision coordinates.
        self.axes = "xyz"[:len(self.spacing)] if geometry == "faces" else ""
        for a in self.axes:
            self.register_buffer(a, cell_dimensions(grid, a), persistent=False)
        shape = (1, self.k, *([1] * len(self.spacing)))
        scale = stats["scale"] if stats is not None else torch.ones(self.k)
        self.register_buffer("scale", scale.reshape(shape))
        self.names = [k for k in options["features"] if k not in options["initial_features"]]
        raw = physical_inputs(options)
        self.drives = [k for k in self.names if k not in raw]
        self.inlets = {f: b["inflow"] for f, b in options.get("boundaries", {}).items() if "inflow" in b}
        self.only_inlet = {k for k, unit, _ in _coefficients(options) if unit is None}
        self.only_inlet.difference_update(k for k, unit, _ in _coefficients(options)
                                          if isinstance(k, str) and unit is not None)
        self.diffusion = _laws(options["diffusivity"], width)
        self.field = options.get("electrostatic")
        if self.field:
            q = torch.tensor(self.field["charge_numbers"], dtype=torch.float64).reshape(shape)
            self.register_buffer("charge", q * 1.602176634e-19, persistent=False)
            self.axis = "xyz".index(self.field["axis"])
            # Subtracting coordinates over n cells costs O(n eps) in relative
            # spacing. Do not trigger repeated Poisson solves for that noise.
            dtype = torch.float32 if options.get("precision") == "float32" else torch.float64
            self.rounded = False
            for a, h in zip(self.axes, self.spacing):
                nominal = q.new_tensor([h, h / 2, h / 2])[:, None]
                tol = max(8 * torch.finfo(dtype).eps, 4 * len(grid[a]) * torch.finfo(q.dtype).eps)
                if not torch.allclose(getattr(self, a), nominal, rtol=tol, atol=0.):
                    self.rounded = True
                    break

        self.conversions = [(r, None) for r in options.get("reactions", ())]
        for face, boundary in options.get("boundaries", {}).items():
            self.conversions.extend((r, face) for r in boundary.get("wall", ()))
        self.kinetics = _laws((r.get("rate") for r, _ in self.conversions), width)
        count = sum(_state_rate(r) for r, _ in self.conversions)
        if count:
            self.rates = _local(self.k + len(self.drives) + int(bool(self.field)), width, count)
        # Each column takes inventory from just one species. A receiving row is optional.
        targets = list(spec["targets"])
        columns = torch.zeros(len(self.conversions), self.k, self.k)
        for j, (r, _) in enumerate(self.conversions):
            donor = targets.index(r["from"])
            receiver = targets.index(r["to"]) if "to" in r else donor
            columns[j, receiver, donor] = 1
        self.register_buffer("columns", columns.flatten(1), persistent=False)
        coupled = torch.eye(self.k, dtype=torch.bool)
        if self.field:
            charged = self.charge.flatten() != 0
            coupled |= charged[:, None] & charged
        self.register_buffer("coupled", coupled, persistent=False)

    def _coupling(self, rates):
        # A zero-rate path must not synchronize otherwise independent clocks.
        # Keep one graph per interval, including during batched one-step training.
        linked = rates.detach().flatten(1, -3).amax(1) > 0
        coupled = self.coupled | linked | linked.mT
        for i in range(self.k):
            coupled |= coupled[:, :, i:i+1] & coupled[:, i:i+1, :]
        return coupled

    def _rates(self, u, x, fields):
        learned = iter(())
        if hasattr(self, "rates"):
            # Keep a finite derivative at zero and compress large background/variation ratios.
            inputs = [(u / self.scale).asinh(), *(x[k] for k in self.drives)]
            if fields:
                centered = []
                for i, f in enumerate(fields):
                    if self.axes:
                        width, left, right = getattr(self, self.axes[i])
                        center = (left / width) * f[..., 1:] + (right / width) * f[..., :-1]
                    else:
                        center = .5 * (f[..., 1:] + f[..., :-1])
                    centered.append(center.movedim(-1, -1-i))
                magnitude = torch.linalg.vector_norm(torch.cat(centered, 1), dim=1, keepdim=True)
                inputs.append(magnitude.asinh())  # Field strength in units of 1 V/m.
            learned = self.rates(torch.cat(inputs, 1).movedim(1, -1))
            learned = iter(learned.unbind(-1))
        rates = []
        for j, (r, face) in enumerate(self.conversions):
            if _state_rate(r):
                value = next(learned)
                rate = value * r["rate"]["scale"] if "rate" in r else value / self.step
            else:
                rate = _coefficient(r["rate"], self.kinetics, j, x, u[:, :1])[:, 0]
            if face:
                i = "xyz".index(face[0])
                dim = -1 - i
                side = 0 if face[1] == "-" else -1
                wall = torch.zeros_like(rate)
                width = getattr(self, self.axes[i])[0, side] if self.axes else self.spacing[i]
                wall.select(dim, side).copy_(rate.select(dim, side) / width)
                rate = wall
            rates.append(rate)
        return (torch.stack(rates, -1) @ self.columns).unflatten(-1, (self.k, self.k))

    def forward(self, z, tau, previous=None, *, carry=None):
        return interval_frames(self._advance, z, tau, previous, self.k, self.width, carry)

    def comparison_inputs(self, sample, actual, tau):
        """Exterior values are effective only on inflow. Drift may reverse within an interval."""
        if not self.only_inlet:
            return None
        z = torch.from_numpy(actual).to(self.scale)
        effective = actual.copy()
        state = z[:1, :self.k]
        for j in range(1, len(z)):
            if self.field:
                used = set()
                state = self._advance(torch.cat((state, z[j:j+1]), 1), used)
            else:
                # Only endpoint velocities enter the inflow test.
                flow = [z[j:j+1, self.k + self.names.index(k)].movedim(-1-i, -1).unsqueeze(1)
                        for i, k in enumerate(self.options["velocity"])]
                used = self._entering(flow)
            for key in self.only_inlet - used:
                effective[j, self.k + self.names.index(key)] = 0
        return effective, [()] * len(z)

    def _entering(self, velocity, remaining=None):
        used = set()
        for face, keys in self.inlets.items():
            v = velocity["xyz".index(face[0])]
            inward = v[..., 0] if face[1] == "-" else -v[..., -1]
            active = (inward.movedim(1, 0).flatten(1) > 0).any(1)
            if remaining is not None:
                active = active & (remaining.reshape(-1) > 0)
            used.update(k for k, flag in zip(keys, active.expand(self.k).tolist()) if flag)
        return used

    def _advance(self, batch, used=None):
        u = batch[:, :self.k] * self.scale
        if (u < 0).any():
            raise ValueError("transport_reaction needs nonnegative starting fields, including one_step labels")
        channels = batch[:, 2 * self.k:].unbind(1)
        x = {name: value.unsqueeze(1) for name, value in zip(self.names, channels, strict=True)}
        coeffs = [_coefficient(d, self.diffusion, i, x, u[:, :1])
                  for i, d in enumerate(self.options["diffusivity"])]
        diffusion = torch.cat(coeffs, 1)
        inflow = {f: torch.cat([x[k] for k in names], 1) for f, names in self.inlets.items()}
        cells = []
        for a in self.axes:
            width, left, right = getattr(self, a)
            distance = right[:-1] + left[1:]
            cells.append((width, distance, right[:-1] / distance))
        if not cells:
            cells = [(h, h, None) for h in self.spacing]
        flow = [_faces(x[k], -1-i, cells[i][2]) for i, k in enumerate(self.options.get("velocity", ()))]
        if self.field:
            geometry = tuple(getattr(self, a) for a in self.axes) if self.rounded else ()
            voltage = x[self.field["voltage"]].flatten(2)[..., :1].reshape(len(u), 1, *([1] * len(self.spacing)))
            mu = torch.cat([x[k] if k else torch.zeros_like(u[:, :1]) for k in self.field["mobility"]], 1)
            mobility = [_faces(mu * self.charge.sign(), -1-i, cell[2]) for i, cell in enumerate(cells)]

        def coefficients(state, rates=None):
            fields = ()
            velocity = flow or [None] * len(self.spacing)
            if self.field:
                rho = (state * self.charge).sum(1, keepdim=True)
                e = electric_faces(rho / self.field["permittivity"], self.spacing, self.axis, voltage, geometry)
                fields = [v.movedim(-1-i, -1) for i, v in enumerate(e)]
                velocity = [m * f + (flow[i] if flow else 0.) for i, (m, f) in enumerate(zip(mobility, fields))]
            if not self.legacy and self.conversions and rates is None:
                rates = self._rates(state, x, fields)
            gain, loss = _balance(diffusion, velocity, inflow, cells, rates if self.joint else None)
            bound = loss
            if self.field:
                # Resolve dielectric relaxation in addition to the outgoing flux bound.
                sigma = (self.charge.abs() * mu * state).sum(1, keepdim=True)
                gap = sigma / self.field["permittivity"]
                if not self.legacy:
                    gap = gap * (self.charge != 0)
                if self.joint:
                    gap = 2 * gap
                bound = torch.maximum(bound, gap)
            return gain, loss, bound, rates, fields, velocity

        gain, loss, bound, rates, fields, velocity = coefficients(u)
        remaining = u.new_full((len(u), 1, *([1] * len(self.spacing))), self.step)
        # Only split/joint can advance disconnected groups at different speeds.
        coupled = self._coupling(rates) if rates is not None and not self.midpoint else self.coupled
        # Cache step limits only while the face speeds remain fixed.
        cap = count = None
        for iteration in range(1024):
            if used is not None:
                used.update(self._entering(velocity, remaining))
            if self.legacy or self.midpoint:
                maximum = bound.detach().amax(tuple(range(1, u.ndim)), keepdim=True)
                parts = (remaining * maximum / .9).ceil().clamp_min(1)
                if not (parts <= 1024).all():
                    break
                dt = remaining / parts
                if self.midpoint:
                    dt, gain, loss, velocity = _midpoint(u, dt, gain, loss, coefficients)
                    if used is not None:
                        used.update(self._entering(velocity, remaining))
            else:
                if cap is None or self.field:
                    limit = .9 if self.joint else .45
                    peak = bound.flatten(2).amax(2)
                    peak = (peak[:, None] * coupled).amax(2).view(len(u), *self.scale.shape[1:])
                    cap = limit / peak.clamp_min(limit / self.step)
                    if not self.field and (self.joint or self.axes):
                        # Count full steps before subtracting rounded intervals.
                        count = peak.detach() / (limit / self.step)
                        if not (count <= 1024).all():
                            break
                    elif (remaining * peak > limit * 1024).any():
                        break
                dt = torch.minimum(remaining, cap)
                if count is not None:
                    dt = torch.where(count <= iteration + 1, remaining, dt)
            retained = 1 - dt * loss
            if self.joint:
                u = _joint_step(u, retained, dt, gain)
            elif self.legacy:
                state = retained * u + dt * gain(u)
                if not fields:
                    state = .5 * (u + retained * state + dt * gain(state))
                u = state
                if self.conversions:
                    matrix = self._rates(state, x, fields)
                    u = _implicit_transfer(state.movedim(1, -1), dt.unsqueeze(-1) * matrix).movedim(-1, 1)
            else:
                transfer = _reaction_step(rates, dt, coupled) if rates is not None else None
                u = _split_step(u, retained, dt, gain, transfer)
            remaining = remaining - dt
            if not remaining.any():
                if not torch.isfinite(u).all() or (u < 0).any():
                    raise FloatingPointError("transport_reaction lost nonnegativity or precision; reduce time_step")
                return u / self.scale
            if self.midpoint or self.field:
                gain, loss, bound, rates, fields, velocity = coefficients(u, None if self.midpoint else rates)
        raise ValueError("transport_reaction exceeds 1024 substeps; check units or reduce the time step")
