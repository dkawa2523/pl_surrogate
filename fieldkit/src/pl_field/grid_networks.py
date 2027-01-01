"""Networks on regular grids. Resampling here acts on learned channels in array order."""

import math
from functools import reduce
from itertools import product
from operator import add

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import history_frames, recompute, working_rows
from .grid import space_widths, tensor_weights

FOURIER_DEFAULTS = dict(padding=0, even_x=False, center_field=False)
CONV = (nn.Conv1d, nn.Conv2d, nn.Conv3d)


def mode_counts(options, ndim):
    modes = options.get("modes", 6)
    if type(modes) is int:
        modes = [modes] * ndim
    if not (isinstance(modes, list) and len(modes) == ndim and all(type(m) is int and m > 0 for m in modes)):
        raise ValueError(f"modes needs a positive integer or positive integers in {'xyz'[:ndim][::-1]} order")
    return modes


def validate_fourier(options, grid, ndim, width):
    """The latent grid can be smaller than the data grid, before extension and padding."""
    options = FOURIER_DEFAULTS | options
    kind = options["kind"]
    axes = "xyz"[:ndim][::-1]
    shape = [len(grid[a]) for a in axes]
    size = options.get("latent_grid")
    if "latent_grid" in options and not (
        isinstance(size, list) and len(size) == ndim
        and all(type(n) is int and 2 <= n <= limit for n, limit in zip(size, shape))
    ):
        raise ValueError(f"latent_grid needs sizes in {axes} order within the original grid")
    if kind == "cell_fno" and (not size or size == shape or any(n % m for n, m in zip(shape, size))):
        raise ValueError("cell_fno needs latent_grid to divide each axis and reduce at least one")
    even = options["even_x"]
    if type(even) is not bool:
        raise ValueError("even_x must be boolean")
    if (size or even or kind == "local_fno") and "x_edges" not in grid:
        raise ValueError("local_fno, latent_grid and even_x require uniform cell centers and explicit faces")
    if not isinstance(options["center_field"], (bool, list)):
        raise ValueError("center_field must be boolean or a list of scalar features")
    if kind == "ffno" and ndim == 1:
        raise ValueError("ffno requires a 2D or 3D grid")
    padding = options["padding"]
    if type(padding) is not int or padding < 0:
        raise ValueError("padding must be a nonnegative integer")
    if "tucker_rank_fraction" in options:
        fraction = options["tucker_rank_fraction"]
        if type(fraction) not in (int, float) or not 0 < fraction < 1:
            raise ValueError("tucker_rank_fraction must be a number between 0 and 1, exclusive")
        # Audit the actual retained band, including reflection and padding.
        size, modes = fourier_grid(options, shape)
        _tucker_ranks(width, _joint_modes(modes, size), fraction)


class ConvEncoder(nn.Module):
    """Encode neighbouring map values before mixing them with conditions and clocks."""

    def __init__(self, scalars, maps, shape, width):
        super().__init__()
        self.scalars = scalars
        self.shape = (maps, *shape)
        conv = CONV[len(shape) - 1]
        pool = (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)[len(shape) - 1]
        channels = max(1, width // 3)
        coarse = tuple((n + 3) // 4 for n in shape)
        self.local = nn.Sequential(
            conv(maps, channels, 3, padding=1), nn.SiLU(),
            conv(channels, channels, 3, padding=1), nn.SiLU(),
            pool(coarse), nn.Flatten(),
        )
        self.size = scalars + channels * math.prod(coarse)

    def forward(self, z):
        maps = z[:, self.scalars:].unflatten(1, self.shape)
        return torch.cat((z[:, :self.scalars], self.local(maps)), dim=1)


def _pool(z, step=2):
    pool = (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d)[z.ndim - 3]
    return pool(z, step, ceil_mode=True)


def resize(z, size, *, antialias=False):
    if antialias and len(size) != 2:
        # PyTorch's antialiased linear kernel is 2D. Apply it separably
        # to rows along each spatial axis, leaving batch and channels intact.
        for i, n in enumerate(reversed(size), 1):
            rows = z.movedim(-i, -1)
            if rows.size(-1) != n:
                flat = rows.reshape(-1, 1, 1, rows.size(-1))
                small = F.interpolate(flat, size=(1, n), mode="bilinear", align_corners=False, antialias=True)
                z = small.reshape(*rows.shape[:-1], n).movedim(-1, -i)
        return z
    mode = ("linear", "bilinear", "trilinear")[len(size) - 1]
    return F.interpolate(z, size=size, mode=mode, align_corners=False, antialias=antialias)


def resize_radius(source, actual):
    """Include both weight placement and reduction error, only during search."""
    # A floating-point cell centre can move a tap across the edge of the
    # kernel. Locate its support in integer half-cell units instead. Apply
    # the same triangular kernel to the signed and absolute contributions.
    ref = torch.stack((source, source.abs()))
    steps = 0
    for axis, m in enumerate(reversed(actual.shape[2:]), 1):
        n = ref.size(-axis)
        if n == m:
            continue
        taps = (2 * n + m - 1) // m
        center = (2 * torch.arange(m)[:, None] + 1) * n
        idx = (center - m - 2 * n) // (2 * m) + 1 + torch.arange(taps)
        weight = (2 * n - (center - (2 * idx + 1) * m).abs()).clamp_min(0)
        weight[(idx < 0) | (idx >= n)] = 0
        weight = weight.to(ref)
        weight /= weight.sum(-1, keepdim=True)
        rows = ref.movedim(-axis, -1)
        ref = (rows[..., idx.clamp(0, n - 1)] * weight).sum(-1).movedim(-1, -axis)
        steps += taps + 1
    # The measured difference also covers casting to the predictor dtype.
    return (actual.to(source) - ref[0]).abs() + ref[1] * (steps * torch.finfo(source.dtype).eps)


def _grid_channels(z):
    return working_rows(z, math.prod(z.shape[2:]))


def _fine_grid(encode, z, width):
    # Hold the skip connection, but not all the activations that produced it.
    return recompute(encode, z) if width > _grid_channels(z) else encode(z)


class UNet(nn.Module):
    def __init__(self, c, k, width, ndim):
        super().__init__()

        conv = CONV[ndim - 1]

        def block(i):
            return nn.Sequential(
                conv(i, width, 3, padding=1),
                nn.GELU(),
                conv(width, width, 3, padding=1),
                nn.GELU(),
            )

        self.local = block(c)
        self.coarse = block(width)
        self.out = nn.Sequential(block(width * 2), conv(width, k, 1))

    def forward(self, z):
        fine = _fine_grid(self.local, z, self.local[0].out_channels)
        low = self.coarse(_pool(fine))
        up = resize(low, fine.shape[2:])
        return self.out(torch.cat([fine, up], dim=1))


def _local_basis(grid, shape):
    """Linear radial hats at the center and in the signed axial directions."""
    # Work in array order on the operator grid, before padding or reflection.
    faces = [grid[a + "_edges"] for a in reversed("xyz"[:len(shape)])]
    steps = [(float(e[-1]) - float(e[0])) / n for e, n in zip(faces, shape)]
    # Truncate the physical ball at three offsets per axis on thin cells.
    # This bounds work even if the cell aspect ratio is very large.
    axes = []
    for step in steps:
        h = (step / max(steps)) / 1.2  # First radial peak in units of the widest cell.
        reach = 3 if 3 * h < 2 else 2
        axes.append(torch.arange(-reach, reach + 1, dtype=torch.float64) * h)
    delta = torch.stack(torch.meshgrid(*axes, indexing="ij"))
    r = delta.norm(dim=0)
    center = (1 - r).relu()
    shell = torch.minimum(r, (2 - r).relu())
    directions = torch.cat((delta, -delta)).relu()
    length = delta.abs().sum(0)
    directions /= length.masked_fill(length == 0, 1)
    basis = torch.cat((center[None], shell * directions))
    # The constant Cartesian cell volume cancels in each normalized integral.
    return basis / basis.sum(tuple(range(1, basis.ndim)), keepdim=True)


class LocalIntegral(nn.Module):
    """Combine the basis first, then apply a zero-extended convolution."""

    def __init__(self, width, basis):
        super().__init__()
        self.register_buffer("basis", basis, persistent=False)
        self.weight = nn.Parameter(torch.empty(width, width, len(basis)))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.conv = (F.conv1d, F.conv2d, F.conv3d)[basis.ndim - 2]

    def forward(self, z):
        kernel = (self.weight @ self.basis.flatten(1)).unflatten(-1, self.basis.shape[1:])
        if z.device.type == "cpu" and z.dtype == torch.float64:
            # CPU double convolution can expand every patch. Limit that
            # workspace by slicing the first axis with its full halo.
            plane = len(z) * math.prod(z.shape[3:]) * kernel[0].numel() * z.element_size()
            block = max(1, (64 << 20) // plane)
            if block < z.size(2):
                halo, *pad = [n // 2 for n in kernel.shape[2:]]
                padded = F.pad(z, (0, 0) * len(pad) + (halo, halo))
                return torch.cat([
                    self.conv(padded[:, :, i:i + block + 2 * halo], kernel, padding=(0, *pad))
                    for i in range(0, z.size(2), block)
                ], dim=2)
        return self.conv(z, kernel, padding="same")


def fourier_grid(options, spatial):
    dims = list(options.get("latent_grid", spatial))
    if options.get("even_x"):
        dims[-1] *= 2
    padding = options.get("padding", FOURIER_DEFAULTS["padding"])
    size = tuple(n + 2 * padding for n in dims)
    return size, mode_counts(options, len(size))


def _joint_modes(modes, shape):
    # rfftn stores nonnegative x frequencies. Other axes have disjoint
    # [0, m) and [-m, 0) bands, even at Nyquist.
    signed = [min(m, n // 2) for m, n in zip(modes[:-1], shape[:-1])]
    return [*signed, min(modes[-1], shape[-1] // 2 + 1)]


def _tucker_ranks(width, modes, fraction):
    shape = (width, width, *modes)
    ranks = [math.ceil(fraction * n) for n in shape]
    if math.prod(ranks) + sum(n * r for n, r in zip(shape, ranks)) >= math.prod(shape):
        raise ValueError("tucker_rank_fraction does not reduce the effective Fourier weights")
    return ranks


class TuckerWeights(nn.Module):
    def __init__(self, regions, width, modes, fraction):
        super().__init__()
        shape = (width, width, *modes)
        ranks = _tucker_ranks(width, modes, fraction)
        self.core = nn.Parameter(torch.randn(regions, *ranks, 2) / width)
        self.factors = nn.ParameterList()
        for n, rank in zip(shape, ranks):
            # Unit complex row norms preserve the dense initial weight variance.
            factor = torch.randn(regions, n, rank, 2)
            factor /= torch.linalg.vector_norm(factor, dim=(-2, -1), keepdim=True)
            self.factors.append(nn.Parameter(factor))

    def forward(self, x, index):
        incoming, outgoing, *spatial = [torch.view_as_complex(f[index]) for f in self.factors]
        x = torch.einsum("bi...,ir->br...", x, incoming)
        kernel = torch.view_as_complex(self.core[index])
        # Each contraction moves the next mode from axis 2 to the end.
        for factor in spatial:
            kernel = torch.tensordot(kernel, factor, dims=([2], [1]))
        response = torch.einsum("br...,rs...->bs...", x, kernel)
        return torch.einsum("bs...,os->bo...", response, outgoing)


class AxialFourierLayer(nn.Module):
    def __init__(self, width, modes, shape):
        super().__init__()
        self.weights = nn.ParameterList(
            nn.Parameter(torch.randn(width, width, min(m, n // 2 + 1), 2) / width)
            for m, n in zip(modes, shape)
        )
        conv = CONV[len(shape) - 1]
        self.mix = nn.Sequential(conv(width, 2 * width, 1), nn.GELU(), conv(2 * width, width, 1))

    def forward(self, z):
        # Each transform acts on the same input. All other axes index independent lines.
        def along(dim, weight):
            lines = z.movedim(dim, -1)
            band = torch.fft.rfft(lines)[..., :weight.size(-2)].contiguous()
            mixed = torch.einsum("bi...m,iom->bo...m", band, torch.view_as_complex(weight))
            return torch.fft.irfft(mixed, n=lines.size(-1)).movedim(-1, dim)

        total = reduce(add, (along(dim, w) for dim, w in enumerate(self.weights, 2)))
        # Only the pointwise expansion can be split without cutting a Fourier line.
        block = max(1, _grid_channels(z) * z.size(2) // (2 * z.size(1)))
        if block < z.size(2):
            return z + torch.cat([recompute(self.mix, part) for part in total.split(block, 2)], dim=2)
        return z + self.mix(total)


class FourierLayer(nn.Module):
    def __init__(self, width, modes, shape, basis=None, fraction=None):
        super().__init__()
        *signed, mx = _joint_modes(modes, shape)
        blocks = product(*[(slice(0, m), slice(-m, None)) for m in signed])
        self.regions = [(Ellipsis, *axes, slice(0, mx)) for axes in blocks]
        self.mx = mx
        self.tucker = None
        if fraction is None:
            self.weights = nn.Parameter(torch.randn(len(self.regions), width, width, *signed, mx, 2) / width)
        else:
            self.tucker = TuckerWeights(len(self.regions), width, [*signed, mx], fraction)
        self.skip = CONV[len(shape) - 1](width, width, 1)
        self.local = LocalIntegral(width, basis) if basis is not None else None

    def forward(self, z):
        # Other axes never mix x frequencies. Transform only the retained
        # band there, then let irfft restore the omitted zeros and odd length.
        dims = tuple(range(2, z.ndim - 1))
        n, modes = z.size(-1), self.mx
        # Only the transforms outside the learned channel mixing are independent.
        # Copy the retained band so each full spectrum can be freed immediately.
        block = _grid_channels(z) if 4 * modes < n else z.size(1)
        # Preserve alignment of FFT inputs even when the grid has an odd number of points.
        block += block % 2
        if block < z.size(1):
            spectrum = torch.cat([torch.fft.rfft(v)[..., :modes].contiguous() for v in z.split(block, 1)], 1)
        else:
            spectrum = torch.fft.rfft(z)[..., :modes]
        if dims:
            spectrum = torch.fft.fftn(spectrum, dim=dims)
        out = torch.zeros_like(spectrum)
        for i, region in enumerate(self.regions):
            x = spectrum[region]
            if self.tucker is None:
                out[region] = torch.einsum("bi...,io...->bo...", x, torch.view_as_complex(self.weights[i]))
            else:
                out[region] = self.tucker(x, i)
        if dims:
            out = torch.fft.ifftn(out, dim=dims)
        if block < z.size(1):
            field = torch.cat([torch.fft.irfft(v, n=n) for v in out.split(block, 1)], 1)
        else:
            field = torch.fft.irfft(out, n=n)
        if self.local is not None:
            field = field + self.local(z)
        return F.gelu(field.add_(self.skip(z)))


class FiLMUNet(nn.Module):
    """Spatial encoding plus feature-wise affine conditioning at two resolutions."""

    def __init__(self, c, k, width, indices, ndim):
        super().__init__()
        conv = CONV[ndim - 1]
        self.indices = indices
        self.spatial = [i for i in range(c) if i not in indices]
        self.project = conv(len(self.spatial), width, 1)
        self.modulate = nn.Sequential(
            nn.Linear(len(indices), width), nn.SiLU(), nn.Linear(width, 4 * width)
        )
        self.local = conv(width, width, 3, padding=1)
        self.coarse = conv(width, width, 3, padding=1)
        self.out = nn.Sequential(
            conv(2 * width, width, 3, padding=1), nn.GELU(), conv(width, k, 1)
        )

    def forward(self, z):
        factors = self.modulate(z.flatten(2)[:, self.indices, 0])
        a, b, c, d = factors.reshape(*factors.shape, *(1,) * (z.ndim - 2)).chunk(4, dim=1)

        def encode(v):
            x = self.project(v[:, self.spatial])
            return x + F.gelu((1 + a) * self.local(x) + b)

        fine = _fine_grid(encode, z, self.project.out_channels)
        low = _pool(fine)
        low = low + F.gelu((1 + c) * self.coarse(low) + d)
        up = resize(low, fine.shape[2:])
        return self.out(torch.cat((fine, up), dim=1))


class GridGRU(nn.Module):
    """Reset at each trajectory. Recur in time, sharing weights across grid locations."""

    def __init__(self, c, k, width, ndim):
        super().__init__()
        conv = CONV[ndim - 1]
        self.encode = conv(c, width, 3, padding=1)
        self.gru = nn.GRU(width + 1, width)
        self.decode = conv(width, k, 3, padding=1)

    def forward(self, z, tau, *, carry=None):
        return history_frames(self._step, z, tau, self.gru.hidden_size, carry)

    def _step(self, z, dt, state):
        x = F.gelu(self.encode(z)).movedim(1, -1)
        seq = x.flatten(1, -2)
        dt = dt[:, None, None].expand(-1, seq.size(1), 1)
        states, state = self.gru(torch.cat((seq, dt), dim=2), state)
        return self.decode(states.reshape(x.shape).movedim(-1, 1)), state


class ConvRNN(nn.Module):
    """Causal grid state. Each update carries past inputs one cell farther per axis."""

    def __init__(self, c, k, width, ndim):
        super().__init__()
        conv = CONV[ndim - 1]
        self.drive = conv(c + 1, width, 1)
        self.recurrent = conv(width, width, 3, padding=1, bias=False)
        self.decode = conv(width, k, 3, padding=1)

    def forward(self, z, tau, *, carry=None):
        return history_frames(self._step, z, tau, self.recurrent.out_channels, carry)

    def _step(self, z, dt, state):
        dt = dt.view(-1, 1, *([1] * (z.ndim - 2)))
        drive = self.drive(torch.cat((z, dt.expand_as(z[:, :1])), 1))
        if state is None:
            state = torch.zeros_like(drive[:1])
        outputs = []
        for frame in drive.split(1):
            state = F.gelu(frame + self.recurrent(state))
            outputs.append(self.decode(state))
        return torch.cat(outputs), state


class CellFNO(nn.Module):
    """Mix fields on their original cells before averaging for the Fourier path."""

    def __init__(self, c, k, width, shape, size, layer, spec):
        super().__init__()
        conv = CONV[len(size) - 1]
        self.step = tuple(n // m for n, m in zip(shape, size))
        axes = (torch.tensor(spec["grid"][a], dtype=torch.float64) for a in "xyz"[:len(size)])
        factors = []
        for weights, step in zip(space_widths(spec, *axes), reversed(self.step)):
            # avg_pool includes the division by the number of fine cells.
            blocks = weights.reshape(-1, step)
            factors.append((blocks / blocks.mean(1, keepdim=True)).flatten())
        self.register_buffer("relative_volume", tensor_weights(*factors), persistent=False)
        self.lift = conv(c, 2 * width, 1)
        self.low = layer(size)
        self.out = nn.Sequential(conv(2 * width, width, 3, padding=1), nn.GELU(), conv(width, k, 1))

    def encode(self, z):
        a, b = self.lift(z).chunk(2, dim=1)
        return a * (1 + b)

    def forward(self, z):
        fine = _fine_grid(self.encode, z, self.lift.out_channels)
        coarse = _pool(fine * self.relative_volume, self.step)
        up = resize(self.low(coarse), z.shape[2:])
        return self.out(torch.cat((fine, up), dim=1))


class UNO(nn.Module):
    """Two-resolution neural operator with a fine-scale skip path."""

    def __init__(self, c, k, width, shape, layer):
        super().__init__()
        conv = CONV[len(shape) - 1]
        self.size = tuple(max(2, (n + 1) // 2) for n in shape)
        self.project = conv(c, width, 1)
        self.fine = layer(shape)
        self.low = layer(self.size)
        self.fusion = nn.Sequential(
            conv(2 * width, width, 1),
            layer(shape),
            conv(width, k, 1),
        )

    def forward(self, z):
        fine = _fine_grid(lambda x: self.fine(self.project(x)), z, self.project.out_channels)
        low = resize(fine, self.size, antialias=True)
        up = resize(self.low(low), z.shape[2:])
        return self.fusion(torch.cat((fine, up), dim=1))


def build_fourier(options, channels, k, width, spatial, spec):
    kind = options["kind"]
    size, modes = fourier_grid(options, spatial)
    basis = _local_basis(spec["grid"], options.get("latent_grid", spatial)) if kind == "local_fno" else None

    def layer(resolution):
        if kind == "ffno":
            return AxialFourierLayer(width, modes, resolution)
        return FourierLayer(width, modes, resolution, basis, options.get("tucker_rank_fraction"))

    if kind == "cell_fno":
        # This operator receives fine cells and owns its coarse path.
        return CellFNO(channels, k, width, spatial, size, layer, spec)
    if kind == "uno":
        model = UNO(channels, k, width, size, layer)
    elif kind in {"fno", "local_fno", "ffno"}:
        conv = CONV[len(spatial) - 1]
        model = nn.Sequential(conv(channels, width, 1), layer(size), layer(size), conv(width, k, 1))
    else:
        raise ValueError(f"unsupported Fourier model {kind!r}")
    setattr(model, "fourier_shape", size)
    if "latent_grid" in options:
        setattr(model, "output_size", tuple(spatial))
    return model


def fourier_output(model, z):
    even = model.options.get("even_x")
    if even:
        z = torch.cat((z, z.flip(-1)), dim=-1)
    if p := model.options.get("padding", FOURIER_DEFAULTS["padding"]):
        ndim = z.ndim - 2
        z = model(F.pad(z, (p, p) * ndim))[(Ellipsis,) + (slice(p, -p),) * ndim]
    else:
        z = model(z)
    if even:
        # Complex Fourier weights need not preserve parity. Project back
        # to the even subspace before returning the original half-domain.
        left, right = z.chunk(2, dim=-1)
        z = (left + right.flip(-1)) * .5
    if hasattr(model, "output_size"):
        z = resize(z, model.output_size)
    return z
