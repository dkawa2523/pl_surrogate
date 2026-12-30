"""Spatial input projections and comparison of fixed sampling layouts."""

import numpy as np
import torch

from .grid import space_weights, widths
from .transforms import standardized_channel


def coincident_rows(*columns):
    """Indices and run lengths for repeated rows at the encoder's precision."""
    order = np.lexsort(columns)
    if not len(order):
        return order, order
    same = np.ones(len(order) - 1, dtype=bool)
    for column in columns:
        x = column[order]
        same &= x[1:] == x[:-1]
    counts = np.diff(np.flatnonzero(np.r_[True, ~same, True]))
    return order[np.r_[same, False] | np.r_[False, same]], counts[counts > 1]


def reduce_frames(rows, reduce):
    """Reuse an exact reduction while a channel is unchanged. Keep every frame."""
    previous = None
    for row in rows:
        if previous is None or not np.array_equal(previous, row):
            value = reduce(row)
            previous = row
        yield value


def exact_weights(weights):
    """Drop a common binary denominator, retaining even one-bit differences."""
    ratios = [w.as_integer_ratio() for w in weights.tolist()]
    scale = max((d for _, d in ratios), default=1)
    return [n * (scale // d) for n, d in ratios]


def _modes(eigenpairs, rank, floor=0.0, *, resolve_ties=False, frame_peaks=None, frame_count=None, scores=None):
    values, u = eigenpairs
    tolerance = torch.finfo(values.dtype).eps * (frame_count or len(values))
    keep = values > max(floor, values[-1] * tolerance)
    if not keep.any():
        raise ValueError("no resolvable variation between training fields for projection")
    scale = values[keep][-rank:].flip(0).sqrt()
    u = u[:, keep][:, -rank:].flip(1)
    left = u if scores is None else scores(u)
    magnitude = left.abs()
    if frame_peaks is not None:
        # Orient each mode by the largest original frame, even after merging rows.
        magnitude *= frame_peaks[:, None]
    if resolve_ties:
        # Changing source density can break an exact tie by roundoff.
        # Keep the original orientation for existing unweighted fits.
        magnitude = (magnitude >= magnitude.amax(0) * (1 - tolerance * 8)).byte()
    u = u * left[magnitude.argmax(0), torch.arange(len(scale))].sign()
    return u, scale


def _center(x):
    """Center in place. Identical rows must give exactly zero variation."""
    origin = x[0].clone()
    x -= origin
    center = x.mean(0)
    x -= center
    return origin + center


def snapshot_modes(x, rank, weight):
    """Method of snapshots. The Gram matrix is only cases by cases."""
    center = _center(x)
    u, scale = _modes(torch.linalg.eigh((x * weight) @ x.T), rank)
    return center, (u / scale).T @ x, u * scale


def _products(z, c):
    # First order in the map, second order in the controls. Avoid duplicate products.
    i, j = torch.triu_indices(c.size(1), c.size(1), device=c.device)
    return torch.cat((z, (c[:, :, None] * z[:, None, :]).flatten(1), c[:, i] * c[:, j]), 1)


def project_maps(model, maps, controls, resolution=None, *, direct=None):
    centered = maps - model.map_mean
    z = centered @ model.projection.T
    if resolution is not None:
        # Estimate roundoff even for nearly orthogonal inputs and fitted
        # modes. Use the operand norms and a product plus pairwise sums
        # as a scale, not an absolute tolerance or an error guarantee.
        # A float32 sum of squares can overflow for finite coefficients.
        size = torch.linalg.vector_norm(centered, dim=1, keepdim=True, dtype=torch.float64)
        scale = size * torch.linalg.vector_norm(model.projection, dim=1, dtype=torch.float64)
        scale *= 1 + (centered.size(1) - 1).bit_length()
    if direct is not None and len(z) != len(direct):
        # Only the input maps are static. Controls and comparisons stay per frame.
        z = z.expand(len(direct), -1)
        if resolution is not None:
            scale = scale.expand_as(z)
    if model.coupling is not None:
        ones = torch.ones_like(controls[:, :1])
        if resolution is not None:
            c = controls.abs().to(scale)
            # Propagate the first projection through the map products and
            # add the absolute contributions of this second reduction.
            terms = torch.cat((_products(scale + z.abs(), c), c, ones), 1)
            scale = terms @ model.coupling.to(scale).abs().T
        z = torch.cat((_products(z, controls), controls, ones), 1) @ model.coupling.T
    if resolution is not None:
        resolution.append((direct, z, scale * torch.finfo(z.dtype).eps))
    return z


def projection_block(row):
    """Number of rows in a projection workspace of about 16 MiB, or one larger row."""
    return max(1, (16 << 20) // (row.numel() * row.element_size()))


def _map_rms(total, dtype):
    rms = total.sqrt()
    if rms <= torch.finfo(dtype).eps**.5:
        raise ValueError("input map variation lost on the source grid")
    return rms


def _compact_spectrum(blocks, axis, rank, frames, dtype, width):
    """Rayleigh-Ritz on the short axis. Only use well-separated, converged modes."""
    # Apply the weighted Gram without materializing it or consuming the model RNG.
    z = torch.randn(len(axis), width, dtype=axis.dtype, generator=torch.Generator())
    eps = torch.finfo(axis.dtype).eps
    total = axis.new_zeros(())
    # Cap rereads. A flat spectrum or a cluster at the cutoff needs the Gram.
    for step in range(7):
        q = torch.linalg.qr(z).Q
        z.zero_()
        for x, y in blocks():
            if x.requires_grad:
                return None
            z.addmm_(x, y.T @ q)
            if not step:
                total += (x * y).sum()
            del x, y
        if not step:
            rms = _map_rms(total, dtype)
        gram = q.T @ z
        gram = (gram + gram.T) * .5
        values, v = torch.linalg.eigh(gram)
        # Even a starting block orthogonal to a leading mode must not hide it.
        # Bound the complement by the next Ritz value plus ALL omitted variance.
        tail = (total - gram.trace()).clamp_min(0.)
        cutoff = values[-1] * eps * frames
        keep = min(rank, int((values > cutoff).sum()))
        if not keep:
            break
        next_value = values[-keep - 1] + tail
        gap = values.diff()[-keep:]
        gap[0] -= tail
        if gap.min() <= max(cutoff, values[-1] * eps**.5) or (keep < rank and next_value >= cutoff * .5):
            if step:
                break
            continue
        r = v[:, -keep:]
        residual = z @ r - (q @ r) * values[-keep:]
        if residual.norm() <= eps * len(axis) * gap.min():
            return (values, q @ v), rms


def _spectrum(blocks, axis, rank, frames, dtype):
    n, width = len(axis), 2 * rank + 8
    partial = n > projection_block(axis) and width * 8 <= n
    if partial:
        compact = _compact_spectrum(blocks, axis, rank, frames, dtype, width)
        if compact is not None:
            return compact
    gram = axis.new_zeros(n, n)
    for x, y in blocks():
        gram.addmm_(x, y.T)
        del x, y
    rms = _map_rms(gram.trace(), dtype)
    if partial and not gram.requires_grad:
        # Diffuse variance still needs the Gram, but not every eigenvector.
        # One extra eigenvalue detects ties across the requested cutoff.
        from scipy.linalg import eigh

        values, u = map(torch.from_numpy, eigh(gram.numpy(), subset_by_index=(n - rank - 1, n - 1)))
        eps = torch.finfo(values.dtype).eps
        if values.diff().min() > values[-1] * max(eps**.5, eps * frames):
            return (values, u), rms
    return torch.linalg.eigh(gram), rms


def variance_modes(read, clocks, options, space, counts):
    """Weighted PCA from complete observations, with the smaller Gram when the clock is long."""
    masses, peaks = [], []
    frame_count = 0
    for clock, n in zip(clocks, counts, strict=True):
        w = widths(clock)
        w /= w.sum()
        frame_count += len(w)
        if n < len(w):
            # A static row carries the case's mass, retaining its largest frame for orientation.
            peaks.append(w.max().sqrt().reshape(1))
            w = w.new_ones(1)
        else:
            peaks.append(torch.ones_like(w))
        masses.append(w)
    frames = torch.cat(masses) / len(clocks)
    t, p = len(frames), len(space)
    # Block the long axis. Keep the original frame Gram for small fits,
    # including their choice of basis within repeated eigenspaces.
    tall = t > p and t > projection_block(frames)
    length = t if tall else p
    block = projection_block(space if tall else frames)
    spans = [slice(i, min(i + block, length)) for i in range(0, length, block)]
    rows, columns = slice(0, t), slice(0, p)
    if tall:
        # Diagonalize A' A where A includes sqrt(time) and sqrt(space).
        # Recover the frame scores only for the sign convention.
        origin = read(slice(0, 1), columns)[0]
        offset = sum(frames[r] @ (read(r, columns) - origin) for r in spans)
        mean = origin + offset

        def centered(r):
            x = read(r, columns)
            x -= origin
            x -= offset
            x *= frames[r].sqrt()[:, None]
            return x

        root = space.sqrt()

        def blocks():
            for r in spans:
                x = (centered(r) * root).T
                yield x, x

        def scores(v):
            vectors = root[:, None] * v
            return torch.cat([centered(r) @ vectors for r in spans])
    else:
        # The frame Gram A A' accumulates over columns. Re-read large maps
        # to recover the modes without retaining a full standardized copy.
        mean = space.new_empty(p)
        scores = None

        def center(col):
            x = read(rows, col)
            origin = x[0].clone()
            x -= origin
            offset = frames @ x
            x -= offset
            x *= frames.sqrt()[:, None]
            mean[col] = origin + offset
            return x

        cached = center(columns) if len(spans) == 1 else None

        def blocks():
            for col in spans:
                x = cached if cached is not None else center(col)
                yield x * space[col], x

    dtype = torch.float32 if options.get("precision") == "float32" else space.dtype
    eigenpairs, rms = _spectrum(blocks, space if tall else frames, options["input_rank"], frame_count, dtype)
    u, singular = _modes(eigenpairs, options["input_rank"], resolve_ties=True, frame_peaks=torch.cat(peaks),
                         frame_count=frame_count, scores=scores)
    if tall:
        basis = u.T * root / rms
    else:
        basis = space.new_empty(len(singular), p)
        for col in spans:
            x = cached if cached is not None else center(col)
            basis[:, col] = ((u / singular).T @ x) * space[col] / rms
    options["input_rank"] = len(basis)
    return mean, basis, None


def map_modes(x, training, options, spec, stats, pixels, *, weighted, scaled_maps=0, measure=None):
    """Fit once, or allocate the same buffers for a saved predictor."""
    method = options.get("input_basis", "variance")
    rank = options.get("input_rank", 8)
    if training is None:
        mean = torch.empty(pixels, dtype=torch.float64)
        basis = mean.new_empty(options.get("map_rank", rank), pixels)
        coupling = None
        if method == "interaction":
            c = len(options["interacting"])
            coupling = mean.new_empty(rank, (len(basis) + 1) * (c + 1) + c * (c + 1) // 2)
        return mean, basis, coupling
    if measure is not None:
        # Response and POD coefficient fits have one frame per case. Work in the source
        # inner product, then fold the metric into the saved projection.
        factor = (measure * pixels).sqrt()
        x *= factor
    scale = 1
    area = pixels
    dtype = torch.float32 if options.get("precision") == "float32" else x.dtype
    # Channels already scaled by inter-case variation use a per-map area.
    # Otherwise use the joint RMS on the actual working grid.
    if scaled_maps:
        area //= scaled_maps
    else:
        scale = (x - x.mean(0)).square().mean().sqrt()
        if scale <= torch.finfo(dtype).eps**.5:
            raise ValueError("input map variation lost on the operator grid; check latent_grid")
    if method == "variance":
        mean, basis, _ = snapshot_modes(x, rank, 1 / area)
        basis /= area * scale
        coupling = None
    elif method == "interaction":
        # Use stable spatial coordinates before fitting conditional sensitivities.
        mean = _center(x)
        u, s = _modes(torch.linalg.eigh(x @ x.T), rank, x.square().sum() * torch.finfo(dtype).eps,
                      resolve_ties=measure is not None)
        basis = ((u / s.square()).T @ x) * len(x)**.5
        options["map_rank"] = len(basis)
        controls = _controls(training, options, stats)
        z = _products(x @ basis.T, controls)
        _, weights = response_modes(z, training, options, spec, stats, controls, weighted)
        # Preserve geometric distances within the retained subspace. Give
        # geometry and the estimated response equal total training variance.
        direct = weights.new_zeros(len(s), weights.size(1))
        direct[:, :len(s)] = torch.diag(s / s.norm())
        coupling = torch.cat((direct, weights)) / 2**.5
    else:
        controls = _controls(training, options, stats)
        mean, basis = response_modes(x, training, options, spec, stats, controls, weighted)
        coupling = None
    options["input_rank"] = len(basis if coupling is None else coupling)
    if measure is not None:
        mean /= factor
        basis *= factor
    return mean, basis, coupling


def _controls(training, options, stats):
    sample = training[0][0]
    indices = [j for j, k in enumerate(sample.names) if k in sample.signature["conditions"]]
    if indices:
        return torch.stack([torch.stack([
            standardized_channel(s, stats, options, j, s.names[j], vector=True).reshape(-1)[0]
            for j in indices]) for s, _ in training])


def response_modes(x, training, options, spec, stats, controls, weighted):
    """Reduced-rank regression directions on training maps, conditional on scalar inputs."""
    from .losses import loss_scales

    sample = training[0][0]
    n = len(training)
    mean = _center(x)
    centered = x
    interaction = options["input_basis"] == "interaction"
    dtype = torch.float32 if options.get("precision") == "float32" else x.dtype
    floor = x.square().sum() * torch.finfo(dtype).eps
    # Residualize against available controls. Do not attribute their linear effect to a map.
    if controls is not None:
        center = controls.mean(0)
        q, singular, vt = torch.linalg.svd(controls - center, full_matrices=False)
        keep = singular > singular[0] * torch.finfo(dtype).eps**.5
        q = q[:, keep]
        projected = q.T @ x
        if interaction:
            # Remove the same fitted control trend at inference. Test resolvability
            # against the original product features, before subtracting that trend.
            trend = (vt[keep].T / singular[keep]) @ projected
            offset = mean - center @ trend
        x = x - q @ projected
        if interaction:
            centered = x

    # X = U S V'. The dominant left singular vectors of U'Y select
    # combinations of whitened input scores. Never construct a pixels x pixels matrix.
    u, singular = _modes(torch.linalg.eigh(x @ x.T), n, floor)
    # Reproject on the label side, too. Small singular values can spoil U's
    # orthogonality to the controls in a snapshot eigendecomposition.
    left = u - q @ (q.T @ u) if controls is not None else u
    area = space_weights(spec, *sample.axes.values()) if weighted else x.new_ones(sample.shape[1:])
    gram = x.new_zeros(u.size(1), u.size(1))
    energy = 0.0
    scales = loss_scales(stats, spec, options, projection=True)
    for i, name in enumerate(spec["targets"]):
        values = torch.cat([y[name] for _, y in training])
        active = torch.isfinite(values).all(0)
        if not active.any():
            raise ValueError(f"{name}: response projection needs common observed points")
        y = values[:, active]
        w = area[active]
        y -= y[0].clone()
        y -= y.mean(0)
        y *= (w / w.sum()).sqrt() / scales[i]
        energy += y.square().sum()
        scores = left.T @ y
        gram += scores @ scores.T
    rotation, strength = _modes(torch.linalg.eigh(gram), options["input_rank"], energy * torch.finfo(x.dtype).eps * n)
    # X^+ U R = V S^-1 R. One inverse factor converts X' U to V.
    basis = ((u / singular.square()) @ rotation).T @ x
    # Normalize on the same distribution seen at inference.
    signs = basis[torch.arange(len(basis)), basis.abs().argmax(1)].sign()
    rms = (centered @ basis.T).square().mean(0).sqrt()
    gain = signs * (strength / strength.norm()) / rms
    basis = basis * gain[:, None]
    if interaction:
        basis = torch.cat((basis, -basis @ trend.T, -basis @ offset[:, None]), 1)
    return mean, basis
