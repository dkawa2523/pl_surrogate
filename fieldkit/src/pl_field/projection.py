"""Training-only subspaces for spatial inputs and their saved projection."""

import torch

from .grid import space_weights, widths
from .transforms import standardized_channel


def _modes(gram, rank, floor=0.0, *, resolve_ties=False, frame_peaks=None, frame_count=None):
    values, u = torch.linalg.eigh(gram)
    tolerance = torch.finfo(values.dtype).eps * (frame_count or len(values))
    keep = values > max(floor, values[-1] * tolerance)
    if not keep.any():
        raise ValueError("no resolvable variation between training fields for projection")
    scale = values[keep][-rank:].flip(0).sqrt()
    u = u[:, keep][:, -rank:].flip(1)
    magnitude = u.abs()
    if frame_peaks is not None:
        # Orient each mode by the largest original frame, even after merging rows.
        magnitude *= frame_peaks[:, None]
    if resolve_ties:
        # Changing source density can break an exact tie by roundoff.
        # Keep the original orientation for existing unweighted fits.
        magnitude = (magnitude >= magnitude.amax(0) * (1 - tolerance * 8)).byte()
    u = u * u[magnitude.argmax(0), torch.arange(len(scale))].sign()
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
    u, scale = _modes((x * weight) @ x.T, rank)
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
    if measure is not None and method == "variance" and not scaled_maps:
        # The fitted coefficients are ordinary dot products at inference.
        # Fit with equal case mass and equal total mass per input channel.
        space, counts = measure
        masses, peaks = [], []
        for (sample, _), n in zip(training, counts, strict=True):
            w = widths(sample.t)
            w /= w.sum()
            if n < len(w):
                # One static row carries the entire case's mass. Its former
                # largest eigenvector entry was smaller by sqrt(max weight).
                peaks.append(w.max().sqrt().reshape(1))
                w = w.new_ones(1)
            else:
                peaks.append(torch.ones_like(w))
            masses.append(w)
        frames = torch.cat(masses) / len(training)
        origin = x[0].clone()
        x -= origin
        offset = frames @ x
        x -= offset
        x *= frames.sqrt()[:, None]
        gram = (x * space) @ x.T
        rms = gram.trace().sqrt()
        dtype = torch.float32 if options.get("precision") == "float32" else x.dtype
        if rms <= torch.finfo(dtype).eps**.5:
            raise ValueError("input map variation lost on the source grid")
        u, singular = _modes(gram, rank, resolve_ties=True, frame_peaks=torch.cat(peaks),
                             frame_count=sum(len(s.t) for s, _ in training))
        basis = ((u / singular).T @ x) * space / rms
        options["input_rank"] = len(basis)
        return origin + offset, basis, None
    if measure is not None:
        # Response and POD coefficient fits have one frame per case. Work in the source
        # inner product, then fold the metric into the saved projection.
        factor = (measure[0] * pixels).sqrt()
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
        u, s = _modes(x @ x.T, rank, x.square().sum() * torch.finfo(dtype).eps,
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
    u, singular = _modes(x @ x.T, n, floor)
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
    rotation, strength = _modes(gram, options["input_rank"], energy * torch.finfo(x.dtype).eps * n)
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
