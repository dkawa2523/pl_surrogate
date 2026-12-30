"""Bound activations without changing a model's spatial or temporal support."""

import math

import torch


def recompute(fn, *args):
    """Replay deterministic blocks in backward, retaining gradients through all inputs."""
    if not torch.is_grad_enabled():
        return fn(*args)
    from torch.utils.checkpoint import checkpoint
    return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)


def frame_block(frames, width, shape):
    # Leave room for workspaces and gates. Always use complete spatial frames.
    return max(1, (4 << 20) // (math.prod(shape) * width * frames.element_size()))


def independent_frames(fn, frames, width, shape):
    """Split only independent frames. Recurrent models manage their own state."""
    block = frame_block(frames, width, shape)
    if len(frames) <= block:
        return fn(frames)
    return torch.cat([recompute(fn, x) for x in frames.split(block)])
