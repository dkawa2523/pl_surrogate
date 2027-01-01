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
    """Split independent leading entries only, keeping each spatial frame or local system intact."""
    block = frame_block(frames, width, shape)
    if len(frames) <= block:
        return fn(frames)
    return torch.cat([recompute(fn, x) for x in frames.split(block)])


def interval_frames(advance, z, tau, previous, channels, width, history):
    """Pair each left state with interval inputs. Only teacher starts are independent."""
    initial = z[:1, :channels]
    if previous is not None:
        starts = torch.cat((initial, previous))
        pairs = torch.cat((starts, z[1:]), 1)
        values = independent_frames(advance, pairs, width, z.shape[2:])
        return torch.cat((initial, values))

    def recur(frames, _dt, state):
        outputs = []
        for x in frames.split(1):
            state = x[:, :channels] if state is None else advance(torch.cat((state, x), 1))
            outputs.append(state)
        return torch.cat(outputs), state

    return history(recur, z, tau, width)
