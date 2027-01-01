"""Bound activations without changing a model's spatial or temporal support."""

import math
from dataclasses import dataclass
from collections.abc import Callable
from typing import TypeVar, cast

import torch

_Output = TypeVar("_Output")


def recompute(fn: Callable[..., _Output], *args) -> _Output:
    """Replay deterministic blocks in backward, retaining gradients through all inputs."""
    if not torch.is_grad_enabled():
        return fn(*args)
    from torch.utils.checkpoint import checkpoint
    # Non-reentrant checkpoint returns the callable’s result (a tensor or a state pair).
    result = checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return cast(_Output, result)


def working_rows(like, elements):
    """Fit complete rows in about 16 MiB per temporary array."""
    return max(1, (16 << 20) // (elements * like.element_size()))


def frame_block(frames, width, shape):
    # Leave room for workspaces and gates. Always use complete spatial frames.
    return max(1, (4 << 20) // (math.prod(shape) * width * frames.element_size()))


def independent_frames(fn, frames, width, shape):
    """Split independent leading entries only, keeping each spatial frame or local system intact."""
    block = frame_block(frames, width, shape)
    if len(frames) <= block:
        return fn(frames)
    return torch.cat([recompute(fn, x) for x in frames.split(block)])


@dataclass
class HistoryState:
    """One trajectory's state and last model clock between inference blocks."""
    state: torch.Tensor | None = None
    time: torch.Tensor | None = None


def history_frames(step, z, tau, width, carry=None):
    """A streamed block starts at the previous clock, even after a nonuniform step."""
    previous = carry.time if carry is not None and carry.time is not None else tau[:1]
    dt = tau.diff(prepend=previous)
    if carry is not None:
        values, carry.state = step(z, dt, carry.state)
        carry.time = tau[-1:].clone()
        return values
    block = frame_block(z, width, z.shape[2:])
    if len(z) <= block:
        return step(z, dt, None)[0]
    if torch.is_grad_enabled():
        # Retain T/B boundary states and replay B steps, including recurrent gates.
        # A workspace-sized block can otherwise span almost the entire backward pass.
        block = math.isqrt(len(z))
    state = None
    outputs = []
    for frames, elapsed in zip(z.split(block), dt.split(block)):
        values, state = recompute(step, frames, elapsed, state)
        outputs.append(values)
    return torch.cat(outputs)


def interval_frames(advance, z, tau, previous, channels, width, carry):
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

    return history_frames(recur, z, tau, width, carry)
