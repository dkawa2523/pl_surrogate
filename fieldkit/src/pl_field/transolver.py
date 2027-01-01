"""Transolver-3 with equal point mass on a fixed grid. Each frame uses all grid points."""
import torch
from torch import nn
from torch.nn import functional as F

from .blocks import recompute


class StateBlock(nn.Module):
    """A point's assignment is shared between the global reduction and its readout."""

    def __init__(self, width, slices):
        super().__init__()
        self.d = d = width // 4
        self.slices = slices
        self.input_norm = nn.LayerNorm(width)
        self.route = nn.Linear(width, width)
        self.assign = nn.Linear(d, slices)
        nn.init.orthogonal_(self.assign.weight)
        self.temperature = nn.Parameter(torch.full((4, 1), .5))
        self.lift = nn.Linear(width, width)
        self.project = nn.Linear(width, width)
        self.update_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        self.mix = nn.Linear(d, d, bias=False)
        self.qk = nn.Linear(d, 2 * d, bias=False)

    def routing(self):
        # Combine the two linear maps before visiting the points.
        matrix = self.assign.weight @ self.route.weight.view(4, self.d, -1)
        shift = self.assign(self.route.bias.view(4, self.d))
        return matrix.flatten(0, 1), shift.flatten()

    def weights(self, x, matrix, shift):
        logits = F.linear(x, matrix, shift).unflatten(-1, (4, self.slices))
        return (logits / self.temperature.clamp_min(1.e-3)).softmax(-1).flatten(-2)

    def reduce(self, points, *routing):
        x = self.input_norm(points)
        a = self.weights(x, *routing)
        return a.transpose(1, 2) @ x, a.sum(1)

    def states(self, total, count):
        mean = (total / (count.unsqueeze(-1) + 1.e-5)).unflatten(1, (4, self.slices))
        # Apply pointwise projections once per state, outside the point loop.
        x = mean @ self.lift.weight.T.reshape(-1, 4, self.d).transpose(0, 1)
        x = x + self.lift.bias.view(4, 1, self.d)
        q, k = self.qk(x).chunk(2, -1)
        y = F.scaled_dot_product_attention(q, k, self.mix(x))
        return (y @ self.project.weight.T.reshape(4, self.d, -1)).flatten(1, 2)

    def apply_state(self, points, state, *routing):
        a = self.weights(self.input_norm(points), *routing)
        return self.update(points, a @ state)

    def update(self, points, attended):
        x = points + (attended + self.project.bias)
        return x + self.ffn(self.update_norm(x))

    def forward(self, points):
        x = self.input_norm(points)
        a = self.weights(x, *self.routing())
        return self.update(points, a @ self.states(a.transpose(1, 2) @ x, a.sum(1)))


class Transolver(nn.Module):
    def __init__(self, c, k, width, slices):
        super().__init__()
        self.tile = 32768
        self.encode = nn.Sequential(nn.Linear(c, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        # Preserve point amplitudes on the residual path up to physical readout.
        self.decode = nn.Linear(width, k)
        self.offset = nn.Parameter(torch.rand(width) / width)
        self.blocks = nn.ModuleList(StateBlock(width, slices) for _ in range(2))

    def embed(self, x):
        return self.encode(x) + self.offset

    def _tile_state(self, block, parts):
        # Normalize once over the full frame, including the final partial tile.
        routing = block.routing()
        total, counts = 0, 0
        for points in parts:
            num, den = recompute(block.reduce, points, *routing)
            total, counts = total + num, counts + den
        return block.states(total, counts), routing

    def _train_tiles(self, parts):
        tiles = [recompute(self.embed, p) for p in parts]
        for block in self.blocks:
            assert isinstance(block, StateBlock)
            state, routing = self._tile_state(block, tiles)
            tiles = [recompute(block.apply_state, p, state, *routing) for p in tiles]
        return torch.cat([recompute(self.decode, p) for p in tiles], 1)

    def _infer_tiles(self, parts):
        # Per-forward cache of attention outputs, never retained across samples or frames.
        cache = []

        def replay(p):
            x = self.embed(p)
            for layer, state, assignment in cache:
                x = layer.apply_state(x, state, *assignment)
            return x

        for block in self.blocks:
            state, routing = self._tile_state(block, (replay(p) for p in parts))
            cache.append((block, state, routing))
        return torch.cat([self.decode(replay(p)) for p in parts], 1)

    def forward(self, z):
        x = z.flatten(2).transpose(1, 2)
        if x.shape[1] <= self.tile:
            y = self.embed(x)
            for layer in self.blocks:
                y = layer(y)
            y = self.decode(y)
        elif torch.is_grad_enabled():
            y = self._train_tiles(x.split(self.tile, 1))
        else:
            y = self._infer_tiles(x.split(self.tile, 1))
        return y.transpose(1, 2).reshape(len(z), -1, *z.shape[2:])
