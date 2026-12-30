"""Two-resolution convolution with band-limited hidden activations on a uniform plane."""

import torch
from torch import nn


def _cosine_map(n, m, cells):
    # Even extension about the domain ends. Keep only modes both grids resolve.
    modes = torch.arange(min(n, m), dtype=torch.float64)

    def basis(size):
        x = torch.arange(size, dtype=torch.float64)
        x = (x + .5) / size if cells else x / (size - 1)
        return torch.cos(torch.pi * x[:, None] * modes)

    source = basis(n).T
    weighted = source.clone()
    if not cells:
        weighted[:, [0, -1]] *= .5
    return basis(m) @ (weighted / (weighted * source).sum(dim=1, keepdim=True))


class CosineResize(nn.Module):
    def __init__(self, source, target, cells):
        super().__init__()
        for axis, n, m in zip("yx", source, target):
            self.register_buffer(axis, _cosine_map(n, m, cells), persistent=False)

    def forward(self, z):
        return ((z @ self.x.T).transpose(-2, -1) @ self.y.T).transpose(-2, -1)


def _activation(shape, cells):
    # Double the number of intervals, keeping endpoints on nodal grids.
    fine = [2 * n if cells else 2 * n - 1 for n in shape]
    return nn.Sequential(CosineResize(shape, fine, cells), nn.LeakyReLU(.1), CosineResize(fine, shape, cells))


class CNO(nn.Module):
    def __init__(self, inputs, outputs, width, shape, cells):
        super().__init__()
        small = [(n + 1) // 2 if cells else n // 2 + 1 for n in shape]

        def conv(channels):
            return nn.Conv2d(channels, width, 3, padding=1)

        def block(activation):
            return nn.Sequential(conv(width), activation, conv(width), activation)

        fine = _activation(shape, cells)
        self.lift = nn.Conv2d(inputs, width, 1)
        self.fine = block(fine)
        self.down = CosineResize(shape, small, cells)
        self.coarse = block(_activation(small, cells))
        self.up = CosineResize(small, shape, cells)
        # Keep the final response at the requested sample sites, including narrow peaks.
        self.out = nn.Sequential(conv(2 * width), fine, conv(width), nn.LeakyReLU(.1), nn.Conv2d(width, outputs, 1))

    def forward(self, z):
        z = self.lift(z)
        z = z + self.fine(z)
        a = self.down(z)
        a = self.up(a + self.coarse(a))
        return self.out(torch.cat((z, a), dim=1))
