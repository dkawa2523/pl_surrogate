"""Generate a nodal temperature volume and a measurement request, without training."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pl_field import observe_tensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)

    grid = {k: np.linspace(0, 1, n).tolist() for k, n in zip("xyz", (24, 16, 8))}
    z, y, x = torch.meshgrid(*(torch.tensor(grid[k], dtype=torch.float64) for k in "zyx"),
                             indexing="ij")
    a = torch.tensor(2., dtype=torch.float64, requires_grad=True)
    temperature = 300 + a * x + 3 * y + 5 * z
    u = np.linspace(0, 1, 10).tolist()
    plane = dict(origin=[0, 0, .25], basis=[[1, 0, .25], [0, 1, .5]],
                 u=u, v=np.linspace(0, 1, 6).tolist())
    line = dict(origin=[0, .5, .5], basis=[[1, 0, .25]], u=u)
    rules = {f"{key}_{op}": dict(field="T", spatial=op, section=section)
             for key, section in (("plane", plane), ("line", line))
             for op in ("profile", "mean", "integral")}

    targets = {"T": "K"}
    mean = observe_tensor({"T": temperature}, rules["plane_mean"], grid=grid, targets=targets)
    (mean - 304.625).square().backward()
    print(f"plane mean = {mean.item():.12g} K, dL/da = {a.grad.item():.12g}")

    np.savez(out / "cube.npz", T=temperature.detach().numpy())
    data = dict(grid=grid, targets=targets, cases=[dict(id="cube", fields="cube.npz")])
    for name, document in (("fields", data), ("measure", dict(observations=rules))):
        (out / f"{name}.json").write_text(json.dumps(document, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
