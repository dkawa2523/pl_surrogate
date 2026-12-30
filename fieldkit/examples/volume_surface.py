"""Predict a temperature plane from a 3D initial field and heat source, using surface labels only."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np


def temperature(x, y, z, t, amplitude, strength=2.):
    # L = 1 m, diffusivity = 1/pi² m²/s, insulated faces. Q = strength*cos(pi*y) K/s.
    return (300 + amplitude * np.exp(-2*t) * np.cos(np.pi*x) * np.cos(np.pi*z)
            + strength * (1 - np.exp(-t)) * np.cos(np.pi*y))


def make(directory, height=.25, *, shape=(5, 6, 9), epochs=80, vary_source=False, graphs=False):
    if not 0 <= height <= 1:
        raise ValueError("the plane height must lie inside the cube (0 to 1 m)")
    folder = Path(directory)
    folder.mkdir(parents=True)
    grid = {k: np.linspace(0, 1, n).tolist() for k, n in zip("xyz", reversed(shape))}
    z, y, x = np.meshgrid(*reversed(grid.values()), indexing="ij")
    sdf = -np.minimum.reduce([x, 1-x, y, 1-y, z, 1-z])
    source = np.cos(np.pi*y)
    target = {"x": np.linspace(0, 1, 10).tolist(), "y": np.linspace(0, 1, 6).tolist()}
    u, v = np.meshgrid(target["x"], target["y"])
    times = [.1, .2, .5, 1.]

    def case(name, amplitude, split=None, strength=2.):
        np.savez(folder / f"{name}.npz", T0=temperature(x, y, z, 0, amplitude), Q=strength*source, sdf=sdf)
        row = dict(id=name, origin_time=0., times=times, maps=f"{name}.npz",
                   geometry={"sdf": dict(map="sdf", inside="negative", boundary="insulated cube")})
        if split:
            row.update(split=split, truth=reference(amplitude, strength))
        return row

    def reference(amplitude, strength):
        return {"T": [temperature(u, v, height, t, amplitude, strength).tolist() for t in times]}

    if vary_source:
        # Keep both amplitudes unseen at validation and test. Direct point decoders are the default.
        pairs = {"train": product([-4, -2, 0, 2, 4], [-3, 0, 3]),
                 "val": product([-2.5, 2.5], [-2, 2]), "test": product([-3, 3], [-1, 1])}
        cases = [case(f"{split}{i}", a, split, b) for split, group in pairs.items()
                 for i, (a, b) in enumerate(group)]
        models = {kind: dict(kind=kind, features=["T0", "Q"], input_rank=2, width=24,
                             lr=.008, epochs=epochs, every=10, batch_size=15)
                  for kind in ("coordinate", "deeponet")}
    else:
        cases = [case(f"train{i}", a, "train") for i, a in enumerate([-4, -2, -1, 1, 2, 4])]
        cases += [case("val", 2.5, "val"), case("val_cold", -2.5, "val"),
                  case("cold", -3, "test"), case("hot", 3, "test")]
        net = dict(kind="coordinate", width=20, lr=.004, epochs=epochs, every=10)
        # Only T0 varies, along a single direction. The MLP returns a fixed plane.
        models = {"direct": net, "via_volume": dict(net, volume_grid="volume"),
                  "compressed": dict(net, kind="mlp", input_rank=1)}
    if graphs:
        # Use the same volume data, physical plane, times and labels as the direct decoders.
        graph = dict(features=["T0", "Q"], width=24, epochs=epochs, every=10,
                     batch_size=15, lr=.008, precision="float32")
        models["gino"] = dict(kind="gino", latent_grid=list(shape), modes=2, **graph)
        models["rigno"] = dict(kind="rigno", **graph)
    job = dict(grid=target, surface=dict(origin=[0., 0., height], basis=[[1, 0, 0], [0, 1, 0]]),
               units={"T0": "K", "Q": "K/s", "sdf": "m"}, targets={"T": "K"},
               map_grids={"volume": dict(grid=grid, maps=["T0", "Q", "sdf"])},
               cases=cases, seed=19, selection=dict(scales={"T": 1.}), models=models)
    amplitude = -2.75
    strength = 1.5 if vary_source else 2.
    probe = case("probe", amplitude, strength=strength)
    later = dict(surface=job["surface"], targets=job["targets"],
                 cases=[dict(probe, truth=reference(amplitude, strength))],
                 provenance={"probe": dict(source="insulated cube analytic surface",
                                           used_for_training_or_tuning=False, derived_from_prediction=False)})
    rules = dict(mean=dict(field="T", spatial="mean", unit="K"),
                 line=dict(field="T", spatial="profile", unit="K",
                           section=dict(origin=[0, .5], basis=[[1, 0]], u=target["x"])),
                 sensors=dict(field="T", spatial="profile", unit="K", times=[.15, .35],
                              points=[[.1, .25], [.5, .5], [.8, .7]]))
    for name, data in (("train", job), ("request", dict(cases=[probe])), ("reference", later),
                       ("measure", {"observations": rules})):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--height", type=float, default=.25, help="horizontal plane z in m")
    parser.add_argument("--vary-source", action="store_true", help="cross initial and source amplitudes for point queries")
    parser.add_argument("--graphs", action="store_true", help="compare GINO and spatial RIGNO on the same plane")
    args = parser.parse_args()
    make(args.directory, args.height, vary_source=args.vary_source, graphs=args.graphs)
