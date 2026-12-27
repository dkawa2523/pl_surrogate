"""Compare a direct surface with a trace of a volume, using surface labels only."""

import argparse
import json
from pathlib import Path

import numpy as np


def temperature(x, y, z, t, amplitude):
    # L = 1 m, tau = 1 s, M = 300 K, B = 2 K/s. Insulated outer faces.
    return (300 + amplitude * np.exp(-2*t) * np.cos(np.pi*x) * np.cos(np.pi*z)
            + 2 * (1 - np.exp(-t)) * np.cos(np.pi*y))


def make(directory, height=.25, *, shape=(5, 6, 9), epochs=80):
    folder = Path(directory)
    folder.mkdir(parents=True)
    grid = {k: np.linspace(0, 1, n).tolist() for k, n in zip("xyz", reversed(shape))}
    z, y, x = np.meshgrid(*reversed(grid.values()), indexing="ij")
    sdf = -np.minimum.reduce([x, 1-x, y, 1-y, z, 1-z])
    source = 2 * np.cos(np.pi*y)
    target = {"x": np.linspace(0, 1, 10).tolist(), "y": np.linspace(0, 1, 6).tolist()}
    u, v = np.meshgrid(target["x"], target["y"])
    times = [.1, .2, .5, 1.]

    def case(name, amplitude, split=None):
        np.savez(folder / f"{name}.npz", T0=temperature(x, y, z, 0, amplitude), Q=source, sdf=sdf)
        row = dict(id=name, origin_time=0., times=times, maps=f"{name}.npz",
                   geometry={"sdf": dict(map="sdf", inside="negative", boundary="insulated cube")})
        if split:
            row.update(split=split, truth=reference(amplitude))
        return row

    def reference(amplitude):
        return {"T": [temperature(u, v, height, t, amplitude).tolist() for t in times]}

    cases = [case(f"train{i}", a, "train") for i, a in enumerate([-4, -2, -1, 1, 2, 4])]
    cases += [case("val", 2.5, "val"), case("val_cold", -2.5, "val"),
              case("cold", -3, "test"), case("hot", 3, "test")]
    net = dict(kind="coordinate", width=20, lr=.004, epochs=epochs, every=10)
    job = dict(grid=target, surface=dict(origin=[0., 0., height], basis=[[1, 0, 0], [0, 1, 0]]),
               units={"T0": "K", "Q": "K/s", "sdf": "m"}, targets={"T": "K"},
               map_grids={"volume": dict(grid=grid, maps=["T0", "Q", "sdf"])},
               cases=cases, seed=19, selection=dict(scales={"T": 1.}),
               models={"direct": net, "via_volume": dict(net, volume_grid="volume"),
                       # Only T0 varies, along a single direction. This model returns a fixed plane.
                       "compressed": dict(net, kind="mlp", input_rank=1)})
    probe = case("probe", -2.75)
    later = dict(surface=job["surface"], targets=job["targets"], cases=[dict(probe, truth=reference(-2.75))],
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
    args = parser.parse_args()
    make(args.directory, args.height)
