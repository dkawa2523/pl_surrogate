"""Predict volumetric absorption from a depth profile and an incident beam."""

import argparse
import json
from pathlib import Path

import numpy as np


def make(folder, cells, attention=False):
    folder.mkdir(parents=True)
    grid = {}
    for key, n in zip("xyz", (8, 6, 4)):
        edges = np.linspace(0, 1, n + 1)
        grid[key + "_edges"] = edges.tolist()
        grid[key] = ((edges[:-1] + edges[1:]) / 2).tolist()
    z, y, x = (np.array(grid[k]) for k in "zyx")
    dz = np.diff(grid["z_edges"])

    def case(a, b, name, split=None):
        alpha = 1 + a * (2*z - .5)  # homogeneous within each layer
        beam = 2 + b * (x[None, :] + y[:, None] - .5)
        maps = {"alpha": alpha, "beam": beam}
        if cells:
            # A layer fills the plane. The incident flux labels each entire ray.
            maps["alpha"], maps["beam"] = np.broadcast_arrays(alpha[:, None, None], beam)
        row = dict(id=name, maps={k: v.tolist() for k, v in maps.items()})
        if split:
            # Attenuation along +z, no scattering or reflection.
            transmission = np.exp(-np.r_[0., np.cumsum(alpha * dz)])
            q = (-np.diff(transmission) / dz)[:, None, None] * beam
            row.update(split=split, truth={"q": q.tolist()})
        return row

    cases = []
    for split, values in [("train", [-.8, -.5, -.2, .2, .5, .8]), ("val", [-.6, .4]), ("test", [-.3, .7])]:
        cases.extend(case(a, b, f"{split}_{i}_{j}", split)
                     for i, a in enumerate(values) for j, b in enumerate(values))
    job = dict(grid=grid, units={"alpha": "1/m", "beam": "W/m2"}, targets={"q": "W/m3"},
               features=["alpha", "beam"], cases=cases, seed=11)
    net = dict(width=12, epochs=100, every=10, batch_size=36, lr=.01)
    if cells:
        net.update(modes=2)
        reduced = dict(net, latent_grid=[2, 3, 4])
        job["models"] = {"coarse": dict(kind="uno", **reduced), "local": dict(kind="cell_fno", **reduced),
                         "fourier": dict(kind="fno", **net), "integral": dict(kind="local_fno", **net)}
    else:
        job["map_grids"] = {
            "depth": dict(maps=["alpha"], points=z[:, None].tolist()),
            "plane": dict(maps=["beam"], grid={"x": grid["x"], "y": grid["y"]}),
        }
        kernel = dict(kind="rbf", length_scale=[3, 3])
        job["models"] = {"gaussian": kernel, "response": dict(**kernel, affine_input="beam"),
                         "branches": dict(kind="multi_deeponet", **net), "product": dict(kind="mionet", **net)}
    if attention:
        # Keep the original candidates and data split for comparison.
        extra = dict(width=24, epochs=150, every=10, batch_size=12, lr=.004, schedule="cosine")
        if cells:
            job["models"]["states"] = dict(kind="transolver3", slices=32, **extra)
        else:
            job["models"]["sources"] = dict(kind="gnot", **extra)
    reference = case(.1, -.4, "new", "test")
    del reference["split"]
    query = dict(id=reference["id"], maps=reference["maps"])
    later = dict(targets=job["targets"], cases=[reference],
                 provenance={"new": dict(source="analytic attenuation in each layer",
                                         used_for_training_or_tuning=False, derived_from_prediction=False)})
    power = dict(field="q", spatial="integral")
    for name, data in (("train", job), ("request", dict(cases=[query])), ("reference", later),
                       ("measure", dict(observations={"absorbed": power}))):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cells", action="store_true", help="extend the known inputs onto the output cells")
    parser.add_argument("--attention", action="store_true",
                        help="include GNOT on separate inputs or Transolver-3 with --cells")
    args = parser.parse_args()
    make(args.directory, args.cells, args.attention)
