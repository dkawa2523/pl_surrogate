"""Small nodal fields in one, two or three dimensions. All coordinates in m, times in s."""

import argparse
import json
from pathlib import Path

import numpy as np


def make(directory, dimension, transient=False):
    folder = Path(directory)
    folder.mkdir(parents=True)
    axes = {k: np.linspace(0, 1, n) for k, n in zip("xyz"[:dimension], (7, 5, 4))}
    space = np.meshgrid(*reversed(axes.values()), indexing="ij")
    profile = sum(i * x for i, x in enumerate(reversed(space), 1)) / sum(range(1, dimension + 1))
    times = [.1, .35, 1.]

    def example(power, label, split=None):
        initial = 300 + power + profile
        row = dict(id=label, conditions={"power": power})
        if transient:
            q = power * (1 + profile)  # K/s, supplied on its own clock
            row.update(origin_time=0., times=times, map_times={"Q": [0., .5, 1.]},
                       maps=dict(T0=initial.tolist(), Q=[(q * (1 + t)).tolist() for t in (0., .5, 1.)]))
            temperature = np.stack([initial + q * (t + t*t/2) for t in times])
        else:
            temperature = initial
        if split is not None:
            row.update(split=split, truth={"T": temperature.tolist()})
        return row, temperature

    cases = [example(power, f"p{i}", split)[0] for i, (power, split) in enumerate(
        [(1., "train"), (1.5, "train"), (2.5, "train"), (3., "train"), (1.8, "val"), (2., "test")])]
    options = dict(width=12, epochs=50, lr=.015, every=10, batch_size=4)
    job = dict(grid={k: x.tolist() for k, x in axes.items()}, units={"power": "W"},
               targets={"T": "K"}, cases=cases, seed=11,
               models={"points": dict(kind="coordinate", **options), "grid": dict(kind="unet", **options)})
    if transient:
        job["units"].update(T0="K", Q="K/s")
        job["physics"] = [dict(name="start", expr="T-T0", region="initial", unit="K", weight=.1)]
        # Two varying map patterns. Compare a fixed-output decoder with a causal model.
        job["models"].update(compressed=dict(kind="mlp", input_rank=2, **options),
                             history=dict(kind="gru", **options))
    else:
        # Changing power shifts this entire field in just one direction.
        job["models"].update(kernel=dict(kind="rbf"), reduced=dict(kind="rbf", rank=1))
    probe, reference = example(2.2, "probe")
    later = dict(targets=job["targets"], cases=[dict(probe, truth={"T": reference.tolist()})],
                 provenance={"probe": dict(source="dimensions.py analytic field",
                                           used_for_training_or_tuning=False, derived_from_prediction=False)})
    observations = {"mean": dict(field="T", spatial="mean", unit="K")}
    if transient:
        observations["final_peak"] = dict(field="T", spatial="max", time="final", unit="K")
    for name, data in (("train", job), ("request", dict(cases=[probe])), ("reference", later),
                       ("measure", {"observations": observations})):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("dimension", type=int, choices=(1, 2, 3))
    parser.add_argument("--transient", action="store_true")
    args = parser.parse_args()
    make(args.directory, args.dimension, args.transient)
