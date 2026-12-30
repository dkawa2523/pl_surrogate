"""Create a periodic 1D field example with two orders of the same two heater pulses."""

import argparse
import json
from pathlib import Path

import numpy as np


def make(folder):
    folder.mkdir(parents=True)
    x = np.arange(12)
    times = list(range(17))

    def case(label, start, first, second, power, split=None):
        initial = 1 + .5 * np.cos((x - start) * np.pi / 6)
        drive = np.zeros((len(times), len(x)))
        drive[2:5, first] = drive[10:13, second] = power
        row = dict(id=label, origin_time=0, times=times,
                   maps=dict(T0=initial.tolist(), P=drive.tolist()))
        if split:
            # Temperature rise [K] on a ring. One second per step, input gain 0.1 K/W.
            fields = [initial]
            for p in drive[:-1]:
                u = fields[-1]
                fields.append(.54 * u + .18 * (np.roll(u, 1) + np.roll(u, -1)) + .1 * p)
            row.update(split=split, truth=dict(T=np.stack(fields).tolist()))
        return row

    rng = np.random.default_rng(7)
    rows = [case(f"r{i}", rng.uniform(0, 12), *rng.choice(12, 2, replace=False),
                 rng.uniform(2, 8), part)
            for i, part in enumerate(["train"] * 12 + ["val"] * 4 + ["test"] * 2)]
    common = dict(features=["T0", "P"], width=12, epochs=100, every=10, batch_size=6, lr=.006)
    models = dict(local=dict(kind="conv_rnn", **common),
                  ring=dict(kind="periodic_step", initial_features=["T0"], **common))
    grid = dict(x=(x + .5).tolist(), x_edges=list(range(13)))
    train = dict(grid=grid, units=dict(T0="K", P="W"), targets=dict(T="K"),
                 cases=rows, models=models, seed=71)
    request = dict(cases=[case("ab", 3, 1, 8, 6), case("ba", 3, 8, 1, 6)])
    peak = dict(field="T", unit="K", spatial="max", time="final")
    for name, data in (("train", train), ("request", request), ("measure", dict(observations=dict(peak=peak)))):
        (folder / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make(parser.parse_args().directory)
