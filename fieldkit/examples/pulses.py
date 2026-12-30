"""Known short pulses driving a relaxing 1D field. Times in s, positions in m."""

import argparse
import json
from pathlib import Path

import numpy as np


def make(folder):
    folder.mkdir(parents=True)
    x = np.linspace(0, 1, 5)
    t = np.linspace(0, 1, 9)
    width = 1 / 32

    def pulse(label, watts, start):
        signal = {"time": [0., start, start + width, 1.], "value": [0., watts, 0., 0.]}
        return dict(id=label, origin_time=0., times=t.tolist(), signals={"P": signal})

    def teacher(row):
        drive = row["signals"]["P"]
        _, start, stop, _ = drive["time"]
        # dh/dt = (P-h)/0.37, h(0) = 0 W. Local gain (1+x) K/W.
        h = drive["value"][1] * (-np.expm1(-np.clip(t - start, 0, stop - start) / .37))
        h *= np.exp(-np.maximum(t - stop, 0) / .37)
        return {"T": (300 + h[:, None] * (1 + x)).tolist()}

    starts = {"early": 9 / 64, "late": 13 / 64}
    cases = []
    for i, watts in enumerate([.3, .5, .7, .9, 1.1, 1.3, 1.5, 1.7, 1.9, .45, 1.275]):
        split = "test" if i >= 9 else "val" if i % 3 == 0 else "train"
        for name, start in starts.items():
            row = pulse(f"{name}-{i}", watts, start)
            cases.append(dict(row, group=f"power-{i}", split=split, truth=teacher(row)))

    common = dict(kind="vector", width=10, epochs=60, every=10, batch_size=12, lr=.02)
    models = {
        "energy": dict(common, features=["P.value", "P.integral"]),
        "memory": dict(common, features=["P.value", "P.memory_0.2s", "P.memory_0.6s"]),
    }
    signals = dict(channels={"P": dict(unit="W", initial=0)}, integral=True, relaxations=[.2, .6])
    train = dict(grid={"x": x.tolist()}, targets={"T": "K"}, models=models, cases=cases,
                 signal_options=signals, seed=41)
    request = {"cases": [pulse(k, 1., start) for k, start in starts.items()]}
    final = dict(field="T", unit="K", time="final", spatial="mean", points=[[1.]], weights=[1.])
    for name, obj in (("train", train), ("request", request), ("measure", {"observations": {"end": final}})):
        (folder / f"{name}.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make(parser.parse_args().directory)
