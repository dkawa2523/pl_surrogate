"""Parallel plates, Cartesian sampling. Exact references in independent NPZs."""

import json
import sys
from pathlib import Path

import numpy as np


def make(directory):
    directory = Path(directory)
    directory.mkdir(parents=True)
    x = np.linspace(0, 0.01, 9)
    y = np.linspace(0, 0.006, 5)
    cases = []
    for n, v in enumerate([1, 3, 5, 7, 9, 2, 6, 4, 8]):
        phi = np.tile(v * x / x[-1], (len(y), 1))
        np.savez(directory / f"case{n}.npz", phi=phi)
        cases.append(
            dict(
                id=f"c{n}",
                split="train" if n < 5 else "val" if n < 7 else "test",
                conditions={"voltage": v},
                truth=f"case{n}.npz",
            )
        )
    problem = dict(
        grid={"x": x.tolist(), "y": y.tolist()},
        targets={"phi": "V"},
        units={"voltage": "V"},
        cases=cases,
        seed=13,
    )
    interior = dict(name="interior", expr="laplace(phi)", region="interior", unit="V/m2")
    electrodes = [
        dict(name="ground", expr="phi", region="left", unit="V", weight=0.1),
        dict(name="electrode", expr="phi-voltage", region="right", unit="V", weight=0.1),
    ]
    terms = [dict(interior, weight=0.001, scale=1e5, loss="huber"), *electrodes]

    def write(name, payload):
        (directory / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")

    write(
        "train.json",
        dict(
            problem,
            physics=terms,
            models={
                "pod": {"kind": "pod", "rank": 1, "epochs": 100, "lr": 0.01},
                "dense": {"kind": "mlp", "epochs": 100, "lr": 0.01},
                "operator": {"kind": "fno", "epochs": 35, "width": 8, "modes": 3},
            },
        ),
    )
    write(
        "pinn.json",
        dict(
            problem,
            physics=[dict(term, method="autograd") for term in terms],
            models={"smooth": {"kind": "coordinate", "epochs": 60}},
        ),
    )
    # No training solutions. Close the sides with symmetry conditions and
    # retain independent validation fields to choose the checkpoint.
    voltage = 9.0
    field = voltage / x[-1]
    boundary = dict(
        problem,
        cases=[{k: v for k, v in row.items() if k != "truth" or row["split"] != "train"}
               for row in cases],
        physical_scales={"phi": voltage},
        physics=[
            dict(interior, scale=field / x[-1], weight=1),
            *[dict(term, scale=voltage, weight=1) for term in electrodes],
            *[dict(name=side, expr="dy(phi)", region=side, unit="V/m", scale=field, weight=1)
              for side in ("top", "bottom")],
        ],
        models={"smooth": dict(kind="coordinate", width=24, epochs=180, every=10, lr=0.005)},
    )
    write("boundary.json", boundary)
    write("train_only.json", dict(boundary, train_only=True,
                                  cases=[r for r in boundary["cases"] if r["split"] == "train"]))
    # Compare the same supervised fit with and without the boundary-only initialization.
    supervised = dict(kind="coordinate", width=24, epochs=60, lr=0.005)
    prior = {"run": "prior", "model": "smooth"}
    write("transfer.json", dict(problem, models={
        "fresh": supervised,
        "warm": dict(supervised, initialize_from=prior),
        "mapped": dict(supervised, initialize_from=dict(prior, preserve_mapping=True)),
    }))
    new = dict(id="new", conditions={"voltage": 4.5})
    write("explore.json", dict(
        cases=[new], variables={"conditions.voltage": [2.5, 4.5, 6.5]}, physics=[],
        objectives=[dict(field="phi", unit="V", spatial="mean", goal="max")],
        constraints=[dict(field="phi", unit="V", spatial="max", upper=6)],
    ))
    write("request.json", {"cases": [new, dict(id="extrapolation", conditions={"voltage": 12})]})
    write(
        "reference.json",
        {
            "targets": problem["targets"],
            "cases": [dict(new, truth={"phi": np.tile(4.5 * x / x[-1], (len(y), 1)).tolist()})],
            "provenance": {
                new["id"]: dict(source="capacitor.py: analytic V*x/L v1",
                                derived_from_prediction=False, used_for_training_or_tuning=False)
            },
        },
    )


if __name__ == "__main__":
    make(sys.argv[1])
