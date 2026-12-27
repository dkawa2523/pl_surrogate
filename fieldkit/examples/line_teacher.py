"""Train from a line scan only. Temperature away from the scan is unverified."""

import json
import sys
from pathlib import Path


def make(directory):
    folder = Path(directory)
    folder.mkdir(parents=True)
    u = [0, .25, 1]
    scan = dict(field="T", spatial="profile", unit="K",
                section=dict(origin=[0, .5], basis=[[1, 0]], u=u))

    def reference(power):
        # T(x, y) = 3 + power/2 + 2x + y [K] observed at y = 0.5 m.
        return {"scan": [3.5 + power / 2 + 2 * x for x in u]}

    cases = [
        dict(id=f"c{i}", conditions={"power": power}, split=split, truth=reference(power))
        for i, (power, split) in enumerate([
            (1, "train"), (2, "train"), (4, "train"), (3, "val"), (1.25, "val"), (2.5, "test")
        ])
    ]
    common = dict(width=8, epochs=80, lr=.03)
    problem = dict(
        grid={"x": [0, .5, 1], "y": [0, .3, .7, 1]},
        units={"power": "W"}, targets={"T": "K"}, physical_scales={"T": 5},
        teachers={"scan": scan}, cases=cases, seed=13,
        selection=dict(scales={"scan": 1}, max_rmse={"scan": .5}),
        models={
            "direct_field": dict(kind="vector", **common),
            "coordinate": dict(kind="coordinate", **common),
            "log_field": dict(kind="coordinate", log_targets=["T"], **common),
        },
    )
    new = dict(id="probe", conditions={"power": 1.5})
    later = dict(
        targets=problem["targets"],
        cases=[dict(new, truth=reference(1.5))],
        provenance={"probe": dict(source="line_teacher.py analytic scan at y=0.5 m",
                                  derived_from_prediction=False, used_for_training_or_tuning=False)},
    )
    for name, obj in (
        ("train", problem), ("request", {"cases": [new]}),
        ("reference", later), ("measure", {"observations": {"scan": scan}}),
    ):
        (folder / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    make(sys.argv[1])
