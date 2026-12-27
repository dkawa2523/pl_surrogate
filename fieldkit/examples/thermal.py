"""Generate a two-body thermal experiment or independently verify a search."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

TIMES = np.linspace(0, 2, 9).tolist()
X = [0.125, 0.375, 0.625, 0.875]
Y = [0.25, 0.75]
LIMIT = 306.5
TARGET = 305.0
PROBLEM = {
    "grid": {
        "x": X, "y": Y,
        "x_edges": [0, 0.25, 0.5, 0.75, 1],
        "y_edges": [0, 0.5, 1],
    },
    "targets": {"T": "K"},
    "units": {"h": "W/K"},
    "geometry_units": {"C": "J/K", "link": "W/K", "drive": "W"},
    "drives": {"P": "rf", "Q": "bias"},
}


def case(name, material, contact, h, rf, bias):
    return {
        "id": name,
        "conditions": {"h": h},
        "geometry": {
            "materials": {"light": {"C": 1.0}, "heavy": {"C": 2.0}},
            "parts": {
                "a": {
                    "shape": "box",
                    "size": [0.5, 1.0],
                    "center": [0.25, 0.5],
                    "material": material,
                    "terminal": "P",
                },
                "b": {
                    "shape": "box",
                    "size": [0.5, 1.0],
                    "center": [0.75, 0.5],
                    "material": "heavy",
                    "terminal": "Q",
                },
            },
            "links": [{"a": "a", "b": "b", "weight": contact, "max_gap": 0}],
            "terminals": {"P": 0, "Q": 0},
        },
        "signals": {
            "rf": {"time": [0, 1, 2], "value": [rf, 0, 0], "unit": "W"},
            "bias": {"time": [0, 1, 2], "value": [0, bias, 0], "unit": "W"},
        },
        "times": TIMES,
    }


def interval(generator, equilibrium, start, times):
    """Temperatures above ambient and the continuous peak over one second."""
    amplitude = start - equilibrium

    def temperature(s):
        return equilibrium + expm(s * generator) @ amplitude

    # A node's slope is a sum of two real decaying exponentials. Unless
    # identically zero, it has at most one interior zero.
    values = [temperature(t) for t in times]
    peak = max(start.max(), values[-1].max())
    for node in (0, 1):

        def slope(s, i=node):
            return generator[i] @ (temperature(s) - equilibrium)

        if slope(0.0) * slope(1.0) < 0:
            peak = max(peak, temperature(brentq(slope, 0.0, 1.0))[node])
    return values, peak


def reference(row):
    """Solve both linear ODEs exactly on each interval, independently of the surrogate."""
    geometry = row["geometry"]
    material = geometry["parts"]["a"]["material"]
    g = geometry["links"][0]["weight"]
    h = row["conditions"]["h"]
    rf = row["signals"]["rf"]["value"][0]
    bias = row["signals"]["bias"]["value"][1]
    # Do not attach a reference to a different geometry or command schedule.
    expected = case(row["id"], material, g, h, rf, bias)
    if geometry["links"][0]["a"] == "b":
        expected["geometry"]["links"][0].update(a="b", b="a")
    if row != expected or g < 0 or h <= 0:
        raise ValueError("outside the two-body reference problem")
    capacity = np.array([geometry["materials"][material]["C"], 2.0])
    conductance = np.array([[g + h, -g], [-g, g + h]])
    generator = -conductance / capacity[:, None]
    samples = [np.zeros(2)]
    peak = 0.0
    for step, power in enumerate(([rf, 0], [0, bias])):
        equilibrium = np.linalg.solve(conductance, power)
        times = [t - step for t in TIMES if step < t <= step + 1]
        values, interval_peak = interval(generator, equilibrium, samples[-1], times)
        samples.extend(values)
        peak = max(peak, interval_peak)

    temperatures = np.asarray(samples) + 300
    field = np.where(np.asarray(X) < 0.5, temperatures[:, :1], temperatures[:, 1:])
    return {"T": np.repeat(field[:, None, :], len(Y), axis=1).tolist()}, float(300 + peak)


def save(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def generate(folder):
    folder.mkdir(exist_ok=True, parents=True)
    # Vary one component at a time under the same commands and cooling.
    powers = {
        "train": [(0, 0), (0, 18), (18, 0), (18, 18), (6, 6), (13.5, 13.5)],
        "val": [(12, 12)],
        "test": [(11.5, 15.25)],
    }
    rows = []
    for material, contact, h in product(["light", "heavy"], [0, 1], [1, 1.3]):
        for split, pairs in powers.items():
            for rf, bias in pairs:
                row = case(f"heat-{len(rows)}", material, contact, h, rf, bias)
                truth, _ = reference(row)
                rows.append(dict(row, split=split, group=f"{rf:g}/{bias:g}", truth=truth))
    limits = {"min": 0, "max": 18, "min_hold": 1, "max_energy": 18, "initial": 0}
    save(
        folder / "train.json",
        {
            **PROBLEM,
            "signal_options": {
                "channels": {"rf": limits, "bias": limits},
                "relaxations": [0.5, 2],
            },
            # Fixed wiring. The two histories are continuous at command changes.
            "features": [
                "h", "geom_C", "geom_link",
                "rf.memory_0.5s", "rf.memory_2s",
                "bias.memory_0.5s", "bias.memory_2s",
            ],
            "physics": [
                {
                    "name": "initial",
                    "expr": "T-300",
                    "region": "initial",
                    "unit": "K",
                    "scale": 2,
                    "weight": 0.1,
                    "loss": "huber",
                }
            ],
            "models": {
                "pod": {
                    "kind": "pod", "weighted": True, "width": 48,
                    "epochs": 320, "batch_size": 3, "every": 10, "lr": 0.004, "schedule": "cosine",
                }
            },
            "selection": {
                "max_residual": {"initial": 0.1},
                "observations": {
                    "end": {"field": "T", "unit": "K", "spatial": "mean", "time": "final", "max_abs": 0.15},
                    "peak": {"field": "T", "unit": "K", "spatial": "max", "max_abs": 0.25},
                },
            },
            "seed": 42,
            "cases": rows,
        },
    )

    def loads(bias):
        return [case(name, "light", 0, h, 10, bias) for name, h in (("nominal", 1), ("cooled", 1.3))]

    save(folder / "request.json", {"cases": loads(10)})
    save(
        folder / "search.json",
        {
            "cases": loads(8),  # Include the base in the 36 designs for independent deltas.
            "variables": {
                "geometry.parts.a.material": ["light", "heavy"],
                "geometry.links.0.weight": [0, 1],
                "signals.rf.value.0": [6, 10, 14],
                "signals.bias.value.1": [8, 13, 16],
            },
            "objectives": [
                {
                    "field": "T",
                    "unit": "K",
                    "spatial": "mean",
                    "time": "final",
                    "goal": "target",
                    "target": TARGET,
                }
            ],
            "constraints": [{"field": "T", "unit": "K", "spatial": "max", "upper": LIMIT}],
        },
    )


def confirm(folder, search, screen=False):
    from _heat_reference import reference_inputs

    requests, origins = reference_inputs(
        folder, search, PROBLEM, "thermal.py: two-body matrix exponential v1", screen
    )
    results = []
    for row in requests:
        truth, peak = reference(row)
        results.append({**row, "truth": truth})
        print(
            f"{row['id']}  mean(t=2)={np.mean(truth['T'][-1]):.6f} K  "
            f"continuous peak={peak:.6f} K  margin={LIMIT - peak:+.6f} K"
        )
    save(folder / ("screen.json" if screen else "truths.json"),
         dict(targets=PROBLEM["targets"], cases=results, provenance=origins))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--confirm", type=Path, metavar="SEARCH_DIR")
    parser.add_argument("--screen", action="store_true", help="recalculate up to four designs")
    args = parser.parse_args()
    if args.screen and not args.confirm:
        parser.error("--screen requires --confirm")
    if args.confirm:
        confirm(args.data_dir, args.confirm, args.screen)
    else:
        generate(args.data_dir)
