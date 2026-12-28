"""Two 3D heaters above a plate. Generate inputs or solve issued requests independently."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np


X = np.linspace(-.5, .5, 5).tolist()
Y = [-.25, 0., .25]
LOADS = {"nominal": 2., "cooled": 2.5}
HEIGHTS = {"train": [.30, .45, .60, .75], "val": [.525], "test": [.375, .675]}
# Reverse the two one-second pulses within each split at fixed total energy.
POWERS = {"train": [3, 9, 15, 21], "val": [8, 16], "test": [6, 18]}
LIMIT, TARGET = 307., 302.
PROBLEM = dict(grid=dict(x=X, y=Y), surface=dict(origin=[0, 0, 0], basis=[[1, 0, 0], [0, 1, 0]]),
               geometry_units={"eta": "1"}, units={"h": "W/(m² K)"}, targets={"T": "K"},
               drives={"P": "rf", "Q": "bias"})


def assembly(height, material, port):
    def heater(x, z, coating, name):
        return dict(shape="box", center=[x, 0, z], size=[.16, .14, .10],
                    material=coating, terminal=name)

    return dict(
        parts={"left": heater(-.25, height, material, port),
               "right": heater(.25, .55, "dark", "Q" if port == "P" else "P")},
        bounds=[-.5, -.5, 0, .5, .5, 1], min_gap=.02,
        materials={"dark": {"eta": .9}, "pale": {"eta": .5}}, terminals={"P": 0, "Q": 0})


def case(name, geometry, power, cooling):
    def signal(a, b):
        return dict(unit="W", time=[0, 1, 2], value=[a, b, 0])

    return dict(id=name, geometry=geometry, conditions={"h": cooling},
                times=[1, 2], signals={"rf": signal(power, 24-power), "bias": signal(10, 10)})


def reference(row):
    """Point radiators, normal incidence on a parallel plane, local heat capacity 2 J/(m² K)."""
    g = row["geometry"]
    left = g["parts"]["left"]
    power = row["signals"]["rf"]["value"][0]
    h = row["conditions"]["h"]
    expected = assembly(left["center"][2], left["material"], left["terminal"])
    if (row != case(row["id"], expected, power, h) or h <= 0 or not 0 <= power <= 24
            or left["terminal"] not in ("P", "Q") or not .05 <= left["center"][2] <= .95):
        raise ValueError("request outside the reference problem")
    x, y = np.meshgrid(X, Y)
    excess = np.zeros_like(x)
    result = []
    for interval in range(2):
        flux = np.zeros_like(x)
        for lamp in g["parts"].values():
            a, b, z = lamp["center"]
            radius2 = (x-a)**2 + (y-b)**2 + z*z
            drive = "rf" if lamp["terminal"] == "P" else "bias"
            watts = row["signals"][drive]["value"][interval]
            flux += g["materials"][lamp["material"]]["eta"] * watts * z*z / (np.pi * radius2**2)
        decay = np.exp(-h / 2)
        excess = decay * excess + (1-decay) * flux / h
        result.append((300 + excess).tolist())
    return {"T": result}


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False)


def generate(folder, unknown):
    folder.mkdir(parents=True, exist_ok=True)
    hold = [k + "_family" for k in ("structure", "wave") if unknown in (k, "both")]
    rows = []
    for split in ("train", "val", "test"):
        heights = HEIGHTS[split if "structure_family" in hold else "train"]
        powers = POWERS[split if "wave_family" in hold else "train"]
        structures = {f"{z}-{m}-{port}": dict(geometry=assembly(z, m, port))
                      for z, m, port in product(heights, ["dark", "pale"], ["P", "Q"])}
        for obj, power, h in product(structures.values(), powers, LOADS.values()):
            row = case(str(len(rows)), obj["geometry"], power, h)
            height = row["geometry"]["parts"]["left"]["center"][2]
            rows.append(dict(row, split=split, structure_family=str(height), wave_family=str(power),
                             truth=reference(row)))

    limits = dict(min=0, max=24, max_energy=24, initial=0, min_hold=1)
    common = ["h", "geom_sdf", "geom_near_eta"]
    memory = ["rf.memory_1s", "bias.memory_1s"]
    window = ["rf.mean_1s", "bias.mean_1s"]
    ports = ["geom_port_P", "geom_port_Q"]
    net = dict(kind="mlp", width=48, epochs=100, every=10, batch_size=16, lr=.003)
    task = dict(**PROBLEM,
                signal_options=dict(channels=dict(rf=limits, bias=limits), relaxations=[1], windows=[1]),
                models=dict(reduced=dict(net, features=common + memory),
                            wired=dict(net, features=common + memory + ports),
                            window=dict(net, features=common + window + ports)),
                seed=51, holdout=hold, cases=rows)
    write(folder / "train.json", task)

    # Use only the held-out combination grid. Each design sees both loads.
    base = next(iter(structures.values()))["geometry"]
    loads = [case(k, base, powers[0], h) for k, h in LOADS.items()]
    write(folder / "request.json", dict(cases=loads))
    invalid = assembly(.4, "dark", "P")
    invalid["parts"]["left"]["center"] = [.25, 0, .55]
    structures["collision"] = dict(geometry=invalid)
    write(folder / "search.json", dict(
        cases=loads, assemblies=structures,
        variables={"signals.rf.value": [[p, 24-p, 0] for p in powers]},
        objectives=[dict(field="T", spatial="mean", time="final", goal="target", target=TARGET, unit="K")],
        constraints=[dict(field="T", spatial="max", upper=LIMIT, unit="K")]))


def solve(folder, design, screen=False):
    from _heat_reference import reference_inputs

    requests, origins = reference_inputs(
        folder, design, PROBLEM, "heaters.py parallel-plane heat balance v1", screen
    )
    rows = [dict(row, truth=reference(row)) for row in requests]
    write(folder / ("screen.json" if screen else "truths.json"),
          dict(surface=PROBLEM["surface"], targets=PROBLEM["targets"], cases=rows, provenance=origins))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--unknown", choices=("structure", "wave", "both"), default="both")
    parser.add_argument("--confirm", type=Path, metavar="DESIGN")
    parser.add_argument("--screen", action="store_true", help="recalculate up to four designs")
    args = parser.parse_args()
    if args.screen and not args.confirm:
        parser.error("--screen requires --confirm")
    if args.confirm:
        solve(args.folder, args.confirm, args.screen)
    else:
        generate(args.folder, args.unknown)
