"""Generate example problems and compare integrated transport with inventory changes."""

import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np


def balance(report, case, *, source, outward, stock=()):
    """Sum raw terms from measure on one fixed domain, in the caller's consistent units."""
    terms = {term["name"]: term for term in report["request"]["physics"]}
    values = report["physics"][case]
    if len(set(outward)) != len(outward):
        raise ValueError("count each outward flux only once")
    times = report.get("times", {}).get(case, [])
    interval = [times[0], times[-1]] if times else None
    window = terms[source].get("time", interval)
    if times:
        if len(stock) != 2 or window[0] >= window[1] or any(t not in times for t in window):
            raise ValueError("use start and end inventories at two sampled times")
        start, end = (terms[name] for name in stock)
        if any(start.get(k) != end.get(k) for k in ("expr", "unit", "coefficients")):
            raise ValueError("use the same inventory density at both times")
    elif stock or window is not None:
        raise ValueError("a steady balance only uses rates")

    def integral(name, span, regions):
        term, item = terms[name], values[name]
        region = term.get("region", "all")
        if region not in regions or "mask" in term or term.get("measure", report["measure"]) != report["measure"]:
            raise ValueError(f"{name}: use the same full domain or a full exterior face")
        if item["status"] != "evaluated" or item["relation"] != "eq":
            raise ValueError(f"{name}: need a signed integral of the raw quantity")
        if region in ("initial", "final"):
            actual = [times[0 if region == "initial" else -1]] * 2
        else:
            actual = term.get("time", interval)
        if actual != span:
            raise ValueError(f"{name}: expected time support {span}")
        return item["signed_integral"]

    faces = ("left", "right", "bottom", "top", "front", "back")
    flow = fsum(integral(name, window, faces) for name in outward)
    production = integral(source, window, ("all",))
    change = 0.
    if times:
        start = integral(stock[0], [window[0]] * 2, ("initial", "all"))
        end = integral(stock[1], [window[1]] * 2, ("final", "all"))
        change = end - start
    return dict(change=change, outward=flow, source=production, error=fsum([change, flow, -production]))


def layers():
    x = np.linspace(0, 1, 10)
    interface = dict(axis="x", position=.5, resistance="Rc")
    material = dict(unit="W/(m K)", source="two synthetic layers v1",
                    input="geom_k", range=[1, 5])
    problem = dict(
        grid={"x": x.tolist()}, targets={"T": "K"},
        units={"Th": "K", "Rc": "m2 K/W"}, geometry_units={"k": "W/(m K)"},
        save_inputs=["geom_k"], features=["Th", "Rc", "geom_k"],
        physics=[
            dict(name="hot", expr="T-Th", region="left", unit="K", scale=50, weight=.1),
            dict(name="cold", expr="T-300", region="right", unit="K", scale=50, weight=.1),
            dict(name="balance", expr="conduction(T,k)", coefficients={"k": material},
                 interface=interface, region="interior", unit="W/m3", scale=500, weight=.01),
        ])
    flux = dict(name="transfer", expr="face_flux(T,k)", region="interface",
                coefficients={"k": material}, interface=interface, unit="W/m2")

    def case(name, hot, k, rc):
        geometry = dict(materials={"a": {"k": k}, "b": {"k": 4}},
                        parts={m: dict(material=m, shape="box", center=[c], size=[.5])
                               for m, c in (("a", .25), ("b", .75))})
        row = dict(id=name, conditions={"Th": hot, "Rc": rc}, geometry=geometry)
        q = (hot - 300) / (.5/k + rc + .5/4)
        return row, {"T": np.where(x < .5, hot - q*x/k, 300 + q*(1-x)/4).tolist()}

    train = [(hot, k, rc) for hot in (350, 425) for k in (1, 3) for rc in (0, .25)]
    return problem, [flux], case, train, (375, 2, .08), (390, 2.5, .15), (400, 2, .125)


def wall():
    x = np.linspace(0, 2, 5)
    times = np.array([0., .2, .5, .8, 1.])
    # The other components vanish by construction. The only open flux is at x=2.
    speed = dict(argument="Tw", argument_unit="K", unit="m/s",
                 source="synthetic wall v1", table=[[300, .1], [400, .3]])
    source = "-decay*c"
    problem = dict(
        grid={"x": x.tolist(), "y": [0, 1, 3], "z": [0, .25, .5]},
        targets={"c": "mol/m3", "J": "mol/(m2 s)"},
        units={"Tw": "K", "decay": "1/s"},
        physics=[
            dict(name="initial", expr="c-2", region="initial", unit="mol/m3", weight=.1),
            dict(name="gas", expr=f"continuity(c,J,0,0,{source})", unit="mol/(m3 s)", weight=.02),
            dict(name="closed", expr="normal(J,0,0)", region="left", unit="mol/(m2 s)", weight=.1),
            dict(name="wall", expr="normal(J,0,0)-speed*c", region="right",
                 coefficients={"speed": speed}, unit="mol/(m2 s)", weight=.1),
        ])
    # Integrate raw quantities separately from the local equation. "closed"
    # already measures the actual outward flux on the left, including any leak.
    budget = [
        dict(name="stock_start", expr="c", region="initial", unit="mol/m3"),
        dict(name="stock_end", expr="c", region="final", unit="mol/m3"),
        dict(name="outflow", expr="normal(J,0,0)", region="right", unit="mol/(m2 s)"),
        dict(name="source", expr=source, unit="mol/(m3 s)"),
    ]

    def case(name, temperature, decay):
        row = dict(id=name, conditions={"Tw": temperature, "decay": decay}, times=times.tolist())
        k = .1 + .002 * (temperature - 300)
        concentration = 2 * np.exp(-(decay + k/2)*times)
        c = np.broadcast_to(concentration[:, None, None, None], (len(times), 3, 3, len(x)))
        return row, {"c": c.tolist(), "J": (k*c*x/2).tolist()}

    train = [(t, d) for t in (300, 350, 400) for d in (0, .1)]
    return problem, budget, case, train, (320, .02), (380, .06), (360, 0)


def joule():
    """A voltage drives a conducting bar with both ends held at 300 K."""
    x = np.linspace(0, 1, 13)
    sigma, kappa = 2., 2.
    heat = "sigma*dx(V)**2"
    material = dict(sigma=dict(value=sigma, unit="S/m", source="uniform bar v1"),
                    k=dict(value=kappa, unit="W/(m K)", source="uniform bar v1"))
    problem = dict(
        grid={"x": x.tolist()}, targets={"V": "V", "T": "K"}, units={"drive": "V"},
        physical_scales={"V": 4, "T": 2},
        models={"coupled": dict(kind="coordinate", width=24, epochs=300, every=10, lr=.01)},
        physics=[
            dict(name="potential", expr="laplace(V)", unit="V/m2", region="interior", scale=4, weight=1),
            dict(name="thermal", expr=f"conduction(T,k)-{heat}", coefficients=material,
                 unit="W/m3", region="interior", scale=32, weight=1),
            dict(name="ground", expr="V", unit="V", region="left", scale=4, weight=1),
            dict(name="drive_end", expr="V-drive", unit="V", region="right", scale=4, weight=1),
            *[dict(name=f"bath_{side}", expr="T-300", unit="K", region=side, scale=2, weight=1)
              for side in ("left", "right")],
        ])
    budget = [
        dict(name="heating", expr=heat, coefficients={"sigma": material["sigma"]}, unit="W/m3"),
        *[dict(name=f"out_{side}", expr="normal(-k*dx(T))", coefficients={"k": material["k"]},
               unit="W/m2", region=side) for side in ("left", "right")],
    ]

    def case(name, voltage, observed=("V", "T")):
        row = dict(id=name, conditions={"drive": voltage})
        exact = {"V": voltage*x, "T": 300 + sigma*voltage**2*x*(1-x)/(2*kappa)}
        return row, {k: exact[k].tolist() for k in observed}

    train = [(1, ()), (2, ("T",)), (3, ()), (4, ("T",))]
    return problem, budget, case, train, (1.5,), (3.5,), (2.5,)


def generate(folder, example):
    problem, diagnostics, case, train, val, test, probe = example()
    cases = []
    for split, params in [("train", train), ("val", [val]), ("test", [test])]:
        for args in params:
            row, truth = case(str(len(cases)), *args)
            cases.append(dict(row, split=split, truth=truth))
    task = dict(problem, cases=cases, seed=21)
    if "models" not in task:
        options = dict(kind="mlp", width=32, epochs=100, every=10, lr=.01)
        task["models"] = {"data": dict(options, physics_weights={}), "constrained": options}
    request, truth = case("new", *probe)
    origin = dict(source=f"{example.__name__} analytical solution v1",
                  derived_from_prediction=False, used_for_training_or_tuning=False)
    reference = dict(targets=problem["targets"], cases=[dict(request, truth=truth)], provenance={"new": origin})
    folder.mkdir(parents=True, exist_ok=True)
    for name, payload in (("train", task), ("request", {"cases": [request]}), ("reference", reference),
                          ("measure", {"physics": problem["physics"] + diagnostics})):
        with (folder / f"{name}.json").open("x", encoding="utf8") as f:
            json.dump(payload, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    examples = {"layers": layers, "wall": wall, "joule": joule}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("problem", choices=examples)
    args = parser.parse_args()
    generate(args.directory, examples[args.problem])
