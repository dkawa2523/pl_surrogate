"""Physical quantities checked against analytic fields or independent specifications."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pl_field import confirm, encode_geometry, encode_signals, fit, measure, search


class PhysicalCases(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)

    def write(self, name, data):
        path = self.base / name
        path.write_text(json.dumps(data))
        return path

    def test_surface_flux_gradient_and_balance(self):
        x = [0, 0.25, 1]
        y = [0, 1]
        t = [0, 0.5, 2]
        tt, yy, xx = np.meshgrid(t, y, x, indexing="ij")
        np.savez(self.base / "f.npz", phi=2 * xx + 3 * yy, jr=xx, jz=2 + tt, n=tt)
        self.write(
            "fields.json",
            dict(
                grid=dict(x=x, y=y),
                # Another target's domain does not restrict this subset of fields.
                targets={"phi": "V", "jr": "A/m2", "jz": "A/m2", "n": "C/m3", "T": "K"},
                masks={"T": "line"},
                units={"line": "1"},
                measure="axisymmetric",
                cases=[dict(id="sample", times=t, fields="f.npz", maps={"line": [[0, 1, 0]] * 2})],
            ),
        )
        cut = {"axis": "y", "at": 0.3}
        observations = dict(
            plane=dict(field="phi", spatial="profile", section=cut, time="final"),
            axis=dict(field="phi", spatial="profile", section=dict(axis="x", at=0), time="final"),
            field=dict(field="phi", spatial="mean", mask="line", derivative="-dx", time="mean"),
            charge=dict(
                field="jz", spatial="integral", section=dict(cut, normal=-1), time="integral"
            ),
            area=dict(
                field="jz", spatial="integral", section=dict(cut, span=[0, 0.5]), time="final"
            ),
        )
        request = dict(
            observations=observations,
            physics=[dict(name="balance", expr="continuity_rz(n,jr,jz,3)", unit="A/m3")],
        )
        report = measure(self.base, self.write("read.json", request), self.base / "measured")
        values = {k: v["values"][0]["value"] for k, v in report["cases"]["sample"].items()}
        np.testing.assert_allclose(values["plane"], [0.9, 1.4, 2.9])
        np.testing.assert_allclose(values["axis"], [0, 3])
        self.assertAlmostEqual(values["field"], -2.0)
        self.assertAlmostEqual(values["charge"], -6 * np.pi)
        self.assertAlmostEqual(values["area"], np.pi)
        self.assertLess(report["physics"]["sample"]["balance"]["max_abs"], 1e-10)

    def test_product_precedes_cut_and_respects_common_support(self):
        maps = dict(fluid=[[0, 0], [1, 1], [1, 1], [1, 1]],
                    moving=[[1, 1], [1, 1], [1, 1], [0, 0]])
        self.write("fields.json", dict(
            grid=dict(x=[0, 1], y=[0, 1, 2, 3]), targets={"c": "mol/m3", "v": "m/s"},
            masks={"c": "fluid", "v": "moving"}, units={"fluid": "1", "moving": "1"},
            cases=[dict(id=key, maps=maps, fields=dict(
                c=[[1, 3]] * 4, v=[[9, 9], [3, 1], [1, v], [9, 9]]))
                for key, v in [("full", 3), ("gap", None)]],
        ))
        rule = dict(field={"product": ["c", "v"]}, section=dict(axis="x", at=0.5))
        request = self.write("read.json", dict(observations=dict(
            profile=dict(rule, spatial="profile"), flux=dict(rule, spatial="integral"),
            slope=dict(rule, spatial="mean", derivative="dx"),
        )))
        cases = measure(self.base, request, self.base / "out")["cases"]
        full, gap = cases["full"], cases["gap"]
        # Interpolating each factor first would give [4, 4].
        self.assertEqual(full["profile"]["values"][0]["value"], [3, 5])
        self.assertEqual(full["flux"]["unit"], "((mol/m3)*(m/s))*m")
        self.assertEqual(full["flux"]["values"][0]["value"], 8)
        self.assertEqual(full["slope"]["values"][0]["value"], 4)
        self.assertEqual(gap["profile"]["values"][0]["value"], [3, None])
        self.assertFalse(gap["flux"]["complete"])
        self.assertEqual(gap["flux"]["values"], [])

    def test_trapezoid_near_large_coordinate_and_clock_offsets(self):
        times = [36000, 36000 + 1e-9]
        self.write("fields.json", dict(
            grid=dict(x=[1, 1 + 2e-12], y=[0, 1]), targets={"V": "V"},
            cases=[dict(id="a", times=times, fields={"V": [[[0, 1]] * 2, [[1, 2]] * 2]})],
        ))
        rule = dict(field="V", spatial="mean", time="mean")
        request = self.write("read.json", dict(observations=dict(
            bulk=rule, cut=dict(rule, section=dict(axis="y", at=0.5)),
        )))
        report = measure(self.base, request, self.base / "out")
        for item in report["cases"]["a"].values():
            self.assertAlmostEqual(item["values"][0]["value"], 1.0)

    def test_cell_centered_cylinder(self):
        grid = dict(x=[0.25, 0.75], y=[0.5, 1.5], x_edges=[0, 0.5, 1], y_edges=[0, 1, 2])
        external = dict(
            grid=grid, targets={"j": "A/m2"}, measure="axisymmetric",
            cases=[dict(id="one", fields={"j": [[1, 1], [1, 1]]})],
        )
        self.write("fields.json", external)
        request = self.write("cut.json", dict(
            observations=dict(disk=dict(field="j", section=dict(axis="y", at=1), spatial="integral")),
            physics=[dict(name="bulk", expr="j", unit="A/m2")],
        ))
        result = measure(self.base, request, self.base / "out")
        self.assertAlmostEqual(result["cases"]["one"]["disk"]["values"][0]["value"], np.pi)
        self.assertAlmostEqual(result["physics"]["one"]["bulk"]["signed_integral"], 2 * np.pi)
        grid["x_edges"][0] = 0.1
        self.write("fields.json", external)
        with self.assertRaisesRegex(ValueError, "x_edges"):
            measure(self.base, request, self.base / "invalid")

    def test_role_contacts_and_response_at_equal_time_constants(self):
        def disk(x, role):
            return dict(shape="circle", role=role, center=[x, 1], radius=0.5)

        assembly = dict(
            parts={"a": disk(1, "wall"), "b": disk(2, "source")},
            links=[dict(a="a", b="b", couplings=dict(thermal=2, electric=0))],
        )
        fields = encode_geometry(assembly, [1, 1.5, 2], [0, 1])
        self.assertAlmostEqual(fields["geom_sdf_wall"][1, 2], 0.5)
        self.assertAlmostEqual(fields["geom_link_thermal"][1, 1], 2)
        self.assertFalse(fields["geom_link_electric"].any())
        signals = dict(cmd=dict(time=[0, 1, 2], value=[1, 0, 0], unit="W"))
        options = dict(channels=dict(cmd=dict(tau=1, initial=0)), relaxations=[1])

        def response(t):
            return 1 - (1 + t) * np.exp(-t)

        result = encode_signals(signals, [0, 2], options)
        self.assertAlmostEqual(result["cmd.memory_1s"][1], response(2) - response(1))

    def test_portable_assemblies_and_incomplete_evidence(self):
        import torch

        torch.set_num_threads(1)

        def shape(x):
            return dict(parts=dict(wall=dict(shape="box", center=[x, 1], size=[0.5, 0.5])))

        rows = []
        for i, part in enumerate(["train", "train", "val"]):
            np.savez(self.base / f"{i}.npz", k=np.full((3, 3), i), inside=np.ones((3, 3)))
            rows.append(
                dict(
                    id=str(i),
                    split=part,
                    maps=f"{i}.npz",
                    geometry=shape(i),
                    truth={"T": np.full((3, 3), 300 + i).tolist()},
                )
            )
        run = self.base / "run"
        fit(
            self.write(
                "fit.json",
                dict(
                    grid={"x": [0, 1, 2], "y": [0, 1, 2]},
                    targets={"T": "K"},
                    units={"k": "1", "inside": "1"},
                    masks={"T": "inside"},
                    models={"m": dict(kind="mlp", epochs=2)},
                    cases=rows,
                ),
            ),
            run,
        )
        plan = dict(
            cases=[dict(id=k, geometry=shape(0), maps="0.npz") for k in ["light", "heavy"]],
            assemblies={"changed": dict(geometry=shape(1))},
            objectives=[dict(field="T", unit="K", spatial="mean", goal="min")],
            constraints=[dict(field="T", unit="K", spatial="max", upper=306)],
        )
        with self.assertRaisesRegex(ValueError, "fixed_maps"):
            search(run, self.write("search.json", plan), self.base / "bad")
        plan["assemblies"]["changed"]["maps"] = dict(light="1.npz", heavy="0.npz")
        search(run, self.write("search.json", plan), self.base / "search")
        folder = (self.base / "search").rename(self.base / "moved")
        for f in self.base.glob("*.npz"):
            f.unlink()
        run.rename(self.base / "unavailable")
        stricter = {
            "objectives": plan["objectives"],
            "constraints": [dict(plan["constraints"][0], upper=1)],
        }
        revised = measure(
            folder, self.write("request.json", dict(criteria=stricter)), self.base / "revised"
        )
        self.assertEqual(revised["design"]["counts"], {"infeasible": 1})
        refs = json.loads((folder / "requests.json").read_text())
        for row in refs["cases"]:
            row["truth"] = {"T": np.full((3, 3), 301.).tolist()}
        refs["criteria"] = stricter
        strict = folder / "strict.json"
        strict.write_text(json.dumps(refs))
        checked = confirm(folder, strict, self.base / "strict")
        self.assertEqual(checked["counts"], {"infeasible": 1})
        self.assertEqual(checked["predicted_best"], revised["design"]["best"])
        self.assertEqual(checked["false_accepts"], [])
        request = json.loads((folder / "requests.json").read_text())["cases"][0]
        request["geometry"] = shape(1.0)
        # Only one of two required loads has been measured and its center is missing.
        request["truth"] = {"T": [[307, 300, 300], [300, None, 300], [300, 300, 300]]}
        for i, expected in enumerate(["infeasible", "unconfirmed"]):
            labels = folder / "labels.json"
            labels.write_text(json.dumps(dict(cases=[request])))
            result = confirm(folder, labels, self.base / f"verify{i}")
            self.assertEqual(result["counts"], {expected: 1})
            self.assertEqual(result["incomplete"], 1)
            self.assertEqual(result["physical_comparison"]["comparable"], int(expected == "infeasible"))
            self.assertIsNone(result["best"])
            self.assertIsNone(result["candidates"][0]["score"])
            request["truth"]["T"][0][0] = 300
        saved = folder / "summary.json"
        saved.write_text(json.dumps(dict(json.loads(saved.read_text()), model_digest="other")))
        with self.assertRaisesRegex(ValueError, "model_digest"):
            confirm(folder, labels, self.base / "mixed")

    def test_repeated_zero_drive_and_partial_limits(self):
        # Reversing a terminal with no drive changes the sign of zero only.
        row = dict(
            id="idle", times=[0, 1, 2],
            signals={"rf": dict(time=[0, 2], value=[0, 0], unit="W")},
            geometry=dict(
                terminals={"P": 0},
                parts={"a": dict(shape="circle", center=[0, 0], radius=1, terminal="P", gain=1)},
            ),
        )
        active = dict(row, id="active", signals={"rf": dict(time=[0, 2], value=[0, 1], unit="W")})
        task = dict(
            grid=dict(x=[0, 1], y=[0, 1]), targets={"T": "K"},
            drives={"P": "rf"}, features=["drive_P"],
            models={"m": dict(kind="mlp", epochs=1)},
            cases=[
                dict(active, split="train", truth={"T": np.ones((3, 2, 2)).tolist()}),
                dict(row, split="val", truth={"T": np.zeros((3, 2, 2)).tolist()}),
            ],
        )
        run, folder = self.base / "run", self.base / "search"
        fit(self.write("train.json", task), run)
        plan = dict(
            cases=[row], variables={"geometry.parts.a.gain": [1, 1, -1]},
            objectives=[dict(field="T", unit="K", spatial="max", goal="min")],
            constraints=[
                dict(field="T", unit="1", spatial="cv", upper=0.5),
                dict(field="T", unit="K", spatial="max", time="mean", upper=2),
            ],
        )
        result = search(run, self.write("search.json", plan), folder)
        self.assertIsNone(result["best"])
        self.assertTrue(all(not c["identifiable"] for c in result["candidates"]))
        ref = json.loads((folder / "requests.json").read_text())["cases"][0]
        ref["truth"] = {"T": [[[0, 4], [0, 4]], [[0, 0], [0, 0]], [[5, None], [5, 3]]]}
        check = confirm(folder, self.write("ref.json", {"cases": [ref]}), self.base / "check")
        candidate = check["candidates"][0]
        self.assertFalse(candidate["identifiable"])
        self.assertEqual(candidate["predicted_feasibility"], "feasible")
        self.assertEqual(check["comparable"], 0)
        self.assertEqual(
            check["physical_comparison"], dict(comparable=1, false_accepts=[candidate["id"]], missed=[])
        )
        self.assertEqual(candidate["confirmation"], "partial")
        self.assertEqual(candidate["status"], "infeasible")
        self.assertEqual(candidate["margins"], {"constraints.0": -0.5, "constraints.1": -0.25})

    def test_tied_scores_still_select_a_nondominated_design(self):
        # Three sections trade off within the score tolerance. The first
        # design loses to the second on the left without gaining elsewhere.
        rows = [dict(id=str(i), conditions={"power": i}) for i in range(4)]
        task = dict(
            grid=dict(x=[0, 1, 2], y=[0, 1]), units={"power": "W"}, targets={"V": "V"},
            models={"m": dict(kind="mlp", epochs=1, width=4)},
            cases=[dict(row, split="val" if i == 1 else "train", truth={"V": [[i]*3]*2})
                   for i, row in enumerate(rows)],
        )
        plan = dict(
            cases=rows[:1], variables={"conditions.power": [0, 1, 2, 3]},
            objectives=[dict(field="V", unit="V", spatial="max", section=dict(axis="x", at=i),
                             goal="min", scale=1) for i in range(3)],
        )
        run, folder = self.base / "run", self.base / "search"
        fit(self.write("train.json", task), run)
        search(run, self.write("plan.json", plan), folder)
        requests = json.loads((folder / "requests.json").read_text())["cases"]
        for row, offsets in zip(requests, [(2, 1, 2), (0, 1, 2), (2, 0, 1), (1, 2, 0)]):
            row["truth"] = {"V": [[1 + 0.75e-12 * k for k in offsets]] * 2}
        result = confirm(folder, self.write("ref.json", dict(cases=requests)), self.base / "ref")
        self.assertEqual(result["front"], ["d000001", "d000002", "d000003"])
        self.assertEqual(result["best"], "d000001")
