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
                targets={"phi": "V", "jr": "A/m2", "jz": "A/m2", "n": "C/m3"},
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
            self.assertIsNone(result["best"])
            self.assertIsNone(result["candidates"][0]["score"])
            request["truth"]["T"][0][0] = 300
