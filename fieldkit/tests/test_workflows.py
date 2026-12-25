"""Public operations: a case is an entire trajectory, never a row of pixels."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pl_field import Predictor, audit, confirm, fit, measure, run_prediction, score, search


class PublicWorkflow(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.job = {
            "grid": {"x": [0.0, 0.1, 0.2], "y": [0.0, 0.1, 0.2]},
            "targets": {"T": "K"},
            "models": {"m": {"kind": "unet", "width": 4, "epochs": 2}},
        }

    def write(self, name, value):
        p = self.root / name
        p.write_text(json.dumps(value), encoding="utf8")
        return p

    def test_map_only_holdout_and_pairing(self):
        rows = []
        for i, part in enumerate(["train", "train", "val", "test"]):
            a = np.arange(9).reshape(3, 3) + i
            rows.append(dict(id=str(i), split=part, maps={"k": a.tolist()}, truth=f"{i}.npz"))
            if part != "test":
                np.savez(self.root / f"{i}.npz", T=a + 300)
        self.job.update(cases=rows, units={"k": "W/(m K)"})
        src = self.write("fit.json", self.job)
        run = self.root / "run"
        fit(src, run)
        np.savez(self.root / "3.npz", T=np.arange(9).reshape(3, 3) + 303)
        result = run_prediction(run, src, self.root / "held", test=True)
        self.assertEqual(result["metrics"]["T"]["count"], 9)
        for wrong in ("./0.npz", "other.npz"):
            rows[-1]["truth"] = wrong
            with self.assertRaisesRegex(ValueError, "label"):
                run_prediction(run, self.write("wrong.json", self.job), self.root / "bad", test=True)
        rows[-1]["truth"] = "3.npz"
        rows[-1]["maps"]["k"][0][0] = 999
        with self.assertRaisesRegex(ValueError, "split"):
            run_prediction(run, self.write("altered.json", self.job), self.root / "bad", test=True)
        p = Predictor(run)
        req = [dict(id="a", maps=rows[0]["maps"]), dict(id="b", maps=rows[1]["maps"])]
        pred = p.predict(req[0])["fields"]["T"]
        self.assertEqual(pred.shape, (1, 3, 3))
        folder = self.root / "new"
        report = run_prediction(run, self.write("req.json", {"cases": req[::-1]}), folder)
        with np.load(folder / report["cases"][1]["file"]) as z:
            np.testing.assert_allclose(pred, z["T"])
        labels = dict(req[0], truth={"T": (pred + 2).tolist()})
        paired = score(folder, self.write("truth.json", {"cases": [labels]}), self.root / "metrics")
        self.assertAlmostEqual(paired["metrics"]["T"]["rmse"], 2)
        self.assertEqual(paired["unmatched"], ["b"])
        labels["maps"] = req[1]["maps"]
        with self.assertRaisesRegex(ValueError, "changed"):
            score(folder, self.write("wrong.json", {"cases": [labels]}), self.root / "wrong")
        np.savez(self.root / "complex.npz", k=np.array(req[0]["maps"]["k"]) + 1j)
        with self.assertRaisesRegex(ValueError, "real"):
            p.predict({"id": "a", "maps": "complex.npz"}, root=self.root)

    def test_small_field_error_can_hide_a_peak(self):
        rows = [dict(id=str(i), split="val" if i == 2 else "train", conditions={"p": p},
                     truth={"T": np.full((3, 3), 300.).tolist()})
                for i, p in enumerate((1, 2, 1.5))]
        rows[-1]["truth"]["T"][0][0] = 301.
        peak = dict(field="T", spatial="max")
        self.job.update(cases=rows, units={"p": "W"}, reciprocals={"inv": ["p"]},
                        models={"base": dict(kind="rbf", features=["p"])},
                        selection=dict(max_rmse={"T": .3}, observations={
                            "peak": dict(peak, unit="K", max_abs=.5)}))
        run, folder = self.root / "fit", self.root / "pred"
        summary = fit(self.write("fit.json", self.job), run)
        self.assertIsNone(summary["selected"])
        model = summary["models"]["base"]
        self.assertAlmostEqual(model["metrics"]["T"]["rmse"], .25)
        self.assertEqual(model["observation_errors"]["peak"]["max_abs"], 1.)
        query = dict(id="2", conditions=rows[-1]["conditions"])
        run_prediction(run, self.write("query.json", dict(cases=[query], save_inputs=["inv"])),
                       folder, model="base")
        check = dict(physics=[dict(name="inverse", expr="inv*p-1", unit="1")])
        physical = measure(folder, self.write("check.json", check), self.root / "check")
        self.assertEqual(physical["physics"]["2"]["inverse"]["max_abs"], 0.)
        refs = dict(cases=[rows[-1]], observations={"peak": peak})
        result = score(folder, self.write("ref.json", refs), self.root / "scored")
        self.assertEqual(result["observation_errors"], model["observation_errors"])
        rows[-1]["truth"]["T"][0][0] = None
        incomplete = fit(self.write("fit.json", self.job), self.root / "missing")
        self.assertIsNone(incomplete["selected"])
        self.assertEqual(incomplete["models"]["base"]["observation_errors"]["peak"]["incomplete"], 1)

    def test_signal_only_and_transient_design(self):
        def case(i):
            return dict(
                id=str(i),
                times=[0, 1, 2],
                signals={
                    "a": {"time": [0, 1, 2], "value": [0, i, 0], "unit": "W"},
                    "b": {"time": [0, 2], "value": [1, 0], "unit": "W"},
                },
            )

        self.job.update(
            signal_options={"integral": True, "windows": [1]},
            cases=[
                dict(case(i), split=part, truth={"T": np.full((3, 3, 3), 300 + i).tolist()})
                for i, part in enumerate(["train", "train", "val"], 1)
            ],
        )
        run = self.root / "run"
        fit(self.write("train.json", self.job), run)
        p = Predictor(run)
        a = p.predict(case(1))["fields"]["T"]
        b = p.predict(case(2))["fields"]["T"]
        np.testing.assert_allclose(a[0], b[0])
        self.assertGreater(abs(a[-1] - b[-1]).max(), 1e-8)
        plan = {
            "cases": [case(1)],
            "variables": {"signals.a.value.1": [1, 2]},
            "objectives": [
                {"field": "T", "unit": "K", "goal": "min", "spatial": "mean", "time": "final"}
            ],
            "constraints": [{"field": "T", "unit": "K", "spatial": "max", "upper": 350}],
        }
        folder = self.root / "search"
        search(run, self.write("plan.json", plan), folder)
        refs = json.loads((folder / "requests.json").read_text())
        for row in refs["cases"]:
            row["truth"] = {"T": [np.full((3, 3), v).tolist() for v in (300, 400, 300)]}
        checked = confirm(folder, self.write("verify.json", refs), self.root / "check")
        self.assertIsNone(checked["best"])
        for item in checked["candidates"]:
            self.assertEqual(item["margins"]["constraints.0"], -50)
            self.assertEqual(item["worst"]["constraints.0"]["time"], 1)
        plan["constraints"][0]["unit"] = "eV"
        with self.assertRaisesRegex(ValueError, "expected K"):
            search(run, self.write("bad.json", plan), self.root / "bad")

        # A comparison with measurements must still allow command-only planning.
        for row in self.job["cases"]:
            row["signals"]["sensor"] = dict(row["signals"]["b"], kind="observed")
        self.job["signal_options"]["channels"] = {"sensor": {"max_age": 3}}
        self.job["models"] = {
            "commands": dict(kind="vector", features=["a.value", "a.integral"], epochs=1),
            "sensor": dict(kind="vector", features=["sensor.value"], epochs=1),
        }
        fit(self.write("comparison.json", self.job), self.root / "compare")
        search(self.root / "compare", self.root / "plan.json", self.root / "cmd", model="commands")
        confirmed = confirm(self.root / "cmd", self.root / "verify.json", self.root / "recheck")
        self.assertIsNone(confirmed["best"])
        with self.assertRaises(ValueError):
            Predictor(self.root / "compare", "sensor").predict(case(1))

    def test_pinn_without_training_labels_and_fixed_evaluation(self):
        # Uniform drive with constant solution. Val has one independent measured pixel.
        self.job.update(
            units={"drive": "K"},
            models={"pin": {"kind": "coordinate", "epochs": 2}},
            physical_scales={"T": 300},
            physics=[
                dict(
                    name="bulk",
                    expr="laplace(T)",
                    region="interior",
                    method="autograd",
                    unit="K/m2",
                    scale=30000,
                    weight=1,
                ),
                dict(name="edges", expr="T-drive", region="left", unit="K", scale=300, weight=1),
            ],
            cases=[
                dict(id="heat", split="train", conditions={"drive": 300}),
                dict(
                    id="probe",
                    split="val",
                    conditions={"drive": 310},
                    truth={"T": [[None] * 3, [None, 310, None], [None] * 3]},
                ),
            ],
        )
        path = self.root / "pinn"
        summary = fit(self.write("task.json", self.job), path)
        self.assertEqual(summary["models"]["pin"]["metrics"]["T"]["count"], 1)
        result = Predictor(path).predict(dict(id="replay", conditions={"drive": 300}))
        left = result["fields"]["T"][0, :, 0] - 300
        self.assertAlmostEqual(
            result["physics"]["edges"]["rms"], np.sqrt(np.average(left**2, weights=[1, 2, 1]))
        )

        # Train the same PINN alongside an operator, then compare both on the grid.
        self.job["physics"][0]["method"] = "grid"
        self.job["models"]["pin"]["physics_methods"] = {"bulk": "autograd"}
        self.job["models"]["op"] = dict(kind="fno", width=4, modes=1, epochs=2)
        mixed = self.root / "mixed"
        fit(self.write("mixed.json", self.job), mixed)
        for name in ("pin", "op"):
            trace = json.loads((mixed / name / "validation.json").read_bytes())
            if name == "pin":
                old = json.loads((path / name / "validation.json").read_bytes())
                self.assertEqual(trace["history"][0]["loss"], old["history"][0]["loss"])
            pred = Predictor(mixed, name).predict(dict(id="probe", conditions={"drive": 310}))
            t = pred["fields"]["T"][0]
            laplace = (t[0, 1] + t[2, 1] + t[1, 0] + t[1, 2] - 4*t[1, 1]) / 0.1**2
            measured = trace["cases"]["probe"]["physics"]["bulk"]["max_abs"]
            self.assertAlmostEqual(measured, abs(laplace))
            self.assertEqual(pred["physics"]["bulk"]["max_abs"], measured)

    def test_reject_shared_structure_despite_unseen_wave_pair(self):
        self.job.update(
            units={"p": "Pa"},
            holdout=["structure_family", "wave_family"],
            cases=[
                dict(
                    id=str(i),
                    split=part,
                    structure_family="shared",
                    wave_family=f"wave{i}",
                    conditions={"p": i},
                )
                for i, part in enumerate(["train", "val"])
            ],
        )
        with self.assertRaisesRegex(ValueError, "structure_family"):
            fit(self.write("train.json", self.job), self.root / "bad")

    def test_geometry_only_and_lost_design_features(self):
        def case(i):
            return dict(
                id=str(i),
                geometry={
                    "materials": {"a": {"k": 1}, "b": {"k": 3}},
                    "parts": {
                        "probe": {
                            "shape": "circle",
                            "center": [0.1, 0.1],
                            "radius": i / 100,
                            "material": "a",
                            "role": "other" if i == 3 else "probe",
                        }
                    },
                },
            )

        self.job.update(
            geometry_units={"k": "1"},
            cases=[
                dict(case(i), truth={"T": np.full((3, 3), 300 + i).tolist()}, split=part)
                for i, part in enumerate(["train", "train", "val"], 1)
            ],
        )
        # Different roles change the generated columns, but the union SDF is always present.
        model = self.job["models"]["m"]
        with self.assertRaisesRegex(ValueError, "features"):
            audit(self.write("all.json", self.job))
        model["features"] = ["geom_sdf_probe"]
        with self.assertRaisesRegex(ValueError, "geom_sdf_probe"):
            audit(self.write("missing.json", self.job))
        model.update(features=["geom_sdf"], precision="float32")
        run = self.root / "run"
        fit(self.write("train.json", self.job), run)
        plan = {
            "cases": [case(1)],
            "variables": {"geometry.parts.probe.material": ["a", "b"]},
            "objectives": [{"field": "T", "unit": "K", "goal": "min", "spatial": "mean"}],
        }
        result = search(run, self.write("plan.json", plan), self.root / "search")
        self.assertIsNone(result["best"])
        self.assertEqual(result["counts"], {"indistinguishable": 2})
        # The first two radii coincide after standardization and the cast to float32.
        plan["variables"] = {"geometry.parts.probe.radius": [0.01, 0.01 + 1e-12, 0.02]}
        result = search(run, self.write("plan.json", plan), self.root / "radii")
        self.assertEqual(result["counts"], {"indistinguishable": 2, "feasible": 1})
        self.assertEqual(result["best"], "d000002")


if __name__ == "__main__":
    unittest.main()
