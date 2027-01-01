"""Behavior of candidate-specific fitting, validation selection and trajectory models."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from pl_field import Predictor, audit, fit, run_prediction, search


class ModelComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run_dir = self.root / "run"
        x = np.linspace(0, 1, 7)
        self.row = {
            "id": "probe",
            "conditions": {"V": 3},
            "maps": {"strip": np.tile([0, 0, 1, 1, 0, 0, 0], (5, 1)).tolist()},
        }
        self.job = {
            "grid": {"x": x.tolist(), "y": np.linspace(0, 0.5, 5).tolist()},
            "units": {"V": "V", "strip": "1"},
            "targets": {"u": "V"},
            "physics": [{"name": "right", "expr": "u-V", "region": "right", "unit": "V"}],
            "cases": [
                {
                    **self.row,
                    "id": str(v),
                    "split": part,
                    "conditions": {"V": v},
                    "truth": {"u": np.tile(v * x, (5, 1)).tolist()},
                }
                for v, part in ((1, "train"), (5, "train"), (7, "val"))
            ],
        }

    def write(self, obj):
        p = self.root / "source.json"
        p.write_text(json.dumps(obj))
        return p

    def fit_job(self):
        return fit(self.write(self.job), self.run_dir)

    def validation(self, label):
        return json.loads((self.run_dir / label / "validation.json").read_bytes())

    def test_transfer_compares_the_operator_at_the_fitted_dimension(self):
        candidate = dict(kind="fno", width=4, epochs=1, modes=2)
        explicit = dict(candidate, modes=[2, 2], padding=0, even_x=False, center_field=False)
        self.job["models"] = {"source": explicit}
        self.fit_job()
        ref = dict(run="run", model="source")
        self.job["models"] = {"short": dict(candidate, initialize_from=ref),
                              "full": dict(explicit, initialize_from=ref)}
        run = self.root / "transfer"
        fit(self.write(self.job), run)
        short, full = (Predictor(run, name).predict(self.row) for name in self.job["models"])
        np.testing.assert_array_equal(short["fields"]["u"], full["fields"]["u"])
        # A different extension changes the operator even with the same parameter shapes.
        self.job["models"]["short"]["padding"] = 1
        with self.assertRaisesRegex(ValueError, "incompatible model settings.*padding"):
            audit(self.write(self.job))

    def test_fine_coarse_and_conditioned_models(self):
        uno = dict(kind="uno", modes=[2, 3], padding=1)
        self.job["models"] = {
            "table": {"kind": "vector", "features": ["V"]},
            "local": {"kind": "film_unet", "condition": ["V"]},
            "operator": {"kind": "fno", "modes": [2, 3]},
            "data": dict(uno, physics_weights={}),
            "physics": dict(uno, physics_weights={"right": 2.0}),
        }
        for options in self.job["models"].values():
            options.update(width=4, epochs=2)
        self.job["selection"] = {"masks": {"u": "strip"}, "scales": {"u": 2.0}}
        src = self.write(self.job)
        self.assertEqual(audit(src)["models"]["table"]["training_max"], [5.0])
        report = fit(src, self.run_dir)
        # The validation-only region is not a required predictor input.
        probe = dict(id="bare", conditions=self.row["conditions"])
        models = {label: Predictor(self.run_dir, label) for label in report["models"]}
        self.assertEqual(set(models), set(self.job["models"]))
        bare = models["table"].predict(probe)["fields"]["u"]
        with self.assertRaises(ValueError):
            models["operator"].predict(probe)
        with self.assertRaisesRegex(ValueError, "strip"):
            models["table"].predict(probe, physics=[dict(name="coefficient", expr="strip*u", unit="V")])

        request = self.write({"cases": [self.row]})
        val = self.job["cases"][-1]
        predictions = {}
        for label, model in models.items():
            result = report["models"][label]
            pred = model.predict(self.row)
            self.assertEqual(result["selection_scales"], {"u": 2.0})
            self.assertEqual(pred["selected"], report["selected"])
            pred["features"].clear()
            pred["grid"]["x"].clear()
            pred["units"].clear()
            again = model.predict(self.row)
            self.assertEqual(again["features"], result["features"])
            self.assertEqual(again["grid"], self.job["grid"])
            self.assertEqual(again["units"], self.job["targets"])
            a = pred["fields"]["u"]
            np.testing.assert_array_equal(again["fields"]["u"], a)
            self.assertEqual(a.shape, (1, 5, 7))
            self.assertAlmostEqual(pred["physics"]["right"]["max_abs"], abs(a[:, :, -1] - 3).max())
            u = model.predict({**self.row, "conditions": val["conditions"]})["fields"]["u"]
            # The strip contains two interior columns. The two y endpoints have half weight.
            sq = (u - np.array(val["truth"]["u"])) ** 2
            mse = np.average(sq[:, :, 2:4].mean(2)[0], weights=[1, 2, 2, 2, 1])
            self.assertAlmostEqual(result["score"], np.sqrt(mse) / 2)
            folder = self.root / label
            batch = run_prediction(self.run_dir, request, folder, model=label)
            self.assertEqual(batch["model_digest"], pred["model_digest"])
            with np.load(folder / batch["cases"][0]["file"]) as z:
                np.testing.assert_allclose(z["u"], a)
            predictions[label] = a
        np.testing.assert_array_equal(bare, predictions["table"])
        self.assertGreater(abs(predictions["physics"] - predictions["data"]).max(), 1e-8)

    def test_unit_multipliers_preserve_extrapolation_and_constant_log_field(self):
        common = dict(kind="vector", epochs=1, log_targets=["p"])
        models = {"linear": common, "log": dict(common, log_features=["C"])}
        self.job.update(physics=[], models=models)
        values = {name: [] for name in models}
        for unit, c, pressure, p in [("F", 1e-12, "Pa", 1.), ("pF", 1., "kPa", .001)]:
            self.job.update(units={"V": "V", "C": unit}, targets={"p": pressure},
                            physical_scales={"p": p})
            for row in self.job["cases"]:
                row.pop("maps", None)
                row["conditions"]["C"] = c
                row["truth"] = {"p": np.full((5, 7), p).tolist()}
            fit(self.write(self.job), self.root / unit)
            for name, fields in values.items():
                model = Predictor(self.root / unit, name)
                pred = model.predict(dict(id="new", conditions={"V": 2, "C": 10*c}))
                self.assertEqual(pred["outside"], ["C"])
                inside = model.predict(dict(id="fixed", conditions={"V": 2, "C": c}))
                self.assertEqual(inside["outside"], [])
                fields.append(np.stack([inside["fields"]["p"], pred["fields"]["p"]]) / p)
        for fields in values.values():
            np.testing.assert_allclose(*fields, rtol=1e-12)

    def test_validation_region_is_not_a_prediction_input(self):
        self.job.update(units={"V": "V"}, selection={"masks": {"u": {"truth": "roi"}}},
                        models={"v": {"kind": "vector", "epochs": 1}})
        for row in self.job["cases"]:
            del row["maps"]
        val = self.job["cases"][-1]["truth"]
        results = []
        query = {"id": "new", "conditions": {"V": 3}}
        for i in (0, 6):
            val["roi"] = (np.arange(7) == i).astype(int)[None].repeat(5, axis=0).tolist()
            run = self.root / str(i)
            report = fit(self.write(self.job), run)["models"]["v"]
            pred = Predictor(run).predict(query)
            self.assertEqual(pred["features"], ["V"])
            results.append((report, pred))
        (a, p), (b, q) = results
        self.assertEqual(a["metrics"], b["metrics"])
        self.assertNotEqual(a["selection_metrics"], b["selection_metrics"])
        self.assertEqual(p["weight_id"], q["weight_id"])
        np.testing.assert_array_equal(p["fields"]["u"], q["fields"]["u"])
        val["roi"][0][0] = 2
        with self.assertRaisesRegex(ValueError, "binary selection mask"):
            audit(self.write(self.job))

    def test_case_batches_preserve_masked_loss_and_count_partial_updates(self):
        self.job["cases"].append(dict(self.job["cases"][0], id="extra", conditions={"V": 2}))
        self.job["cases"][0]["truth"] = {"u": [[None] * 6 + [1]] * 5}
        opts = dict(kind="vector", features=["V"], epochs=2, loss="huber", gradient_length={"u": .1})
        self.job["models"] = {
            "original": opts,
            "together": dict(opts, batch_size=3, microbatch=2),
            "short": dict(opts, batch_size=2, precision="float32", schedule="cosine"),
        }
        self.fit_job()

        def replay(label, updates):
            history = self.validation(label)["history"]
            self.assertEqual([entry["updates"] for entry in history], updates)
            u = Predictor(self.run_dir, label).predict(self.row)["fields"]["u"]
            return u, [entry["loss"] for entry in history]

        original, losses = replay("original", [1, 2])
        together, batched = replay("together", [1, 2])
        short, _ = replay("short", [2, 4])
        np.testing.assert_allclose(original, together, rtol=1e-12, atol=1e-12, equal_nan=False)
        np.testing.assert_allclose(batched, losses, rtol=1e-12, atol=1e-12, equal_nan=False)
        self.assertTrue(np.isfinite(short).all())

    def test_no_winner_when_required_physics_is_unmet(self):
        self.job["models"] = {"m": {"kind": "mlp", "epochs": 1}}
        self.job["physics"] = [{"name": "offset", "expr": "u-u+1", "unit": "V"}]
        self.job["selection"] = {"max_residual": {"offset": 0.5}}
        source = self.write(self.job)
        self.assertIsNone(fit(source, self.run_dir)["selected"])
        with self.assertRaises(ValueError):
            Predictor(self.run_dir)
        with self.assertRaisesRegex(ValueError, "validation winner"):
            run_prediction(self.run_dir, source, self.root / "holdout", model="m", test=True)
        result = Predictor(self.run_dir, "m").predict(self.row)
        self.assertIsNone(result["selected"])
        self.assertEqual(result["physics"]["offset"]["max_abs"], 1.0)

    def test_slope_loss_uses_physical_lengths_and_only_observed_edges(self):
        x = np.array([0, .1, .2, .5, .6, .7, 1])
        self.job["grid"]["x"] = x.tolist()
        self.job.update(physics=[], measure="axisymmetric", models={"m": dict(
            kind="vector", features=["V"], epochs=1, lr=1e-30, loss_scales={"u": 2},
            gradient_length={"u": .3})})
        for row in self.job["cases"]:
            row["truth"]["u"] = [[1, 3, None, 8, None, None, 9]] * 5
        self.fit_job()
        p = Predictor(self.run_dir)
        expected = []
        for row in self.job["cases"][:2]:
            u = p.predict({**self.row, "conditions": row["conditions"]})["fields"]["u"][0]
            r = (u[:, [0, 1, 3, 6]] - [1, 3, 8, 9]) / 2
            wx = np.diff(np.r_[0, (x[:-1] + x[1:]) / 2, 1]**2)[[0, 1, 3, 6]]
            dx = .3 * (r[:, 1] - r[:, 0]) / .1
            dy = .3 * np.diff(r, axis=0) / .125
            v = np.average(r**2, axis=1, weights=wx) + dx**2
            expected.append(np.average(v, weights=[1, 2, 2, 2, 1])
                            + np.average((dy**2).mean(0), weights=wx))
        self.assertAlmostEqual(self.validation("m")["history"][0]["loss"], np.mean(expected))

    def test_same_training_fields_give_same_fit_with_other_input_and_validation_layouts(self):
        grid = dict(x=[0, .1, 1], y=[0, 1])
        cases = [dict(id=str(p), split=part, conditions={"p": p}, truth={"T": [[10+p, 20+p, 30+p]]*2})
                 for p, part in [(0, "train"), (2, "train"), (1, "val")]]
        job = dict(grid=grid, units={"p": "W"}, targets={"T": "K"}, cases=cases,
                   models={"net": dict(kind="coordinate", features=["p"], epochs=1)})
        probe = dict(id="q", conditions={"p": 1})
        state = torch.get_rng_state()
        fit(self.write(job), self.run_dir)
        before = Predictor(self.run_dir).predict(probe)["fields"]["T"]
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        job["units"]["Q"] = "K/s"
        job["map_grids"] = {"feed": dict(grid={"x": [0, 1]}, maps=["Q"])}
        for row in cases:
            row.update(grid=grid, maps={"Q": [1, 2]})
        job["teachers"] = dict(scan=dict(field="T", spatial="profile", unit="K",
                                         section=dict(origin=[0, .5], basis=[[1, 0]], u=grid["x"])))
        cases[-1]["truth"] = {"scan": [11, 21, 31]}
        job["save_inputs"] = ["Q"]
        fit(self.write(job), self.root / "other")
        after = Predictor(self.root / "other").predict(probe)["fields"]["T"]
        np.testing.assert_array_equal(before, after)
        with self.assertRaisesRegex(ValueError, "save_inputs"):
            run_prediction(self.root / "other", self.write({"cases": [probe]}), self.root / "saved")

    def test_rbf_restores_signed_and_log_fields_on_their_training_masks(self):
        self.job["models"] = {
            "smooth": dict(kind="rbf", features=["V"], length_scale=[2], ridge=0.1, log_targets=["T"])
        }
        self.job["models"]["reduced"] = dict(self.job["models"]["smooth"], rank=4)
        self.job["targets"]["T"] = "K"
        self.job["masks"] = {"T": "strip"}
        for row in self.job["cases"]:
            v = row["conditions"]["V"]
            row["truth"]["u"] = (np.array(row["truth"]["u"]) - 4).tolist()
            row["truth"]["T"] = (np.array(row["maps"]["strip"]) * np.exp(v)).tolist()
        report = self.fit_job()["models"]["smooth"]
        self.assertNotIn("epoch", report)
        record = self.validation("smooth")
        self.assertEqual(record["options"]["ridge"], .1)
        self.assertNotIn("updates", record["history"][0])
        self.assertNotIn("epoch", record["history"][0])
        p = Predictor(self.run_dir)
        self.assertNotIn("ridge", p.options)
        probe = {**self.row, "conditions": {"V": 4}}
        outputs = p.predict(probe)["fields"]
        # Two standardized training values -1,+1, query at 0.5. Both centered targets
        # have direction [-2,+2] with kernel eigenvalue 1-exp(-0.5).
        value = 3 + 2 * (np.exp(-0.5**2 / 8) - np.exp(-1.5**2 / 8)) / (1.1 - np.exp(-0.5))
        np.testing.assert_allclose(outputs["u"][0, :, -1], value - 4)
        np.testing.assert_allclose(outputs["T"][0, :, 2:4], np.exp(value))
        # These two training cases span exactly one centred direction.
        reduced = Predictor(self.run_dir, "reduced").predict(probe)
        for key in outputs:
            np.testing.assert_allclose(outputs[key], reduced["fields"][key], atol=1e-12, rtol=0)
        self.assertTrue(np.isnan(outputs["T"][0, :, -1]).all())
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            p.predict(self.row, physics=[dict(name="outside", expr="T-3", region="right", unit="K")])
        with self.assertRaisesRegex(ValueError, "training target masks"):
            p.predict({**self.row, "maps": {"strip": np.ones((5, 7)).tolist()}})
        self.job["cases"][0]["truth"]["T"][0][2] = 0
        with self.assertRaisesRegex(ValueError, "must be positive"):
            audit(self.write(self.job))

    def test_map_distance_and_log_input_survive_restoration(self):
        # One changing cell carries all inter-case variance. A large fixed
        # pattern must cancel in the training kernel as well as in prediction.
        def row(i, x, split):
            m = np.array(self.row["maps"]["strip"], float)
            m[0, 0] = 1e-6 * x
            return dict(id=str(i), split=split, conditions={"V": 3}, maps={"strip": m.tolist()},
                        truth={"u": np.full_like(m, x).tolist()})

        x = np.linspace(-1, 1, 32)
        probe = row("val", .5, "val")
        self.job["cases"] = [row(i, v, "train") for i, v in enumerate(x)] + [probe]
        self.job["models"] = {"map": dict(kind="rbf", log_features=["V"])}
        self.fit_job()
        p = Predictor(self.run_dir)
        value = p.predict({**self.row, "maps": probe["maps"]})
        gram = np.exp(-.5 * ((x - x[:, None]) / x.std())**2) + 1e-6 * np.eye(len(x))
        expected = np.exp(-.5 * ((x - .5) / x.std())**2) @ np.linalg.solve(gram, x)
        np.testing.assert_allclose(value["fields"]["u"], expected)
        with self.assertRaisesRegex(ValueError, "positive"):
            p.predict({**self.row, "conditions": {"V": 0}})

    def test_positive_pair_uses_annular_mean_on_the_selected_cells(self):
        self.job.update(
            grid=dict(x=list(np.arange(7) + .5), y=list(np.arange(5) + .5),
                      x_edges=list(range(8)), y_edges=list(range(6))),
            measure="axisymmetric", targets={"a": "K", "b": "K"},
            masks={"a": "strip", "b": "strip"}, physics=[],
            models={"cell": dict(kind="cell_cnn", width=4, inventory=["a", "b"],
                                 pair_scale=.05, epochs=2, loss="huber", batch_size=2)},
        )
        for case in self.job["cases"]:
            t = np.full((5, 7), case["conditions"]["V"])
            case["truth"] = {"a": t.tolist(), "b": (2 * t).tolist()}
        self.fit_job()
        p = Predictor(self.run_dir)
        fields = p.predict(self.row)["fields"]
        self.assertGreater(min(v.min() for v in fields.values()), 0)
        # Prescribe an amplitude independent of how the network estimates it.
        raw = torch.arange(7, dtype=torch.float64).expand(1, 2, 5, 7)
        mask = torch.tensor(self.row["maps"]["strip"])
        pair = p.model.decode_fields(raw, torch.full((1, 1, 1, 1), 3.), mask)
        common = (pair[0] * p.stats["scale"][:, None, None]).mean(0)
        mean = np.average(common[:, 2:4].mean(0), weights=[5, 7])
        self.assertAlmostEqual(mean, float(3 * p.stats["scale"].mean()), places=10)

    def test_conditional_pod_interpolates_and_extrapolates_in_transformed_units(self):
        x = np.linspace(.2, 1., 7)[None, :].repeat(5, axis=0)
        self.job.update(
            targets={"density": "m^-3", "bias": "V"}, physics=[],
            physical_scales={"bias": 2.0}, masks={"density": "strip"},
            units={"V": "V", "load": "W", "strip": "1"},
            reciprocals={"inverse_load": ["load"]},
            models={"branch": dict(
                kind="pod", features=["V", "inverse_load"], log_features=["V"], linear_axis="V",
                log_targets=["density"], asinh_targets=["bias"], ridge=1e-10, epochs=3,
            )},
        )
        self.job["cases"] = []
        for v, load in [(1, 1), (4, 1), (1, 2), (4, 2), (2, 1)]:
            self.job["cases"].append({
                **self.row, "id": f"{v}_{load}", "conditions": {"V": v, "load": load},
                "split": "val" if v == 2 else "train",
                "truth": {"density": (load * v**x).tolist(),
                          "bias": (2 * np.sinh(np.log(v) * x - load)).tolist()},
            })
        self.fit_job()
        predictor = Predictor(self.run_dir)
        for v in [.5, 2., 6.]:
            case = {**self.row, "conditions": {"V": v, "load": 2}}
            result = predictor.predict(case)
            actual = result["fields"]
            self.assertEqual("V" in result["outside"], v != 2)
            active = np.asarray(case["maps"]["strip"], bool)
            np.testing.assert_array_equal(np.isnan(actual["density"][0]), ~active)
            np.testing.assert_allclose(actual["density"][0, active], 2 * v**x[active], rtol=1e-7)
            np.testing.assert_allclose(actual["bias"][0], 2 * np.sinh(np.log(v) * x - 2), atol=1e-7)
        with self.assertRaisesRegex(ValueError, "denominator"):
            predictor.predict({**case, "conditions": {"V": 1, "load": 0}})

    def test_profile_step_advances_log_shape_without_crossing_a_gap(self):
        # Two separate layers have unrelated baselines. Doubling V
        # doubles the deviations from each layer's own log median.
        mask = np.tile([1, 1, 1, 0, 1, 1, 1], (5, 1))
        base = np.array([1., 1., 1., 0., -1., -1., -1.])
        slope = np.array([-.1, 0., .1, 0., .1, 0., -.1])
        options = dict(kind="pod", features=["V", "load"], linear_axis="V", log_features=["V"],
                         log_targets=["u"], ridge=1e-10, epochs=3, weighted=True,
                       profile_step={"field": "u", "axis": "x", "side": "high"})
        deviation = dict(options, profile_step=dict(options["profile_step"], position_term="deviation"))
        models = {"step": options, "amplitude": deviation}
        self.job.update(physics=[], masks={"u": "strip"}, models=models, cases=[])
        self.job["units"]["load"] = "W"
        for v, load in [(1, 1), (2, 1), (1, 2), (2, 2), (1, 4), (2, 4), (4, 1)]:
            self.job["cases"].append({
                "id": f"{v}_{load}", "conditions": {"V": v, "load": load},
                "maps": {"strip": mask.tolist()}, "split": "val" if v == 4 else "train",
                "truth": {"u": np.tile(np.exp(base + v * load * slope), (5, 1)).tolist()},
            })
        self.fit_job()
        for name in models:
            model = Predictor(self.run_dir, model=name)
            for power in (2, 4, 8):
                u = model.predict(dict(id="new", conditions=dict(V=power, load=1),
                                       maps={"strip": mask.tolist()}))["fields"]["u"][0]
                np.testing.assert_array_equal(np.isnan(u), mask == 0)
                np.testing.assert_allclose(u[0, mask[0] == 1], np.exp(base + power * slope)[mask[0] == 1],
                                           rtol=1e-5)
        for case in self.job["cases"][:6:2]:
            case["conditions"]["load"] += 10
        with self.assertRaisesRegex(ValueError, "matched"):
            audit(self.write(self.job))

    def test_pod_projects_moving_maps_without_using_unselected_conditions(self):
        self.job.update(physics=[], models={"shape": dict(
            kind="pod", features=["strip"], input_rank=2, weighted=True, ridge=1e-10, epochs=2,
            variable_projection=True, microbatch=1,
        )})
        for j, row in enumerate(self.job["cases"]):
            row["maps"] = {"strip": np.roll(self.row["maps"]["strip"], j, axis=1).tolist()}
        source = self.write(self.job)
        self.assertEqual(audit(source)["models"]["shape"]["projected"], ["strip"])
        fit(source, self.run_dir)
        predictor = Predictor(self.run_dir)
        for row in self.job["cases"][:2]:
            result = predictor.predict({**self.row, "maps": row["maps"]})
            np.testing.assert_allclose(result["fields"]["u"][0], row["truth"]["u"], atol=1e-7)
        self.job["models"]["shape"]["batch_size"] = 1
        with self.assertRaisesRegex(ValueError, "full batch"):
            audit(self.write(self.job))

    def test_pod_scales_and_projects_maps_with_the_same_measure(self):
        # Interval masses .05 and .5 give b a variance share .5/(1.5²*.05+.5).
        # Equal-point scaling alone drops it below c's .7², equal-point PCA selects a.
        model = dict(kind="pod", input_rank=1, weighted=True, feature_weights={"c": .7}, ridge=1e-10, epochs=2)
        axis = [0, .1, 1]
        for grid in [dict(x=axis), dict(x=[0, 1], y=[0, 1], z=axis)]:
            shape = tuple(map(len, reversed(grid.values())))
            rows = []
            for a, b, c in [*np.ndindex(2, 2, 2), (.25, 1, 0)]:
                m = np.zeros(shape)
                m[0], m[1] = 1.5*a, b
                maps = dict(m=m.tolist(), c=np.full(shape, c).tolist())
                rows.append(dict(id=str(len(rows)), maps=maps, split="val" if a == .25 else "train",
                                 truth={"T": np.full(shape, 300 + b).tolist()}))
            run = self.root / f"pod{len(grid)}"
            fit(self.write(dict(grid=grid, units={"m": "1", "c": "1"}, targets={"T": "K"},
                                models={"branch": model}, cases=rows)), run)
            result = Predictor(run).predict(dict(id="new", maps=rows[-1]["maps"]))
            np.testing.assert_allclose(result["fields"]["T"], 301., rtol=0, atol=1e-7)

    def test_response_projection_separates_control_and_small_map_effect(self):
        def row(a, b, v, split):
            m = np.zeros((5, 7))
            m[0, :2] = [b + v, .01*a + .1*b]
            return dict(id=f"{a}_{b}_{v}", conditions={"V": v}, maps={"m": m.tolist()},
                        split=split, truth={"u": np.full(m.shape, 30*v + a).tolist()})

        rows = [row(a, b, v, "train") for a in (-1, 1) for b in (-1, 1) for v in (-1, 1)]
        rows.append(row(.5, .2, 0, "val"))
        self.job.update(units={"m": "1", "V": "V"}, physics=[], cases=rows,
                        models={"net": dict(kind="mlp", input_rank=1, input_basis="response",
                                            width=4, epochs=2, batch_size=8)})
        self.fit_job()
        p = Predictor(self.run_dir)
        # With V held fixed the selected direction recovers a, cancelling b.
        def predict(r):
            return p.predict({k: r[k] for k in ("id", "maps", "conditions")})["fields"]["u"]

        baseline = predict(rows[0])
        np.testing.assert_allclose(baseline, predict(rows[2]), atol=1e-10)
        self.assertFalse(np.allclose(baseline, predict(rows[4])))
        probe = dict(id="load", conditions={"V": 0}, maps=rows[-1]["maps"])
        variants = {}
        for i in (0, 1):
            m = np.array(probe["maps"]["m"])
            m[-1, -1] = i  # a location with zero training variation
            variants[str(i)] = dict(geometry={}, maps={"load": {"m": m.tolist()}})
        plan = dict(cases=[probe], assemblies=variants, allow_outside=True,
                    objectives=[dict(field="u", unit="V", goal="min", spatial="mean")])
        result = search(self.run_dir, self.write(plan), self.root / "design")
        self.assertEqual(result["counts"], {"indistinguishable": 2})

        # A validation-only response must not make a direction learnable.
        for r in rows[:-1]:
            r["truth"]["u"] = np.full((5, 7), r["conditions"]["V"]).tolist()
        with self.assertRaisesRegex(ValueError, "variation"):
            fit(self.write(self.job), self.root / "controls_only")

    def test_interaction_preserves_geometry_and_conditional_response(self):
        # V*a is orthogonal to both V and a in the balanced training set.
        rows = []
        for a, v in [(-1, -1), (-1, 1), (1, -1), (1, 1), (.5, 2)]:
            rows.append(dict(id=str(len(rows)), split="train" if abs(v) == 1 else "val",
                             conditions={"V": v}, maps={"strip": np.full((5, 7), a).tolist()},
                             truth={"u": np.full((5, 7), v*a).tolist()}))
        self.job.update(physics=[], cases=rows, models={"net": dict(
            kind="mlp", width=2, epochs=1, input_basis="interaction", input_rank=1)})
        self.fit_job()
        p = Predictor(self.run_dir)
        # Compare geometry in the predictor's input space up to rotations and signs.
        codes = []
        # Observe the tensor that actually reaches the learned layer.
        def record(_, args):
            codes.append(args[0].flatten().tolist())

        with p.model.register_forward_pre_hook(record):
            for r in rows:
                p.predict({k: r[k] for k in ("id", "conditions", "maps")})
        actual = np.array(codes)
        expected = np.array([[-1, -1, 1], [1, -1, -1], [-1, 1, -1], [1, 1, 1],
                             [2, .5, 1]]) / [1, np.sqrt(2), np.sqrt(2)]
        np.testing.assert_allclose(actual @ actual.T, expected @ expected.T, atol=1e-10)

    def test_denser_unrelated_map_does_not_replace_the_interacting_input(self):
        # The target varies with a * V. Refining the unrelated b + 6x
        # map must not give it more mass than the whole a map.
        predictions = []
        for n in (2, 17):
            x = np.linspace(0, 1, n)
            rows = [dict(id=f"{a}:{b}:{v}", maps=dict(a=[a, a], b=(b + 6*x).tolist()),
                         conditions={"V": v}, split="train", truth={"u": [a*v]*2})
                    for a in (-1, 1) for b in (-1, 1) for v in (-1, 1)]
            probe = dict(id="probe", maps=dict(a=[.5, .5], b=(.3 + 6*x).tolist()),
                         conditions={"V": .25}, grid={"x": [0, .25, .5, .75, 1]})
            rows.append(dict(probe, split="val", truth={"u": [.125]*5}))
            job = dict(grid={"x": [0, 1]}, units=dict(a="1", b="1", V="V"), targets={"u": "V"},
                       features=["a", "V", "b"], cases=rows,
                       map_grids=dict(first=dict(maps=["a"], grid={"x": [0, 1]}),
                                      second=dict(maps=["b"], grid={"x": x.tolist()})),
                       models=dict(net=dict(kind="coordinate", input_rank=1, input_basis="interaction",
                                            epochs=2, width=3)))
            run = self.root / f"density{n}"
            fit(self.write(job), run)
            predictions.append(Predictor(run).predict(probe)["fields"]["u"])
        np.testing.assert_allclose(*predictions, rtol=0, atol=1e-10)

    def test_even_operator_rescores_on_original_cells(self):
        options = dict(kind="uno", width=3, modes=2, epochs=1, lr=1e-30, center_field=["V"],
                       latent_grid=[3, 4], even_x=True, input_rank=3)
        self.job.update(physics=[], measure="axisymmetric", models={"cells": options})
        with self.assertRaisesRegex(ValueError, "cell centers"):
            audit(self.write(self.job))
        self.job["grid"] = dict(x=(np.arange(7) + .5).tolist(), x_edges=list(range(8)),
                                y=(np.arange(5) + .5).tolist(), y_edges=list(range(6)))
        with self.assertRaisesRegex(ValueError, "varying input map"):
            audit(self.write(self.job))
        for shift, row in enumerate(self.job["cases"]):
            v = row["conditions"]["V"]
            row["truth"]["u"] = (v + np.array(row["truth"]["u"])).tolist()
            row["maps"] = {"strip": np.roll(self.row["maps"]["strip"], shift, axis=1).tolist()}
        report = self.fit_job()
        val = self.job["cases"][-1]
        predictor = Predictor(self.run_dir)
        # Two training maps span one centered mode. The shifted validation
        # map would add a second independent direction if it leaked in.
        self.assertEqual(predictor.options["input_rank"], 1)
        prediction = predictor.predict({**self.row, "conditions": val["conditions"], "maps": val["maps"]})
        u = prediction["fields"]["u"][0]
        self.assertEqual(u.shape, (5, 7))
        expected = np.average(((u - val["truth"]["u"])**2).mean(0), weights=np.arange(1, 14, 2))
        self.assertAlmostEqual(expected**.5, report["models"]["cells"]["metrics"]["u"]["rmse"])
        # Same initialization and negligible update. Only the fitted reference
        # changes sign, so the half-difference isolates its extrapolation.
        probe = {**self.row, "conditions": {"V": 9}}
        positive = predictor.predict(probe)["fields"]["u"][0]
        expected = np.array(val["truth"]["u"]) * 9 / 7
        for row in self.job["cases"]:
            row["truth"]["u"] = (-np.array(row["truth"]["u"])).tolist()
        fit(self.write(self.job), self.root / "reverse")
        negative = Predictor(self.root / "reverse").predict(probe)["fields"]["u"][0]
        np.testing.assert_allclose((positive - negative) / 2, expected)
        options["center_field"] = ["strip"]
        with self.assertRaisesRegex(ValueError, "spatially constant"):
            audit(self.write(self.job))

    def test_log_operator_uses_physical_values_for_residuals_and_replay(self):
        for r in self.job["cases"]:
            r["truth"]["u"] = (np.array(r["truth"]["u"]) + 1).tolist()
        self.job["measure"] = "axisymmetric"
        options = dict(kind="uno", width=3, modes=2, epochs=2, log_targets=["u"],
                       center_field=True, loss_measure="points")
        self.job["models"] = {"single": options, "batch": dict(options, batch_size=2)}
        result = self.fit_job()
        scalar = Predictor(self.run_dir, "single").predict(self.row)
        model = Predictor(self.run_dir, "batch")
        batch = model.predict(self.row)
        u = batch["fields"]["u"]
        np.testing.assert_allclose(u, scalar["fields"]["u"], atol=1e-10)
        self.assertGreater(u.min(), 0)
        self.assertAlmostEqual(batch["physics"]["right"]["max_abs"], np.max(np.abs(u[0, :, -1] - 3)))
        # The supervised measure must not change the physical validation integral.
        row = self.job["cases"][-1]
        val = model.predict({**self.row, "conditions": row["conditions"]})
        square = (val["fields"]["u"][0] - row["truth"]["u"])**2
        annuli = np.diff(np.r_[0, (np.arange(6) + .5) / 6, 1]**2)
        rmse = np.sqrt(np.average(square @ annuli, weights=[1, 2, 2, 2, 1]))
        self.assertAlmostEqual(result["models"]["batch"]["metrics"]["u"]["rmse"], rmse)

    def test_weighted_pod_recovers_physical_projection_space(self):
        # Independent interval lengths, annular areas, and nonuniform cell volumes.
        x = [0, .2, 1]
        dx = [.1, .5, .4]
        rings = np.diff(np.array([0., .1, .6, 1.]) ** 2)
        volumes = np.multiply.outer([.125, .5, .375], np.tile(dx, (2, 1)))
        self._check_weighted_pod(dict(x=x), np.array(dx))
        self._check_weighted_pod(dict(x=x, y=[0, 1]), np.tile(rings, (2, 1)), "axisymmetric")
        self._check_weighted_pod(dict(x=x, y=[0, 1], z=[0, .25, 1]), volumes)

    def _check_weighted_pod(self, grid, weights, measure="cartesian"):
        snapshots = np.random.default_rng(33).normal(size=(5, *weights.shape))
        time = np.array([1 / 8, 1 / 2, 3 / 8, 1 / 2, 1 / 2]) / 2
        w = weights.ravel()
        flat = snapshots.reshape(5, -1)
        center = time @ flat
        weighted = np.sqrt(time[:, None]) * (flat - center) * np.sqrt(w)
        direction = np.linalg.svd(weighted, full_matrices=False)[2][0] / np.sqrt(w)
        row = {"id": "new", "times": [0, 1, 4], "conditions": {"V": 1},
               "maps": {"whole": np.ones(weights.shape).tolist()}}
        cases = [
            dict(row, id="a", split="train", truth={"u": snapshots[:3].tolist()}),
            dict(row, id="b", split="train", conditions={"V": 2}, times=[0, 1], truth={"u": snapshots[3:].tolist()}),
            dict(row, id="c", split="val", conditions={"V": 3}, truth={"u": (100 + snapshots[:3]).tolist()}),
        ]
        src = self.write(dict(
            grid=grid, measure=measure, masks={"u": "whole"}, targets={"u": "V"}, units={"V": "V", "whole": "1"},
            models={"pod": dict(kind="pod", rank=1, weighted=True, epochs=2)}, cases=cases,
        ))
        run = self.root / f"pod{len(grid)}"
        fit(src, run)
        value = Predictor(run).predict(row)["fields"]["u"].reshape(3, -1) - center
        projected = np.outer(value @ direction / (direction @ direction), direction)
        self.assertGreater(np.linalg.norm(value), 1e-6)
        np.testing.assert_allclose(value, projected, atol=1e-10)

    def test_multi_output_pod_keeps_physical_channels_after_json_sort(self):
        self.job["targets"] = {"u": "V", "T": "K"}
        self.job["models"] = {"basis": {"kind": "pod", "epochs": 2, "loss": "mae", "feature_weights": {}}}
        for row in self.job["cases"]:
            row["truth"]["T"] = np.full((5, 7), 300 + row["conditions"]["V"]).tolist()
        self.fit_job()
        first = Predictor(self.run_dir).predict(self.row)["fields"]
        self.assertAlmostEqual(float(np.ptp(first["T"])), 0)
        meta = self.run_dir / "model.json"
        saved = json.loads(meta.read_text())
        self.assertNotIn("loss", saved["models"]["basis"])
        self.assertNotIn("epochs", saved["models"]["basis"])
        # A training loss can be retired without changing the predictor.
        saved["models"]["basis"]["loss"] = "retired"
        meta.write_text(json.dumps(saved, sort_keys=True))
        other = Predictor(self.run_dir).predict(self.row)["fields"]
        for key in first:
            np.testing.assert_array_equal(first[key], other[key])
        saved["models"]["basis"]["features"].reverse()
        meta.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "feature order"):
            Predictor(self.run_dir)
        self.job["models"]["basis"]["loss"] = "retired"
        with self.assertRaisesRegex(ValueError, "unknown loss"):
            audit(self.write(self.job))

    def test_frame_models_and_causal_history_on_spatial_grids(self):
        def request(first, last):
            return {
                "id": "probe",
                "times": [0, .5, 2],
                "signals": {
                    "a": {"unit": "V", "time": [0, .5, 2], "value": [first, 0, last]},
                },
            }

        for ndim in (1, 2, 3):
            shape = (3, 4, 7)[-ndim:]
            grid = {}
            for axis, n in zip("xyz", reversed(shape)):
                grid[axis] = (np.arange(n) + .5).tolist()
                grid[axis + "_edges"] = list(range(n + 1))
            models = {
                "gru": {},
                "film_unet": {"condition": ["a.value"]},
                "fno": {"modes": [1, 2, 3][-ndim:], "center_field": ["a.value"]},
                "uno": {"padding": 1, "latent_grid": [2, 3, 5][-ndim:], "even_x": True},
            }
            src = self.write({
                "grid": grid, "targets": {"u": "V"},
                "models": {k: dict(v, kind=k, features=["a.value"], width=3, epochs=1)
                           for k, v in models.items()},
                "cases": [
                    dict(request(i, i + 1), id=str(i), split=part,
                         truth={"u": np.full((3, *shape), i).tolist()})
                    for i, part in enumerate(["train", "train", "val"])
                ],
            })
            run = self.root / f"grid{ndim}"
            fit(src, run)
            for kind in models:
                predictor = Predictor(run, kind)

                def probe(a, b):
                    return predictor.predict(request(a, b))["fields"]["u"]

                base = probe(1, 0)
                self.assertEqual(base.shape, (3, *shape))
                np.testing.assert_allclose(base[:2], probe(1, 2)[:2])
                # Identical current input. Only a recurrent state can retain the earlier value.
                if kind == "gru":
                    self.assertGreater(abs(base[1] - probe(0, 0)[1]).max(), 1e-8)
                else:
                    np.testing.assert_allclose(base[1], probe(0, 0)[1])
                np.testing.assert_allclose(base, probe(1, 0))

    def test_invalid_grid_is_rejected_before_training(self):
        self.job["grid"]["x"][1] = 0.12
        self.job["models"] = {"trial": {"kind": "uno", "epochs": 1}}
        src = self.write(self.job)
        with self.assertRaisesRegex(ValueError, "uniform"):
            audit(src)
        with self.assertRaisesRegex(ValueError, "uniform"):
            fit(src, self.run_dir)
