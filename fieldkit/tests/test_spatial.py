"""Public training and replay at real spatial positions and physical times."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pl_field import Predictor, audit, confirm, features, fit, measure, run_prediction, score, search


class SpatialFields(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, name, data):
        path = self.root / (name + ".json")
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_volume_features_and_drive_on_a_separate_grid(self):
        grid = dict(x=[0, .5, 1], y=[0, 1], z=[0, .5, 1])
        plate = dict(x=[0, 1], y=[0, 1])
        source = dict(grid=grid, geometry=["geom_sdf", "geom_port_P", "geom_bc_T"])
        surface = dict(origin=[0, 0, .25], basis=[[1, 0, 0], [0, 1, 0]])

        def case(i, z):
            part = dict(shape="box", size=[.5]*3, center=[.5, 0, z], terminal="P", boundary={"T": 300})
            return dict(id=str(i), geometry=dict(parts={"p": part}, terminals={"P": 0}),
                        times=[0, 1], signals={"rf": dict(time=[0, 1], value=[2, 3], unit="W")})

        config = dict(grid=plate, surface=surface, geometry_units={"bc_T": "K"},
                      drives={"P": "rf"}, map_grids={"body": source}, targets={"T": "K"},
                      models={"m": dict(kind="mlp", features=["drive_P", "geom_sdf"], width=4, epochs=2)},
                      cases=[dict(case(i, z), split=split, truth={"T": np.full((2, 2, 2), 300+z).tolist()})
                             for i, (z, split) in enumerate([(.25, "train"), (.75, "train"), (.5, "val")])])
        task = self.write("task", config)
        out = self.root / "raw"
        report = features(task, out)
        with np.load(out / report["cases"][2]["file"]) as values:
            self.assertEqual(values["geom_sdf"].shape, (2, 3, 2, 3))
            self.assertAlmostEqual(values["geom_sdf"][0, 1, 0, 1], -.25)
            np.testing.assert_allclose(values["drive_P"][:, 1, 0, 1], [2, 3])
            self.assertNotIn("geom_exposure", values)
        run = self.root / "run"
        fit(task, run)
        probe = case(3, .5)
        predictor = Predictor(run)
        result = predictor.predict(probe)["fields"]["T"]
        # The port is an intermediate, not an additional model input. Reusing
        # the same assembly for a new request must respect the new columns.
        inputs = predictor.sample(probe, share=True, extra_inputs=()).raw
        self.assertEqual({k for k in inputs if k.startswith("geom_")}, {"geom_sdf"})
        np.testing.assert_allclose(inputs["drive_P"][:, 1, 0, 1], [2, 3])
        with_boundary = predictor.sample(probe, share=True, extra_inputs=["geom_bc_T"]).raw
        self.assertAlmostEqual(float(with_boundary["geom_bc_T"][0, 1, 0, 1]), 300 / 1.25**2)
        predictor.sample(probe).raw["geom_sdf"][0, 0, 0, 0] = 100.
        np.testing.assert_array_equal(result, predictor.predict(probe)["fields"]["T"])
        self.assertEqual(result.shape, (2, 2, 2))
        pred = self.root / "pred"
        index = run_prediction(run, self.write("probe", dict(cases=[probe], save_inputs=["geom_bc_T"])), pred)
        with np.load(pred / index["cases"][0]["support"]) as support:
            np.testing.assert_array_equal(support["geom_bc_T"], with_boundary["geom_bc_T"][0])
        with np.load(pred / index["cases"][0]["file"]) as values:
            np.testing.assert_array_equal(result, values["T"])
        probe["geometry"]["parts"]["p"]["boundary"]["T"] = "invalid"
        with self.assertRaisesRegex(ValueError, "T must be a finite number"):
            predictor.predict(probe)
        for bad, reason in (
            (dict(geometry_units={}), "geometry_units"),
            (dict(units={"geom_sdf": "m"}), "distinct declared maps"),
            (dict(map_grids={"body": dict(source, geometry=["geom_sdf"])}), "geom_port_P"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                audit(self.write("bad", dict(config, **bad)))

    def test_changes_use_independent_base_and_matching_loads(self):
        def row(name, h):
            part = dict(shape="box", center=[.25, .25, h], size=[.25]*3)
            return dict(id=name, geometry=dict(parts={"heater": part}))

        job = dict(grid={"x": [0, 1], "y": [0, 1]}, targets={"T": "K"},
                   surface=dict(origin=[0]*3, basis=[[1, 0, 0], [0, 1, 0]]),
                   models={"m": dict(kind="mlp", features=["geom_sdf"], epochs=2)},
                   cases=[dict(row(str(i), h), split=split, truth={"T": [[300+h]*2]*2})
                          for i, (h, split) in enumerate([(.25, "train"), (1., "train"), (.5, "val")])])
        run, design = self.root / "run", self.root / "design"
        fit(self.write("fit", job), run)
        plan = dict(cases=[row("probe", .4)], variables={"geometry.parts.heater.center.2": [.4, .7]},
                    objectives=[dict(field="T", spatial="mean", goal="min")])
        result = search(run, self.write("plan", plan), design)
        base, changed = result["candidates"]
        self.assertTrue(changed["model_input_changed"])
        key = changed["cases"][0]
        obs = "objectives.0"
        predicted = changed["loads"][key][obs]["delta"]
        self.assertAlmostEqual(predicted, changed["score"] - base["score"])
        refs = json.loads((design / "requests.json").read_bytes())
        refs["targets"] = {"T": "K"}
        refs["provenance"] = {}
        for r in refs["cases"]:
            z = r["geometry"]["parts"]["heater"]["center"][2]
            r["truth"] = {"T": [[300 + z]*2]*2}
            refs["provenance"][r["id"]] = dict(source="linear reference", derived_from_prediction=False,
                                                used_for_training_or_tuning=False)
        checked = confirm(design, self.write("refs", refs), self.root / "checked")
        point = checked["candidates"][1]["loads"][key][obs]
        self.assertEqual(point["unit"], "K")
        self.assertAlmostEqual(point["delta"], .3)
        self.assertAlmostEqual(point["delta_error"], predicted - .3)
        refs["provenance"][base["cases"][0]]["used_for_training_or_tuning"] = True
        mixed = confirm(design, self.write("mixed", refs), self.root / "mixed")
        self.assertNotIn("delta", mixed["candidates"][1]["loads"][key][obs])

    def test_coordinate_queries_follow_case_grid_in_saved_results(self):
        def row(p, split, x):
            return dict(id=split+str(p), conditions={"p": p}, grid={"x": x},
                        split=split, truth={"T": [p + a for a in x]})

        job = dict(grid=dict(x=[0, .5, 1]), targets={"T": "K"}, units={"p": "K"},
                   cases=[row(1, "train", [0, .5, 1]), row(3, "train", [0, .25, .5, 1]),
                          row(2, "val", [0, 1])],
                   models={"net": dict(kind="coordinate", width=4, epochs=2, batch_size=2)})
        run = self.root / "run"
        fit(self.write("config", job), run)
        probe = dict(id="q", conditions={"p": 2}, grid={"x": [0, .25, .5, .75, 1]})
        p = Predictor(run)
        result = p.predict(probe)
        np.testing.assert_allclose(result["fields"]["T"][:, ::2],
                                   p.predict(dict(id="q", conditions={"p": 2}))["fields"]["T"])
        saved = self.root / "saved"
        run_prediction(run, self.write("new", dict(cases=[probe])), saved)
        query = dict(observations={"line": {"field": "T", "spatial": "profile", "unit": "K"}})
        measurement = measure(saved, self.write("obs", query), self.root / "obs")
        self.assertEqual(measurement["case_grids"]["q"], probe["grid"])
        report = measurement["cases"]["q"]["line"]
        np.testing.assert_allclose(report["values"][0]["value"], result["fields"]["T"][0])
        ref = dict(probe, truth={"T": [2, 2.25, 2.5, 2.75, 3]})
        ref["grid"] = {"x": [0, .1, .5, .75, 1]}
        with self.assertRaisesRegex(ValueError, "changed conditions"):
            score(saved, self.write("wrong", dict(cases=[ref])), self.root / "wrong")
        for kind in ("fno", "mlp"):
            job["models"] = {"net": dict(kind=kind)}
            with self.assertRaisesRegex(ValueError, "case grid"):
                audit(self.write("unsupported", job))

    def test_one_signal_and_a_fixed_input_line_are_independent_of_output_resolution(self):
        def row(p):
            return dict(id=str(p), times=[1e9 + .1, 1e9 + .5], maps={"Q": [1, 2]},
                        signals={"u": dict(time=[1e9], value=[p], unit="W")})

        # The default window is below clock resolution. Every model overrides it.
        job = dict(grid=dict(x=[0, .2, 1], y=[0, 1]), targets={"T": "K"}, units={"Q": "K/s"},
                   map_grids={"line": dict(maps=["Q"], grid={"x": [0, 1]})},
                   signal_options=dict(windows=[1e-9]), features=["Q", "u.mean_0.000000001s"],
                   models={kind: dict(kind=kind, features=["Q", "u.value"], width=4, epochs=1)
                           for kind in ("coordinate", "deeponet", "cnn_deeponet")},
                   cases=[dict(row(p), split=part, truth={"T": np.full((2, 2, 3), 300+p).tolist()})
                          for p, part in [(1, "train"), (3, "train"), (2, "val")]])
        fit(self.write("train", job), self.root / "run")
        grid = dict(x=[0, .1, .2, 1], y=[0, .5, 1])
        q = [[x, y] for y in grid["y"] for x in grid["x"]]
        for kind in job["models"]:
            with self.subTest(kind=kind):
                p = Predictor(self.root / "run", kind)
                changed = p.predict(dict(row(2), grid=grid))["fields"]["T"]
                np.testing.assert_allclose(changed.reshape(2, -1)[:, ::-2], p.query(row(2), q[::-2])["fields"]["T"])
        p = Predictor(self.root / "run", "coordinate")
        late = row(2)
        mean = {"mean": dict(field="T", spatial="mean")}
        measured = p.predict(late, observations=mean, physics=[dict(name="t", expr="T-300", unit="K")])
        np.testing.assert_array_equal(measured["fields"]["T"], p.predict(late)["fields"]["T"])
        with self.assertRaisesRegex(ValueError, "clock resolution"):
            p.predict(late, physics=[dict(name="q", expr='input("u.mean_0.000000001s")', unit="W")])

    def test_axisymmetric_input_has_its_own_measure(self):
        # Radial control volumes at r=0, .5, 1 have weights 1:8:7.
        source = dict(grid=dict(x=[0, .5, 1], y=[0, 1]), maps=["Q"], measure="axisymmetric")
        cases = [dict(id=str(a), split=part, maps=dict(Q=[[0, a/2, a]]*2), truth=dict(T=[300, 300+a]))
                 for a, part in [(1, "train"), (2, "train"), (4, "val")]]
        job = dict(grid=dict(x=[0, 1]), map_grids=dict(body=source), units={"Q": "W"}, targets={"T": "K"},
                   models=dict(net=dict(kind="coordinate", width=4, epochs=1, input_rank=1)), cases=cases)
        fit(self.write("train", job), self.root / "run")
        p = Predictor(self.root / "run")
        self.assertAlmostEqual(p.stats["in_mean"].item(), 1.5 * (8 * .5 + 7) / 16)
        result = p.predict(dict(id="q", maps=cases[-1]["maps"]))
        self.assertEqual(result["measure"], "cartesian")
        self.assertEqual(result["outside"], ["Q"])
        source["grid"]["x"][0] = -.1
        with self.assertRaisesRegex(ValueError, "radius"):
            audit(self.write("negative", job))

    def test_late_labels_match_only_requested_frames_but_check_initial_maps(self):
        def case(p):
            return dict(id=str(p), origin_time=0, times=[1, 2],
                        maps=dict(Q=[[0, 0], [p, p], [2*p, 2*p]], T0=[300, 300]))

        task = dict(grid=dict(x=[0, 1]), units={"Q": "K/s", "T0": "K"}, targets={"T": "K"},
                    physics=[dict(name="start", expr="T-T0", region="initial", unit="K", weight=.1)],
                    models=dict(net=dict(kind="mlp", epochs=1)),
                    cases=[dict(case(p), split=part, truth={"T": [[300+p]*2, [300+2*p]*2]})
                           for p, part in [(1, "train"), (3, "train"), (2, "val")]])
        run, folder = self.root / "run", self.root / "forecast"
        fit(self.write("train", task), run)
        probe = case(2)
        movie = case(2)
        movie["maps"]["T0"] = [[300, 300]] * 3
        p = Predictor(run)
        self.assertEqual(p.predict(movie)["input_history"], "known")
        movie["maps"]["T0"][1] = [301, 300]
        self.assertEqual(p.predict(movie)["input_history"], "new")
        run_prediction(run, self.write("probe", dict(cases=[probe])), folder)
        ref = dict(probe, truth=task["cases"][-1]["truth"])
        matched = score(folder, self.write("ref", dict(cases=[ref])), self.root / "score")
        self.assertEqual(matched["metrics"]["T"]["count"], 4)
        ref["maps"]["Q"][0][0] = 9
        with self.assertRaisesRegex(ValueError, "changed"):
            score(folder, self.write("altered", dict(cases=[ref])), self.root / "reject")

    def test_forecast_scores_initial_at_origin_and_hides_late_samples(self):
        def case(p):
            signal = dict(unit="K", kind="observed", time=[-1., -.1, .05], arrival=[-.8, .01, .06],
                          value=[p, 40, 50])
            return dict(id=str(p), times=[.1, .5], origin_time=0.,
                        signals={"sensor": signal}, maps={"T0": [p, p + 1], "Q": [[0, 0], [1, 1]]},
                        map_times={"Q": [0., 1.]})

        term = dict(name="start", expr="T-T0", region="initial", unit="K", weight=.1)
        job = dict(grid=dict(x=[0, 1]), units={"T0": "K", "Q": "K/s"}, targets={"T": "K"},
                   physics=[term], models=dict(net=dict(kind="unet", width=3, epochs=2)),
                   cases=[dict(case(p), split=part, truth={"T": [[p, None], [p + .5, p + 1.5]]})
                          for p, part in [(1, "train"), (4, "train"), (2, "val")]])
        run = self.root / "run"
        fit(self.write("train", job), run)
        p = Predictor(run)
        probe = case(3)
        future = p.predict(probe)
        self.assertEqual(future["times"], [.1, .5])
        self.assertEqual(future["physics_times"], [0., .1, .5])
        self.assertEqual(future["fields"]["T"].shape, (2, 2))
        probe["signals"]["sensor"] = dict(unit="K", kind="observed", time=[-1.], arrival=[-.8], value=[3])
        all_times = p.predict(dict(probe, times=[0., .1, .5]))
        np.testing.assert_array_equal(future["fields"]["T"], all_times["fields"]["T"][1:])
        error = all_times["fields"]["T"][0] - [3, 4]
        self.assertAlmostEqual(future["physics"]["start"]["rms"], np.sqrt(np.mean(error**2)))
        with self.assertRaisesRegex(ValueError, "map_times"):
            p.predict(dict(probe, map_times={"Q": [.1, 1.]}))
        with self.assertRaisesRegex(ValueError, "origin_time"):
            p.predict(dict(probe, origin_time=.05))

        # A saved trajectory can lack the internal initial sample required by dt.
        terms = [dict(name="rate", expr="dt(T)", unit="K/s", time=[.5, .5])]
        config = self.write("check", dict(physics=terms))
        for tag, times in (("short", [.1, .5]), ("full", [0., .1, .5]), ("later", [.1, .3, .5])):
            req = dict(cases=[dict(probe, times=times)], physics=terms)
            saved = self.root / tag
            entry = run_prediction(run, self.write("probe", req), saved)["cases"][0]
            rate = entry["physics"]["rate"]["rms"]
            if tag == "short":
                with self.assertRaisesRegex(ValueError, "origin_time"):
                    measure(saved, config, self.root / "incomplete")
                field, clock = all_times["fields"]["T"], all_times["times"]
            else:
                obs = measure(saved, config, self.root / ("check_" + tag))
                self.assertEqual(obs["physics"]["3"]["rate"]["rms"], rate)
                with np.load(saved / entry["file"]) as values:
                    field, clock = values["T"], times
            slope = np.gradient(field, clock, axis=0, edge_order=2)[-1]
            self.assertAlmostEqual(rate, np.sqrt(np.mean(slope**2)))

    def test_forecast_clock_is_independent_of_diagnostics(self):
        times = [.2, .7, 1.1]
        rows = [dict(id=str(p), times=times, origin_time=0., conditions={"T0": p}, split=part,
                     truth={"T": [[[p+t]*2]*2 for t in times]})
                for p, part in [(290, "train"), (310, "train"), (305, "val")]]
        job = dict(grid=dict(x=[0, 1], y=[0, 1]), units={"T0": "K"}, targets={"T": "K"},
                   models=dict(gru=dict(kind="gru", width=3, epochs=1),
                               pod=dict(kind="pod", weighted=True, rank=1, epochs=1)), cases=rows)
        ic = dict(name="start", expr="T-T0", region="initial", unit="K", weight=0.)
        probe = dict(id="q", times=times, origin_time=0., conditions={"T0": 302})
        expected = {}
        for name, terms in [("base", []), ("check", [ic]), ("empty", [dict(ic, optional=True, time=[.7, 1.1])])]:
            fit(self.write(name, dict(job, physics=terms)), self.root / name)
            for label in job["models"]:
                model = Predictor(self.root / name, label)
                result = model.predict(probe)
                self.assertEqual(result["times"], times)
                self.assertEqual(result["physics_times"], [0., *times])
                # Integral mean of t on the actual training interval.
                self.assertAlmostEqual(float(model.stats["in_mean"][-1]), .55 if label == "gru" else .65)
                if name == "base":
                    expected[label] = model.predict(dict(probe, times=[0., *times]))["fields"]["T"][1:]
                np.testing.assert_array_equal(result["fields"]["T"], expected[label])

    def test_projected_maps_keep_commands_and_ignore_only_the_unused_origin(self):
        def case(i, a, command):
            m = [a, -a]
            return dict(id=str(i), times=[1, 2], origin_time=0, maps={"a": m, "b": m[::-1]},
                        signals={"u": dict(time=[0, 1, 2], value=[100*a, command, command], unit="V")})

        rows = [dict(case(i, a, v), split="train" if i < 4 else "val",
                     truth={"T": [[300 + v] * 2] * 2})
                for i, (a, v) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1), (0, 0)])]
        job = dict(grid={"x": [0, 1]}, cases=rows, units={"a": "1", "b": "1"}, targets={"T": "K"},
                   models={"net": dict(kind="coordinate", input_rank=1, width=5, epochs=2)})
        task = self.write("train", job)
        report = audit(task)["models"]["net"]
        self.assertEqual(report["projected"], ["a", "b"])
        self.assertEqual(report["scalar_inputs"], ["u.value"])
        fit(task, self.root / "run")
        p = Predictor(self.root / "run")
        probe = case("probe", .5, 1)
        self.assertEqual(p.predict(case("far", .5, 10))["outside"], ["u.value"])
        self.assertFalse(np.array_equal(p.predict(probe)["fields"]["T"],
                                        p.predict(case("other", .5, -1))["fields"]["T"]))
        plan = dict(cases=[probe], fixed_maps=True, variables={"signals.u.value.0": [50., -50.]},
                    objectives=[dict(field="T", spatial="mean", unit="K", time="max", goal="min")])
        result = search(self.root / "run", self.write("plan", plan), self.root / "search")
        self.assertEqual(result["candidates"][1]["status"], "indistinguishable")

    def test_elapsed_time_distinguishes_identical_query_times(self):
        def case(origin):
            return dict(id=str(origin), times=[1., 1.5], origin_time=origin, conditions={"T0": 300.})

        rows = [dict(case(a), split=part, truth={"T": [[300 + 4*(t-a)] * 2 for t in (1., 1.5)]})
                for a, part in [(0., "train"), (.5, "train"), (.25, "val")]]
        job = dict(grid=dict(x=[0., 1.]), units={"T0": "K"}, targets={"T": "K"}, cases=rows,
                   forecast_start="first_query", models={"net": dict(kind="coordinate", width=5, epochs=3)})
        path = self.write("train", job)
        info = audit(path)["models"]["net"]
        self.assertEqual(info["range_order"], ["T0", "t", "elapsed"])
        self.assertEqual((info["training_min"][-1], info["training_max"][-1]), (.5, 1.5))
        fit(path, self.root / "run")
        p = Predictor(self.root / "run")
        a, b = [p.predict(case(origin))["fields"]["T"] for origin in (0., .5)]
        self.assertGreater(np.abs(a - b).max(), 1e-6)
        with self.assertRaisesRegex(ValueError, "origin_time"):
            p.predict(case(0.), physics=[dict(name="ic", expr="T-T0", region="initial", unit="K")])

    def test_surface_in_physical_units_and_independent_point_queries(self):
        def case(n):
            return dict(id=str(n), conditions={"power": n},
                        maps={"T0": np.full((2, 2, 2), n).tolist(), "Q": [n, n + 1]})

        grid = dict(x=[0, .5, 1], y=[0, 1], order="xy")
        surface = dict(origin=[0, 0, .375], basis=[[1, 0, 0], [0, 1, 0]])
        sources = dict(cube=dict(grid=dict(x=[0, 1], y=[0, 1], z=[0, 1]), maps=["T0"]),
                       probe=dict(points=[[0, 0, 0], [0, .5, 1]], weights=[1, 2], maps=["Q"]))
        net = dict(kind="coordinate", width=5, epochs=2, log_targets=["T"])
        job = dict(grid=grid, surface=surface, map_grids=sources, targets={"T": "K"},
                   units={"power": "W", "T0": "K", "Q": "K/s"},
                   models=dict(direct=net, via=dict(net, volume_grid="cube", input_rank=1)),
                   cases=[dict(case(n), split=part, truth={"T": [[n, 2*n]] * 3})
                          for n, part in [(1, "train"), (6, "train"), (2, "val")]])
        run = self.root / "run"
        fit(self.write("train", job), run)
        row = case(4)
        via = Predictor(run, "via")
        plane = via.predict(row)
        self.assertEqual(plane["grid"]["order"], "yx")
        self.assertEqual(plane["fields"]["T"].shape, (1, 2, 3))
        points = [[0, 1, 0], [0, 1, 1]]
        values = via.query(row, points)
        self.assertTrue(values["internal_volume"])
        bottom, top = values["fields"]["T"][0]
        self.assertAlmostEqual(plane["fields"]["T"][0, 1, 0], .625*bottom + .375*top)
        self.assertAlmostEqual(via.query(row, points[:1])["fields"]["T"][0, 0], bottom)
        direct = Predictor(run, "direct")
        self.assertAlmostEqual(direct.query(row, [[0, 1]])["fields"]["T"][0, 0],
                               direct.predict(row)["fields"]["T"][0, 1, 0])
        with self.assertRaisesRegex(ValueError, "physical positions"):
            direct.query(row, points)
        with self.assertRaisesRegex(ValueError, "outside grid"):
            via.query(row, [[0, 0, 1.1]])
        saved = self.root / "saved"
        run_prediction(run, self.write("new", dict(cases=[row])), saved, model="via")
        labels = dict(row, truth={"T": plane["fields"]["T"][0].T.tolist()})
        report = score(saved, self.write("later", dict(cases=[labels], surface=surface)), self.root / "score")
        self.assertTrue(report["surface_checked"])
        self.assertEqual(report["metrics"]["T"]["rmse"], 0.)
        self.assertEqual(report["volume_grid"], "cube")
        self.assertEqual(report["surface"], surface)
        with self.assertRaisesRegex(ValueError, "separate map grids"):
            audit(self.write("bad", dict(job, models={"net": dict(kind="unet")})))
        with self.assertRaisesRegex(ValueError, "one input grid"):
            audit(self.write("probes", dict(job, models={"net": dict(kind="cnn_deeponet", features=["Q"])})))
        surface["origin"][2] = 2
        with self.assertRaisesRegex(ValueError, "surface"):
            score(saved, self.write("offset", dict(cases=[labels], surface=surface)), self.root / "wrong")
        with self.assertRaisesRegex(ValueError, "outside grid"):
            audit(self.write("outside", job))
