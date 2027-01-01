"""Public operations: a case is an entire trajectory, never a row of pixels."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pl_field import Predictor, audit, confirm, cross_validate, fit, measure, run_prediction, score, search, training_usage


class PublicWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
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

    def test_cv_keeps_test_sealed_and_does_not_score_a_partial_procedure(self):
        # Both training fields are constant 1 K. Group mean squared errors are 1, 5 and 25.
        rows = [dict(id=str(i), split="train", group=g, conditions={"p": i, "q": i**2}, truth={"T": [t, t]})
                for i, (g, t) in enumerate(zip("abCDDE", [1, 1, 2, 2, 4, 6]))]
        rows.append(dict(id="held", split="test", conditions={"p": 6, "q": 36}, truth="unopened.npz"))
        # The second candidate needs a different input view of the same outer cases.
        models = dict(pair=dict(kind="rbf", features=["q", "p"]), r=dict(kind="rbf", features=["p"]))
        task = dict(self.job, grid={"x": [0, 1]}, units={"p": "W", "q": "1"}, cases=rows, models=models)
        folds = [dict(val=["5"], outer=["2", "3", "4"]), dict(val=["2", "3", "4"], outer=["5"])]
        plan = dict(mode="compare", average="group", folds=folds)
        result = cross_validate(self.write("data", task), self.write("plan", plan), self.root / "cv")
        self.assertEqual(result["recommended"], "pair")
        first = json.loads((self.root / "cv/fold-1.json").read_text())
        for label in models:
            self.assertAlmostEqual(result["results"][label]["score"], np.sqrt(31 / 3))
            self.assertAlmostEqual(first["outer"][label]["metrics"]["T"]["rmse"], np.sqrt(3))
        task["models"] = {"r": models["r"]}
        task["selection"] = {"max_rmse": {"T": 2}}
        plan["mode"] = "procedure"
        result = cross_validate(self.write("data", task), self.write("plan", plan), self.root / "procedure")
        procedure = result["results"]["procedure"]
        self.assertNotIn("recommended", result)
        self.assertIsNone(procedure["score"])
        self.assertEqual(procedure["assessed_cases"], 1)
        self.assertNotIn("rmse T", procedure["unmet"])

    def test_model_labels_cannot_collide_with_output_paths(self):
        for names in (("model.json",), ("Summary.json",), ("Trial", "trial")):
            src = self.write("labels.json", dict(self.job, models=dict.fromkeys(names, {"kind": "mlp"})))
            with self.assertRaisesRegex(ValueError, "distinct output paths"):
                audit(src)
            with self.assertRaisesRegex(ValueError, "distinct output paths"):
                fit(src, self.root / "run")
            self.assertFalse((self.root / "run").exists())

    def test_map_only_holdout_and_pairing(self):
        rows = []
        for i, part in enumerate(["train", "train", "val", "test"]):
            a = np.arange(9).reshape(3, 3) + i
            rows.append(dict(id=str(i), split=part, maps={"k": a.tolist()}, truth=f"{i}.npz"))
            if part != "test":
                np.savez(self.root / f"{i}.npz", T=a + 300)
        peak = dict(field="T", spatial="max")
        self.job.update(cases=rows, units={"k": "W/(m K)"},
                        selection={"observations": {"peak": dict(peak, unit="K", max_abs=100)}})
        src = self.write("fit.json", self.job)
        run = self.root / "run"
        fit(src, run)
        # Even after copying and renaming, a prediction is not an independent label.
        query = dict(cases=[dict(id=r["id"], maps=r["maps"]) for r in rows[2:]])
        generated = self.root / "generated"
        entries = run_prediction(run, self.write("probe.json", query), generated)["cases"]
        self.assertEqual([e["input_history"] for e in entries], ["known", "new"])  # val vs untouched test
        # Equal arrays at moved input nodes describe different physical maps.
        same = dict(query["cases"][0], grid=self.job["grid"])
        shifted = dict(same, id="shifted", grid=dict(self.job["grid"], x=[0., .05, .2]))
        predictor = Predictor(run)
        self.assertEqual([predictor.predict(r)["input_history"] for r in (same, shifted)], ["known", "new"])
        with_time = dict(same, maps={"k": [same["maps"]["k"]]})
        self.assertEqual(predictor.predict(with_time)["input_history"], "known")
        index = json.loads((generated / "index.json").read_bytes())
        self.assertEqual(training_usage(index, [same, shifted], src), {"2": True, "shifted": False})
        for row, entry in zip(rows[2:], entries, strict=True):
            (self.root / row["truth"]).write_bytes((generated / entry["file"]).read_bytes())
        with self.assertRaisesRegex(ValueError, "prediction NPZ"):
            audit(src)
        with self.assertRaisesRegex(ValueError, "prediction NPZ"):
            run_prediction(run, src, self.root / "self-test", test=True)
        np.savez(self.root / "3.npz", T=np.arange(9).reshape(3, 3) + 303)
        result = run_prediction(run, src, self.root / "held", test=True)
        self.assertEqual(result["metrics"]["T"]["count"], 9)
        ref = self.write("held.json", dict(cases=[rows[-1]], observations={"peak": peak}))
        paired = score(self.root / "held", ref, self.root / "paired-held")
        self.assertEqual(result["metrics"], paired["metrics"])
        self.assertEqual(result["observation_errors"], paired["observation_errors"])
        self.assertEqual(paired["independent_observation_errors"], {})
        self.assertEqual(paired["observation_errors"]["peak"]["unit"], "K")
        for wrong, reason in (("./0.npz", "shared label"), ("other.npz", "original label paths")):
            rows[-1]["truth"] = wrong
            with self.assertRaisesRegex(ValueError, reason):
                run_prediction(run, self.write("wrong.json", self.job), self.root / "bad", test=True)
        rows[-1]["truth"] = "3.npz"
        rows[-1]["maps"]["k"][0][0] = 999
        with self.assertRaisesRegex(ValueError, "split"):
            run_prediction(run, self.write("altered.json", self.job), self.root / "bad", test=True)
        first = dict(id="a", maps=rows[0]["maps"])
        second = dict(id="b", maps=rows[1]["maps"])
        pred = predictor.predict(first)["fields"]["T"]
        self.assertEqual(pred.shape, (1, 3, 3))
        folder = self.root / "new"
        report = run_prediction(run, self.write("req.json", {"cases": [second, first]}), folder)
        b, a = report["cases"]
        self.assertEqual((b["id"], a["id"]), ("b", "a"))
        with np.load(folder / a["file"]) as z:
            np.testing.assert_array_equal(pred, z["T"])
        labels = dict(first, truth={"T": (pred + 2).tolist()})
        paired = score(folder, self.write("truth.json", {"cases": [labels]}), self.root / "metrics")
        self.assertAlmostEqual(paired["metrics"]["T"]["rmse"], 2)
        self.assertEqual(paired["unmatched"], ["b"])
        self.assertEqual(paired["provenance"]["a"]["status"], "unknown")
        self.assertFalse(paired["independent_metrics"])
        support = folder / a["support"]
        original = support.read_bytes()
        np.savez(support, k=second["maps"]["k"])
        with self.assertRaisesRegex(ValueError, "saved support"):
            score(folder, self.root / "truth.json", self.root / "swapped")
        rules = self.write("measure.json", dict(observations={"peak": peak}))
        with self.assertRaisesRegex(ValueError, "saved support"):
            measure(folder, rules, self.root / "bad-support")
        support.write_bytes(original)
        field = folder / a["file"]
        original = field.read_bytes()
        field.write_bytes((folder / b["file"]).read_bytes())
        with self.assertRaisesRegex(ValueError, "saved file"):
            measure(folder, rules, self.root / "bad-field")
        field.write_bytes(original)
        labels["maps"] = second["maps"]
        with self.assertRaisesRegex(ValueError, "changed"):
            score(folder, self.write("wrong.json", {"cases": [labels]}), self.root / "wrong")
        np.savez(self.root / "complex.npz", k=np.array(first["maps"]["k"]) + 1j)
        with self.assertRaisesRegex(ValueError, "real"):
            predictor.predict({"id": "a", "maps": "complex.npz"}, root=self.root)

    def test_history_matches_undirected_links_and_detects_wrong_split(self):
        def row(d):
            parts = {k: dict(shape="box", size=[.04, .04], center=[x, .1])
                     for k, x in (("left", 0), ("right", d))}
            return dict(id=str(d), geometry=dict(parts=parts, links=[dict(a="left", b="right", weight=1)]),
                        times=[0], signals={"rf": dict(time=[0, 1], value=[1, 0], unit="W")})

        self.job.update(geometry_units={"link": "1"}, models={"m": dict(kind="mlp", epochs=1, features=["geom_sdf"])},
                        cases=[dict(row(d), split=k, truth={"T": np.full((3, 3), 300+d).tolist()})
                               for d, k in ((.1, "train"), (.2, "train"), (.15, "val"))])
        src = self.write("train.json", self.job)
        fit(src, self.root / "run")
        loads = [dict(row(d), id="new"+str(i)) for i, d in enumerate((.1, .15, .18))]
        for case in loads:
            case["geometry"].update(bounds=[-.1, 0, .3, .2], min_gap=.01)
            case["geometry"]["links"][0].update(a="right", b="left", min_gap=.02, max_gap=.2)
        plan = dict(cases=loads, objectives=[dict(field="T", unit="K", spatial="mean", goal="min")])
        search(self.root / "run", self.write("plan.json", plan), self.root / "design")
        index = json.loads((self.root / "design/index.json").read_bytes())
        requests = json.loads((self.root / "design/requests.json").read_bytes())["cases"]
        refs = self.write("measured.json", dict(
            targets={"T": "K"},
            cases=[dict(r, truth={"T": np.full((3, 3), 302.).tolist()}) for r in reversed(requests)],
            provenance={r["id"]: dict(source="new measurement", derived_from_prediction=False,
                                      used_for_training_or_tuning=False) for r in requests}))
        for operation in (score, confirm):
            result = operation(self.root / "design", refs, self.root / operation.__name__)
            self.assertEqual(result["independent_input_history"], {"known": 2, "new": 1})
            self.assertEqual(result["independent_metrics"]["T"]["cases"], 3)
            self.assertEqual(result["new_input_metrics"]["T"]["cases"], 1)
        self.assertEqual(result["confirmation_counts"], {"complete": 1})
        for r in requests:
            r["signals"]["rf"]["kind"] = "command"
            r["geometry"]["parts"]["left"]["angle_deg"] = 0
            r["geometry"]["links"][0]["contact"] = False
        requests[0].update(grid=self.job["grid"], conditions={}, map_times={})
        requests[1]["times"] = [0, .5]
        self.assertEqual(list(training_usage(index, requests, src).values()), [True, True, False])
        self.assertEqual(training_usage(index, [dict(requests[0], signals={})], src), {})
        with self.assertRaisesRegex(ValueError, "origin_time"):
            training_usage(index, [dict(requests[0], origin_time=1)], src)
        with self.assertRaisesRegex(ValueError, "explicit times"):
            training_usage(index, [{k: v for k, v in requests[0].items() if k != "times"}], src)
        self.job["cases"][0]["split"] = "test"
        unknown = training_usage(index, requests, self.write("wrong.json", self.job))
        self.assertEqual(unknown, {"d000000/new1": True})

    def test_reference_evidence_is_separate_from_matching_and_value_equality(self):
        constant = np.full((3, 3), 300.)
        self.job.update(
            units={"p": "W"}, models={"m": dict(kind="rbf")},
            cases=[dict(id=str(i), split=part, conditions={"p": i}, truth={"T": constant.tolist()})
                   for i, part in enumerate(("train", "train", "val"))],
        )
        run, folder = self.root / "run", self.root / "design"
        fit(self.write("train.json", self.job), run)
        plan = dict(cases=[dict(id=k, conditions={"p": .5}) for k in ("first", "repeat")],
                    objectives=[dict(field="T", unit="K", spatial="mean", goal="min")],
                    constraints=[dict(field="T", unit="K", spatial="max", upper=305)])
        search(run, self.write("plan.json", plan), folder)
        a, b = json.loads((folder / "requests.json").read_bytes())["cases"]
        saved = json.loads((folder / "index.json").read_bytes())["cases"]
        a["truth"] = str(folder / saved[0]["file"])
        b["truth"] = "copy.npz"
        (self.root / b["truth"]).write_bytes((folder / saved[1]["file"]).read_bytes())
        sources = {r["id"]: dict(source="measurement-" + r["id"], derived_from_prediction=False,
                                 used_for_training_or_tuning=False) for r in (a, b)}
        refs = dict(cases=[b, a], provenance=sources)
        replay = confirm(folder, self.write("replay.json", refs), self.root / "replay")
        self.assertEqual(replay["metrics"]["T"]["rmse"], 0)
        self.assertEqual(replay["independent_metrics"], {})
        self.assertEqual({v["status"] for v in replay["provenance"].values()}, {"self_reference"})
        self.assertEqual(replay["candidates"][0]["confirmation"], "unverified")
        self.assertEqual(replay["independent_comparison"]["comparable"], 0)
        self.assertIsNone(replay["independent_comparison"]["best"])

        # Independently supplied results can agree exactly and arrive out of order.
        np.savez(self.root / "ref.npz", T=constant)
        a["truth"], b["truth"] = "ref.npz", {"T": constant.tolist()}
        measured = self.write("measured.json", refs)
        paired = score(folder, measured, self.root / "paired")
        self.assertFalse(paired["units_checked"])
        self.assertAlmostEqual(paired["independent_metrics"]["T"]["rmse"], 0)
        self.assertEqual(paired["independent_metrics"]["T"]["cases"], 2)
        with self.assertRaisesRegex(ValueError, "matching units"):
            confirm(folder, measured, self.root / "unchecked")
        refs["targets"] = {"T": "K"}
        verified = confirm(folder, self.write("declared.json", refs), self.root / "verified")
        self.assertTrue(verified["units_checked"])
        self.assertEqual(verified["independent_comparison"]["comparable"], 1)
        self.assertEqual(verified["candidates"][0]["confirmation"], "complete")

        sources[b["id"]]["used_for_training_or_tuning"] = True
        b["truth"]["T"][0][0] = 310
        peak = dict(peak=dict(field="T", spatial="max"))
        subset = score(folder, self.write("peak.json", dict(refs, observations=peak)), self.root / "peak")
        self.assertAlmostEqual(subset["observation_errors"]["peak"]["max_abs"], 10)
        self.assertAlmostEqual(subset["independent_observation_errors"]["peak"]["max_abs"], 0)
        mixed = confirm(folder, self.write("mixed.json", refs), self.root / "mixed")
        self.assertEqual(mixed["provenance"][b["id"]]["status"], "reused")
        self.assertEqual((mixed["matched_cases"], mixed["independent_cases"]), (2, 1))
        self.assertEqual(mixed["independent_metrics"], subset["independent_metrics"])
        self.assertEqual(mixed["metrics"]["T"]["max_abs"], 10)
        self.assertEqual(mixed["candidates"][0]["independent_feasibility"], "unknown")
        self.assertEqual(mixed["independent_comparison"]["comparable"], 0)
        # A proven violation on one load survives even when the other is absent.
        sources[b["id"]]["used_for_training_or_tuning"] = False
        independent = dict(refs, cases=[b], provenance={b["id"]: sources[b["id"]]})
        partial = confirm(folder, self.write("partial.json", independent), self.root / "partial")
        self.assertEqual(partial["candidates"][0]["confirmation"], "partial")
        self.assertEqual(partial["candidates"][0]["independent_feasibility"], "infeasible")
        self.assertEqual(len(partial["independent_comparison"]["false_accepts"]), 1)
        summary = json.loads((folder / "summary.json").read_bytes())
        original = summary["best"]
        summary["best"] = "d999999"
        (folder / "summary.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "design summary"):
            confirm(folder, measured, self.root / "wrong-best")
        summary["best"] = original
        summary["candidates"][0]["status"] = "infeasible"
        (folder / "summary.json").write_text(json.dumps(summary))
        with self.assertRaisesRegex(ValueError, "saved design status"):
            confirm(folder, measured, self.root / "changed")
        for broken in ([a["id"]], [a["id"], a["id"]]):
            summary["candidates"][0]["cases"] = broken
            (folder / "summary.json").write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "design loads"):
                confirm(folder, measured, self.root / "broken")

    def test_external_field_rejects_an_impossible_origin(self):
        row = dict(id="a", times=[.1], fields={"T": [300, 301]})
        req = self.write("measure.json", dict(observations=dict(peak=dict(field="T", spatial="max"))))
        for origin in (.2, "0"):
            self.write("fields.json", dict(grid=dict(x=[0, 1]), targets={"T": "K"},
                                           cases=[dict(row, origin_time=origin)]))
            with self.assertRaisesRegex(ValueError, "origin_time"):
                measure(self.root, req, self.root / str(origin))

    def test_external_temperature_cannot_mask_a_peak(self):
        task = dict(grid=dict(x=[0, 1, 2]), targets={"T": "K"}, units={"zone": "K"},
                    cases=[dict(id="a", fields={"T": [300, 451, 300]}, maps={"zone": [1, 0, 1]})])
        rule = dict(field="T", spatial="max")
        for domain in (True, False):
            job = dict(task, masks={"T": "zone"}) if domain else task
            self.write("fields.json", job)
            req = self.write("check.json", dict(observations={"peak": rule if domain else dict(rule, mask="zone")}))
            with self.assertRaisesRegex(ValueError, "mask requires unit"):
                measure(self.root, req, self.root / str(domain))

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

    def test_changes_can_cancel_even_if_the_base_is_not_sampled(self):
        def case(i, a, b):
            return dict(id=str(i), times=[0, 1], signals={
                k: dict(time=[0, 1], value=[v, 0], unit="W") for k, v in (("a", a), ("b", b))
            })

        self.job.update(
            signal_options={"products": [["a", "b"]]}, features=["a*b"],
            models={"m": dict(kind="vector", width=4, epochs=1)},
            cases=[dict(case(i, i, i), split=part, truth={"T": np.full((2, 3, 3), i).tolist()})
                   for i, part in enumerate(("train", "train", "val"), 2)],
        )
        run = self.root / "run"
        fit(self.write("fit.json", self.job), run)
        plan = dict(cases=[case("load", 2, 3)], budget=1,
                    variables={"signals.a.value.0": [3], "signals.b.value.0": [2]},
                    objectives=[dict(field="T", unit="K", spatial="mean", goal="min")])
        result = search(run, self.write("plan.json", plan), self.root / "cancelled")
        candidate = result["candidates"][0]
        self.assertEqual(candidate["inactive"], [])  # Both changes matter when reversed alone.
        self.assertTrue(candidate["same_input_as_base"])
        self.assertEqual(candidate["status"], "indistinguishable")
        self.assertIsNone(result["best"])
        plan["cases"].append(case("other", 2, 2))
        both = search(run, self.write("both.json", plan), self.root / "both")
        # 2*2 -> 3*2 on the second load cannot resolve 2*3 -> 3*2 on the first.
        self.assertEqual(both["candidates"][0]["indistinguishable_loads"], ["load"])
        self.assertIsNone(both["best"])
        plan["cases"][0] = case("load", 3, 2)  # Unchanged physically, so no difference is required.
        visible = search(run, self.write("visible.json", plan), self.root / "visible")
        self.assertEqual(visible["counts"], {"feasible": 1})

    def test_portable_design_maps_use_the_case_grid_and_clock(self):
        for dim, shape in ((1, (512,)), (3, (2, 2, 2, 2))):
            grid = {k: np.linspace(0, 1, shape[-1]).tolist() for k in "xyz"[:dim]}
            q = np.arange(np.prod(shape)).reshape(shape)
            row = dict(id="probe", maps={"Q": q.tolist()})
            if dim == 3:
                row["times"] = [.1, 1.]
            self.job.update(grid=grid, units={"Q": "W"}, models={"m": dict(kind="mlp", epochs=1)},
                            cases=[dict(row, id=str(i), split=part, truth={"T": (300 + q).tolist()})
                                   for i, part in enumerate(("train", "val"))])
            run = self.root / f"run{dim}"
            summary = fit(self.write("job.json", self.job), run)
            self.assertIsNone(summary["selected"])  # Validation repeats the training map.
            plan = dict(cases=[row, dict(row, id="again")],
                        objectives=[dict(field="T", unit="K", spatial="mean", goal="min")])
            folder = self.root / f"inline{dim}"
            inline = search(run, self.write("inline.json", plan), folder, model="m")
            self.assertIsNone(inline["best"])
            if dim == 1:
                a, b = json.loads((folder / "requests.json").read_bytes())["cases"]
                self.assertEqual(a["maps"], b["maps"])
                with np.load(folder / a["maps"]) as maps:
                    np.testing.assert_array_equal(maps["Q"], q)
            for r in plan["cases"]:
                r["maps"] = "q.npz"
            np.savez(self.root / "q.npz", Q=q)
            stored = search(run, self.write("file.json", plan), self.root / f"file{dim}", model="m")
            self.assertEqual(stored["candidates"], inline["candidates"])
            index = json.loads((self.root / f"file{dim}/index.json").read_bytes())
            signed = np.where(q == 0, -0., q)
            repeat = dict(row, maps={"Q": signed.tolist()})
            self.assertEqual(training_usage(index, [repeat], self.root / "job.json"), {"probe": True})
            self.assertEqual(Predictor(run, "m").predict(repeat)["input_history"], "known")
            if dim == 3:
                stated = dict(repeat, map_times={"Q": row["times"]})
                later = dict(repeat, id="shifted", times=[.2, 1.])
                self.assertEqual(training_usage(index, [stated, later], self.root / "job.json"),
                                 {"probe": True, "shifted": False})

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
        refs["targets"] = {"T": "K"}
        for row in refs["cases"]:
            row["truth"] = {"T": [np.full((3, 3), v).tolist() for v in (300, 400, 300)]}
        checked = confirm(folder, self.write("verify.json", refs), self.root / "check")
        self.assertIsNone(checked["best"])
        for item in checked["candidates"]:
            self.assertEqual(item["margins"]["constraints.0"], -50)
            self.assertEqual(item["worst"]["constraints.0"]["time"], 1)
        refs["cases"][0]["times"] = [0, .5, 2]
        with self.assertRaisesRegex(ValueError, "changed"):
            confirm(folder, self.write("retimed.json", refs), self.root / "retimed")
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
        with self.assertRaisesRegex(ValueError, "sensor[.]value"):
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
        self.job["models"]["grid"] = dict(self.job["models"]["pin"])
        self.job["models"]["pin"]["physics_methods"] = {"bulk": "autograd"}
        self.job["models"]["op"] = dict(kind="fno", width=4, modes=1, epochs=2)
        mixed = self.root / "mixed"
        fit(self.write("mixed.json", self.job), mixed)
        predictions = {}
        for name in self.job["models"]:
            trace = json.loads((mixed / name / "validation.json").read_bytes())
            pred = Predictor(mixed, name).predict(dict(id="probe", conditions={"drive": 310}))
            t = pred["fields"]["T"][0]
            predictions[name] = t
            laplace = (t[0, 1] + t[2, 1] + t[1, 0] + t[1, 2] - 4*t[1, 1]) / 0.1**2
            measured = trace["cases"]["probe"]["physics"]["bulk"]["max_abs"]
            self.assertAlmostEqual(measured, abs(laplace))
            self.assertEqual(pred["physics"]["bulk"]["max_abs"], measured)
        # Same initialization, different training derivatives, same validation operator.
        self.assertFalse(np.allclose(predictions["pin"], predictions["grid"], atol=1e-9, rtol=1e-10))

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
        best = next(c for c in result["candidates"] if c["id"] == result["best"])
        self.assertEqual(best["changes"]["geometry.parts.probe.radius"], 0.02)


if __name__ == "__main__":
    unittest.main()
