"""A physical line profile can supervise a field without certifying the volume."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pl_field import Predictor, audit, fit, measure, run_prediction, score


def scan_values(field):
    """Interpolate the two rows at y=.5, then sample x=0, .25 and 1."""
    left, middle, right = field[0].mean(axis=0)
    return np.array([left, (left + middle) / 2, right])


class LineTeacher(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.scan = dict(field="T", unit="K", spatial="profile",
                         section=dict(origin=[0, .5], basis=[[1, 0]], u=[0, .25, 1]))
        self.job = dict(
            grid=dict(x=[0, .5, 1], y=[0, 1]), units={"p": "W"},
            targets={"T": "K"}, physical_scales={"T": 5}, teachers={"scan": self.scan},
            cases=[dict(id=str(i), conditions={"p": p}, split=part,
                        truth={"scan": [p, p + .25, p + 1]})
                   for i, (p, part) in enumerate(((2, "train"), (5, "train"), (3, "val"), (4, "test")))],
            selection=dict(scales={"scan": 2}),
            models=dict(plain=dict(kind="vector", width=4, epochs=2),
                        positive=dict(kind="coordinate", width=4, epochs=2, log_targets=["T"])),
        )

    def write(self, name, data):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def coupled_model(self, expr):
        return dict(self.job["models"]["plain"], internal_targets={"q": dict(unit="K/m", scale=1)},
                    internal_physics=[dict(name="flux", expr=expr, weight=.5, unit="K/m")])

    def test_term_mean_and_log_loss_after_interpolation(self):
        # The second probe repeats only the first training profile.
        self.job["teachers"]["repeat"] = self.scan
        for row in self.job["cases"]:
            if row["id"] != "1":
                row["truth"]["repeat"] = row["truth"]["scan"]
        models = {k: dict(kind="mlp", width=4, log_targets=["T"], loss_space=k,
                          loss_average="term", epochs=1, lr=1e-30)
                  for k in ("physical", "transformed")}
        run = self.root / "run"
        fit(self.write("terms", dict(self.job, models=models)), run)
        labels = np.array([r["truth"]["scan"] for r in self.job["cases"][:2]])
        w = np.array([.125, .5, .375])
        logs = np.log(labels)
        std = np.sqrt(((logs - (logs @ w).mean()) ** 2 @ w).mean())
        for space in models:
            model = Predictor(run, space)
            errors = []
            for case, truth in zip(self.job["cases"][:2], labels, strict=True):
                field = model.predict(dict(id="new", conditions=case["conditions"]))["fields"]["T"]
                scan = scan_values(field)
                diff = (scan - truth) / 5 if space == "physical" else np.log(scan / truth) / std
                errors.append(diff ** 2 @ w)
            history = json.loads((run / space / "validation.json").read_text())["history"]
            self.assertAlmostEqual(history[0]["loss"], .75 * errors[0] + .25 * errors[1])

    def test_original_units_and_positions_survive_selection_and_replay(self):
        # The coupled model learns an internal flux. Only T and its scan enter the comparison.
        models = dict(self.job["models"], coupled=self.coupled_model("q+dx(T)"))
        job = dict(self.job, models=models)
        train = self.write("train", job)
        run = self.root / "run"
        result = fit(train, run)
        probe = dict(id="fresh", conditions={"p": 3})
        self.assertEqual(set(result["models"]), set(models))
        for name, report in result["models"].items():
            point = Predictor(run, name).predict(probe)
            self.assertEqual(set(point["fields"]), {"T"})
            self.assertEqual(point["units"], {"T": "K"})
            values = scan_values(point["fields"]["T"])
            square = (values - [3, 3.25, 4]) ** 2
            rmse = np.sqrt(square @ [.125, .5, .375])
            self.assertEqual(set(report["metrics"]), {"scan"})
            self.assertEqual(report["metrics"]["scan"]["unit"], "K")
            self.assertAlmostEqual(report["metrics"]["scan"]["rmse"], rmse)
            self.assertAlmostEqual(report["score"], rmse / 2)
        held = run_prediction(run, train, self.root / "held", test=True)
        self.assertEqual(held["metrics"]["scan"]["count"], 3)
        self.assertEqual(held["metrics"]["scan"]["expected"], 3)
        self.assertAlmostEqual(held["metrics"]["scan"]["coverage"], 1.)
        # A held-out field can supply the scan only with both rows bordering y=.5.
        cases = self.job["cases"]
        partial = dict(cases[-1], truth={"T": [[3, 4, 5], [None, None, None]]})
        missing = dict(job, cases=[*cases[:-1], partial])
        with self.assertRaisesRegex(ValueError, "missing reference for scan"):
            run_prediction(run, self.write("missing", missing), self.root / "missing", test=True)
        saved = self.root / "pred"
        run_prediction(run, self.write("request", {"cases": [probe]}), saved)
        run.rename(self.root / "unavailable")
        request = self.write("read", {"observations": {"scan": self.scan}})
        line = measure(saved, request, self.root / "measured")["cases"]["fresh"]["scan"]
        self.assertTrue(line["complete"])
        ref = dict(probe, truth={"scan": [3, 3.25, 4]})
        paired = score(saved, self.write("ref", {"cases": [ref]}), self.root / "paired")
        self.assertEqual(paired["metrics"], result["models"][result["selected"]]["metrics"])
        changed = dict(ref, conditions={"p": 4})
        with self.assertRaisesRegex(ValueError, "changed conditions"):
            score(saved, self.write("changed", {"cases": [changed]}), self.root / "bad")

    def test_field_training_and_sparse_line_validation_share_the_same_measure(self):
        # Full training snapshots permit a direct solve and a reduced branch.
        for row in self.job["cases"][:2]:
            p = row["conditions"]["p"]
            row["truth"] = {"T": [[p, p + .5, p + 1]] * 2}
        self.job["cases"][2]["truth"]["scan"][1] = None
        self.job["models"].update(kernel=dict(kind="rbf"), reduced=dict(
            kind="pod", rank=1, ridge=.01, epochs=2))
        run = self.root / "run"
        result = fit(self.write("mixed", self.job), run)
        for label, report in result["models"].items():
            pred = Predictor(run, label).predict(dict(id="new", conditions={"p": 3}))
            ends = pred["fields"]["T"][0].mean(axis=0)[[0, -1]]
            metric = report["metrics"]["scan"]
            self.assertEqual(metric["count"], 2)
            self.assertAlmostEqual(metric["coverage"], .5)
            expected = np.sqrt((ends - [3, 4]) ** 2 @ [.25, .75])
            self.assertAlmostEqual(metric["rmse"], expected)
            self.assertAlmostEqual(report["score"], expected / 2)

    def test_coverage_counts_missing_labels_and_respects_requested_domains(self):
        # T is not requested in one case and wholly missing in another.
        inside = [[1, 1, 0]] * 2
        cases = []
        for i, split in enumerate(("train", "train", "val", "val", "val", "test")):
            truth = dict(T=[[i]*3]*2, V=[[i]*3, [i]*3])
            if split == "val":
                truth["roi"] = [[0, 1, 1]] * 2
                truth["V"][0][1] = None
            if i in (3, 5):
                truth["T"] = [[None]*3]*2
            if i == 4:
                del truth["T"]
            cases.append(dict(id=str(i), conditions={"p": i}, split=split, truth=truth, maps={"d": inside}))
        job = dict(grid=self.job["grid"], targets={"T": "K", "V": "V"}, units={"p": "W", "d": "1"},
                   cases=cases, masks={"T": "d", "V": "d"}, selection=dict(masks={"V": {"truth": "roi"}}),
                   models={"m": dict(kind="vector", features=["p"], epochs=1)})
        train, run = self.write("train", job), self.root / "run"
        model = fit(train, run)["models"]["m"]
        t = model["metrics"]["T"]
        self.assertEqual((t["total_cases"], t["requested_cases"], t["cases"], t["missing_cases"]), (3, 2, 1, 1))
        self.assertEqual((t["count"], t["expected"], t["coverage"]), (4, 8, .5))
        pred = Predictor(run).predict(dict(id="new", conditions={"p": 2}, maps={"d": inside}))
        error = pred["fields"]["T"][0, :, :2] - 2
        self.assertAlmostEqual(t["rmse"], np.sqrt(np.mean(error**2 @ [1/3, 2/3])))
        v = model["selection_metrics"]["V"]
        self.assertEqual((v["count"], v["expected"], v["coverage"]), (3, 6, .5))
        self.assertEqual(model["metrics"]["V"]["expected"], 12)
        evaluation = run_prediction(run, train, self.root / "held", test=True)
        held = evaluation["metrics"]["T"]
        self.assertEqual((held["count"], held["expected"], held["coverage"]), (0, 4, 0.))
        self.assertIsNone(held["rmse"])
        del cases[-1]["truth"]["T"]
        partial = run_prediction(run, self.write("train", job), self.root / "partial", test=True)
        self.assertEqual(partial["metrics"]["T"]["omitted_cases"], 1)
        self.assertIsNone(partial["metrics"]["T"]["coverage"])
        self.assertEqual(partial["metrics"]["V"], evaluation["metrics"]["V"])
        self.assertNotEqual(partial["cases"][0]["reference_digest"], evaluation["cases"][0]["reference_digest"])

    def test_validation_values_do_not_set_training_or_comparison_scales(self):
        # With one checkpoint the validation labels cannot change model selection in time.
        self.job["models"] = {"net": dict(self.job["models"]["positive"], epochs=1)}
        probe = dict(id="probe", conditions={"p": 4})
        predictions = []
        scores = []
        for i, scan in enumerate(([3, 3.25, 4], [30, 32.5, 40])):
            self.job["cases"][2]["truth"]["scan"] = scan
            run = self.root / f"run{i}"
            result = fit(self.write(f"config{i}", self.job), run)
            report = result["models"]["net"]
            self.assertAlmostEqual(report["score"], report["metrics"]["scan"]["rmse"] / 2)
            scores.append(report["score"])
            predictions.append(Predictor(run).predict(probe)["fields"]["T"])
        self.assertNotEqual(*scores)
        np.testing.assert_array_equal(*predictions)

    def test_observation_name_cannot_also_be_an_input(self):
        self.job["units"]["scan"] = "K"
        for row in self.job["cases"]:
            row["maps"] = {"scan": [row["truth"]["scan"]] * 2}
        with self.assertRaisesRegex(ValueError, "scan conflicts with an observation teacher"):
            audit(self.write("leak", self.job))

    def test_wrong_or_absent_scan_cannot_establish_accuracy(self):
        for wrong, reason in (([], "scan: require"), ([1, 2], "scan: require"),
                              ([None] * 3, "missing reference for scan")):
            self.job["cases"][2]["truth"]["scan"] = wrong
            with self.subTest(values=wrong), self.assertRaisesRegex(ValueError, reason):
                audit(self.write("invalid", self.job))
        self.job["cases"][2]["truth"]["scan"] = [3, 3.25, 4]
        operator = dict(kind="fno", center_field=True, modes=1)
        with self.assertRaisesRegex(ValueError, "grid observations"):
            audit(self.write("grid", dict(self.job, models={"operator": operator})))
        self.scan["unit"] = "V"
        with self.assertRaisesRegex(ValueError, "expected K, got V"):
            audit(self.write("bad_unit", self.job))

    def test_internal_field_requires_a_physics_gradient(self):
        job = dict(self.job, models={"coupled": self.coupled_model("T")})
        with self.assertRaisesRegex(ValueError, r"gradient.*\bq\b"):
            fit(self.write("unconstrained", job), self.root / "unconstrained")
