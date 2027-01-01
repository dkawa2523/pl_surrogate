"""Case inputs and training labels across CSV, JSON and single queries."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pl_field import Predictor, audit, check_training_override, features, fit, read_task, run_prediction


class TestTable(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "task.json"

    def test_training_recipe_preserves_output_channels_and_split_without_labels(self):
        original, edited = self.source, self.root / "other.json"
        task = dict(cases="cases.csv", targets={"p": "V", "q": "V"}, holdout=["wave_family"])
        original.write_text(json.dumps(task))
        edited.write_text(json.dumps(dict(task, seed=5)))
        check_training_override(original, edited)
        for change in (dict(targets={"q": "V", "p": "V"}), dict(holdout=[])):
            edited.write_text(json.dumps(task | change))
            with self.assertRaisesRegex(ValueError, "training override"):
                check_training_override(original, edited)

    def test_export_matches_the_case_grid_clock_and_canonical_order(self):
        grid = dict(x=[0, .15, 1], y=[0, .6, .7, 1])
        values = np.add.outer(grid["x"], np.multiply(2, grid["y"]))
        row = dict(id="a", grid=grid, times=[.1, .5], origin_time=-.2, maps={"T0": values.tolist()})
        task = dict(grid=dict(x=[0, 1], y=[0, 1], order="xy"), units={"T0": "K"}, cases=[row])
        for start, times in [("origin", [-.2, .1, .5]), ("first_query", [.1, .5])]:
            config = task if start == "origin" else dict(task, forecast_start=start)
            self.source.write_text(json.dumps(config))
            entry = features(self.source, self.root / start)["cases"][0]
            self.assertEqual(entry["grid"], grid)
            self.assertEqual(entry["array_order"], "yx")
            self.assertEqual(entry["origin_time"], -.2)
            self.assertEqual(entry["forecast_start"], start)
            self.assertEqual(entry["times"], times)
            with np.load(self.root / start / entry["file"]) as data:
                np.testing.assert_array_equal(data["T0"], [values.T] * len(times))

    def test_only_unused_distance_maps_can_be_omitted_with_their_definition(self):
        sdf = dict(map="d", inside="negative", boundary="wall")
        cases = [dict(id=str(i), split=part, conditions={"p": i}, maps={"d": [-.2, .3]},
                      geometry={"sdf": sdf}, truth={"T": [i, i+1]})
                 for i, part in enumerate(("train", "train", "val"))]
        task = dict(grid={"x": [0, 1]}, targets=["T"], inputs=["p", "d"], units={"d": "m"},
                    cases=cases, models={"scalar": dict(kind="vector", features=["p"], epochs=1),
                                        "both": dict(kind="mlp", epochs=1)})
        self.source.write_text(json.dumps(task))
        fit(self.source, self.root / "run")
        p = Predictor(self.root / "run", "scalar")
        row = dict(id="new", conditions={"p": .5})
        full = dict(row, maps=cases[0]["maps"], geometry=cases[0]["geometry"])
        reduced, supplied = p.predict(row), p.predict(full)
        self.assertIsNone(reduced["units"]["T"])
        np.testing.assert_array_equal(reduced["fields"]["T"], supplied["fields"]["T"])
        self.assertEqual((reduced["input_history"], supplied["input_history"]), ("unverified", "new"))
        for bad in (dict(row, maps=full["maps"]), dict(row, geometry=full["geometry"]),
                    dict(full, geometry={"sdf": dict(sdf, boundary="electrode")})):
            with self.assertRaisesRegex(ValueError, "SDF"):
                p.predict(bad)
        with self.assertRaisesRegex(ValueError, r"features.*\bd\b"):
            Predictor(self.root / "run", "both").predict(row)

    def test_features_extract_only_inputs_before_labels_arrive(self):
        (self.root / "index").mkdir()
        (self.root / "index/train.csv").write_text(
            "id,split,group,time_s,allow_pickle,maps,truth\n"
            "a,train,run1,0.2,2,k.npz,missing.npz\n"
            "b,val,run2,0.1,3,k.npz,other.npz\n"
        )
        k = np.arange(4).reshape(2, 2)
        np.savez(self.root / "k.npz", k=k)
        spec = dict(grid=dict(x=[0, 1], y=[0, 1]), units=dict(allow_pickle="W", k="W/m/K"),
                    targets=dict(T="K"))
        self.source.write_text(json.dumps(dict(spec, cases="index/train.csv", seed=1,
                                          models={"m": {"kind": "mlp"}}, selection={})))
        csv = features(self.source, self.root / "csv")
        cases = read_task(self.source)["cases"]
        for row in cases:
            row["truth"] = {"T": (k + 300).tolist()}
        self.source.write_text(json.dumps(dict(spec, cases=cases)))
        inline = features(self.source, self.root / "inline")
        expected = [("a", .2, 2), ("b", .1, 3)]
        simple = [dict(id=name, times=[t], conditions={"allow_pickle": power}, maps="k.npz")
                  for name, t, power in expected]
        self.source.write_text(json.dumps(dict(spec, cases=simple)))
        plain = features(self.source, self.root / "plain")
        self.assertEqual(csv, plain)
        self.assertEqual(inline, plain)
        for case, (name, t, power) in zip(plain["cases"], expected, strict=True):
            self.assertEqual((case["id"], case["times"]), (name, [t]))
            for folder in ("csv", "inline", "plain"):
                with np.load(self.root / folder / case["file"]) as z:
                    self.assertEqual(set(z.files), {"allow_pickle", "k"})
                    np.testing.assert_array_equal(z["k"], k[None])
                    np.testing.assert_array_equal(z["allow_pickle"], np.full_like(k[None], power))

        # A later label must not be read via an earlier input alias.
        cases[-1]["truth"] = "./k.npz"
        self.source.write_text(json.dumps(dict(spec, cases=cases)))
        with self.assertRaisesRegex(ValueError, "shared label"):
            features(self.source, self.root / "leak")
        for invalid in (dict(spec, cases=simple, modell={}),
                        dict(spec, cases=[dict(simple[0], truh="secret.npz")])):
            self.source.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "unknown keys"):
                features(self.source, self.root / "typo")

    def test_repeated_conditions_require_independent_groups_across_splits(self):
        cases = [dict(id=part, split=part, group=f"run{i}", conditions={"p": 1},
                      truth={"T": [[1, 2], [3, 4]]})
                 for i, part in enumerate(("train", "val", "test"))]
        job = dict(grid=dict(x=[0, 1], y=[0, 1]), units=dict(p="W"), targets=dict(T="K"),
                   models={"m": {"kind": "mlp"}}, cases=cases)
        self.source.write_text(json.dumps(job))
        self.assertEqual(audit(self.source)["counts"], {"train": 1, "val": 1, "test": 1})
        for other in cases[1:]:
            cases[0]["group"] = other["group"]
            self.source.write_text(json.dumps(job))
            with self.assertRaisesRegex(ValueError, "group"):
                audit(self.source)

    def test_csv_predict_matches_explicit_times(self):
        index = self.root / "indexes"
        index.mkdir()
        config = {
            "grid": {"x": [0.0, 0.1], "y": [0.0, 0.1]},
            "units": {"power": "W"},
            "targets": {"temperature": "K"},
            "cases": "indexes/fields.csv",
            "models": {"small": {"kind": "mlp", "width": 4, "epochs": 2}},
        }
        (self.root / "train.json").write_text(json.dumps(config))
        (index / "fields.csv").write_text(
            "id,split,time_s,power,truth\n"
            "A,train,.001,200,a.npz\nB,train,.002,300,b.npz\n"
            "C,val,.0015,250,c.npz\nD,test,.0016,250,unavailable.npz\n"
        )
        for case, temp in zip("abc", [300.0, 310.0, 305.0], strict=True):
            np.savez(self.root / f"{case}.npz", temperature=np.full((2, 2), temp))
        fit(self.root / "train.json", self.root / "run")
        (self.root / "new.json").write_text('{"cases":"indexes/query.csv"}')
        (index / "query.csv").write_text(
            "id,power,time_s\n002,250,0.002\n001,250,0.001\n", encoding="utf-8-sig"
        )
        batch = run_prediction(self.root / "run", self.root / "new.json", self.root / "pred")
        predictor = Predictor(self.root / "run")
        expected = {"002": 0.002, "001": 0.001}
        self.assertEqual([row["id"] for row in batch["cases"]], list(expected))
        for row in batch["cases"]:
            t = expected[row["id"]]
            self.assertEqual(row["times"], [t])
            single = predictor.predict(
                {"id": row["id"], "times": [t], "conditions": {"power": 250.0}}
            )
            with np.load(self.root / "pred" / row["file"]) as fields:
                np.testing.assert_array_equal(
                    fields["temperature"], single["fields"]["temperature"]
                )

    def test_reject_missing_or_ambiguous_times(self):
        (self.root / "new.json").write_text('{"cases":"query.csv"}')
        for text, reason in (("id,time_s\nA,\n", "empty time_s"),
                             ("id,time_s,time_s\nA,1,2\n", "unique nonempty columns")):
            (self.root / "query.csv").write_text(text)
            with self.assertRaisesRegex(ValueError, rf"query[.]csv:\d+: .*{reason}"):
                read_task(self.root / "new.json")
