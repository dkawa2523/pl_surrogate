"""A time supplied for each CSV row reaches the same model input as a single query."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pl_field import Predictor, fit, run_prediction
from pl_field.table import read_task


class TestTable(unittest.TestCase):
    def test_csv_predict_matches_explicit_times(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root / "indexes"
            index.mkdir()
            config = {
                "grid": {"x": [0.0, 0.1], "y": [0.0, 0.1]},
                "units": {"power": "W"},
                "targets": {"temperature": "K"},
                "cases": "indexes/fields.csv",
                "models": {"small": {"kind": "mlp", "width": 4, "epochs": 2}},
            }
            (root / "train.json").write_text(json.dumps(config))
            (index / "fields.csv").write_text(
                "id,split,time_s,power,truth\n"
                "A,train,.001,200,a.npz\nB,train,.002,300,b.npz\n"
                "C,val,.0015,250,c.npz\nD,test,.0016,250,unavailable.npz\n"
            )
            for case, temp in zip("abc", [300.0, 310.0, 305.0], strict=True):
                np.savez(root / f"{case}.npz", temperature=np.full((2, 2), temp))
            fit(root / "train.json", root / "run")
            (root / "new.json").write_text('{"cases":"indexes/query.csv"}')
            (index / "query.csv").write_text(
                "id,power,time_s\n002,250,0.002\n001,250,0.001\n", encoding="utf-8-sig"
            )
            batch = run_prediction(root / "run", root / "new.json", root / "pred")
            predictor = Predictor(root / "run")
            expected = {"002": 0.002, "001": 0.001}
            self.assertEqual([row["id"] for row in batch["cases"]], list(expected))
            for row in batch["cases"]:
                t = expected[row["id"]]
                self.assertEqual(row["times"], [t])
                single = predictor.predict(
                    {"id": row["id"], "times": [t], "conditions": {"power": 250.0}}
                )
                with np.load(root / "pred" / row["file"]) as fields:
                    np.testing.assert_allclose(
                        fields["temperature"], single["fields"]["temperature"]
                    )

    def test_reject_missing_or_ambiguous_times(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "new.json").write_text('{"cases":"query.csv"}')
            for text in ("id,time_s\nA,\n", "id,time_s,time_s\nA,1,2\n"):
                (root / "query.csv").write_text(text)
                with self.assertRaisesRegex(ValueError, "query.csv:"):
                    read_task(root / "new.json")
