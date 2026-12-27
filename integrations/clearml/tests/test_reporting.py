"""Offline display checks with a recording logger."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from pl_field import measure
from pl_field_clearml.reporting import report


class TestReporting(unittest.TestCase):
    def test_physics_only_measure_preserves_sign_and_empty_support(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "fields.json").write_text(json.dumps(dict(
                grid={"x": [0, 1]}, targets={"J": "mol/m2/s"},
                cases=[dict(id="gas", fields={"J": [2, 2]})],
            )))
            request = root / "measure.json"
            request.write_text(json.dumps(dict(physics=[
                dict(name="wall", expr="normal(J)", unit="mol/m2/s", region="left"),
                dict(name="bulk", expr="dx(J)", unit="mol/m3/s", region="interior", optional=True),
            ])))
            logger = Mock()
            report(logger, "measure", measure(root, request, root / "out"), root)
            columns, wall, empty = logger.report_table.call_args.kwargs["table_plot"]
            self.assertEqual(wall[:2], ["gas", "wall"])
            self.assertEqual(wall[columns.index("signed_integral")], -2)
            self.assertEqual(empty[columns.index("status")], "not_applicable")
            self.assertEqual(empty[columns.index("max_abs")], "")

    def test_partial_history_keeps_available_values_and_selection_reasons(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            trial = root / "run" / "trial"
            trial.mkdir(parents=True)
            (trial / "validation.json").write_text(json.dumps({"history": [{"epoch": 1, "score": 0}]}))
            row = dict(unit="K", cases=1, rmse=0, mae=0, max_abs=0)
            model = dict(kind="vector", metrics={"T": row}, score=0, unmet=["case: residual wall"])
            logger = Mock()
            report(logger, "fit", dict(selected=None, models={"trial": model}), root)
            logger.report_scalar.assert_called_once_with("validation/score", "trial", 0, 1)
            self.assertIn("case: residual wall", logger.report_table.call_args.kwargs["table_plot"][1])
