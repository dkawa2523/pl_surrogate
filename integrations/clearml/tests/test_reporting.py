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

    def test_search_reports_only_linked_changes_with_explicit_comparison(self):
        logger = Mock()
        previous = dict(id="legacy", identifiable=True, inactive=[])
        report(logger, "search", dict(candidates=[previous]), None)
        logger.report_table.assert_not_called()
        pair = dict(individual_unavailable={"left": "gap", "right": "overlap"})
        summary = dict(candidates=[
            dict(pair, id="moved", joint_input_changed=True, identifiable=True),
            dict(pair, id="same", joint_input_changed=False, identifiable=False),
            dict(pair, id="unknown", joint_input_changed=None, identifiable=False),
        ])
        report(logger, "search", summary, None)
        _, moved, same, unknown = logger.report_table.call_args.kwargs["table_plot"]
        self.assertEqual(moved, ["moved", "left, right", True, True])
        self.assertEqual(same[2], False)
        self.assertEqual(unknown[2], "unknown")

    def test_confirm_displays_reported_denominators_only(self):
        logger = Mock()
        summary = dict(candidates=[], incomplete=4, comparable=4,
                       false_accepts=["a"], missed=["b"])
        report(logger, "confirm", summary, None)
        old = dict(call.args for call in logger.report_single_value.call_args_list)
        self.assertNotIn("confirm/predicted_feasible", old)
        summary.update(best="a", front=["a"], confirmation_counts={"complete": 1, "partial": 1, "none": 1, "unverified": 2},
                       predicted_feasible=3, reference_feasible=3, independent_comparison=dict(
                           comparable=1, best="b", front=["b"], false_accepts=[], missed=["b"],
                           predicted_feasible=0, reference_feasible=1,
                       ))
        peak = dict(unit="K", predicted_delta=-.5, delta=.25, delta_error=-.75)
        summary["candidates"] = [dict(model_input_changed=True, loads={"b/hot": {"peak": peak}})]
        report(logger, "confirm", summary, None)
        self.assertIn(["b/hot", "peak", "K", True, -.5, .25, -.75],
                      logger.report_table.call_args.kwargs["table_plot"])
        values = dict(call.args for call in logger.report_single_value.call_args_list)
        messages = [call.args[0] for call in logger.report_text.call_args_list]
        self.assertTrue(any("Independent best: b" in text for text in messages))
        self.assertTrue(any("All matched references best: a" in text for text in messages))
        self.assertEqual(values["confirm/confirmation/partial"], 1)
        self.assertEqual(values["confirm/predicted_feasible"], 3)
        self.assertEqual(values["confirm/independent/predicted_feasible"], 0)
        self.assertEqual(values["confirm/independent/reference_feasible"], 1)
