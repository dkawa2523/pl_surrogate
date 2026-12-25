import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pl_field import advise, briefing, fit, search


class TestAdvice(unittest.TestCase):
    def test_tradeoff_without_holdout_or_mutation(self):
        summary = {
            "stage": "validation",
            "counts": {"train": 30, "val": 5, "test": 999},
            "features": ["power"],
            "selected": "a",
            "models": {
                k: {
                    "kind": "mlp",
                    "score": s,
                    "epoch": 10,
                    "metrics": {
                        "T": {"unit": "K", "rmse": v, "mae": 1, "max_abs": p, "test": "SECRET"}
                    },
                }
                for k, s, v, p in [("a", 0.1, 1, 8), ("b", 0.2, 2, 3)]
            },
            "test_results": "SECRET",
        }

        def review(packet):
            self.assertNotIn("SECRET", json.dumps(packet))
            self.assertNotIn("test", packet["evidence"]["counts"])
            packet["evidence"]["models"].clear()
            return "独立に確認する。"

        result = advise(summary, "温度ピークを外す可能性は？", review)
        facts = result["briefing"]["evidence"]
        self.assertEqual(facts["models"]["a"]["score"], 0.1)
        self.assertEqual(facts["tradeoffs"][0]["metric"], "max_abs")
        self.assertEqual(facts["tradeoffs"][0]["alternative"], "b")
        with self.assertRaises(ValueError):
            briefing({"stage": "test"}, "結果を教えて")

    def test_boundary_examples_per_constraint(self):
        task = dict(
            grid=dict(x=[0, 1], y=[0, 1]), units={"p": "W", "zone": "1"}, targets={"T": "K", "u": "V"},
            models={"trial": dict(kind="rbf", features=["p"])}, selection={"max_rmse": {"T": 0}},
            cases=[dict(id=str(i), split="val" if i == 2 else "train", conditions={"p": p, "zone": 1},
                        truth={"T": [[300 + p**2] * 2] * 2, "u": [[3 - p] * 2] * 2})
                   for i, p in enumerate((1, 2, 1.5))],
        )
        plan = dict(
            cases=[dict(id="SECRET", conditions={"p": 1, "zone": 1})], variables={"conditions.p": [1, 2]},
            objectives=[dict(field="T", unit="K", spatial="mean", goal="min")],
            constraints=[dict(field="T", unit="K", spatial="max", upper=303.9, mask="zone"),
                         dict(field="u", unit="V", spatial="max", upper=2.1)],
        )
        with TemporaryDirectory() as folder:
            root = Path(folder)
            src = root / "task.json"
            src.write_text(json.dumps(task))
            result = fit(src, root / "run")
            self.assertIsNone(briefing(result, "採用可否")["evidence"]["selected"])
            src.write_text(json.dumps(plan))
            summary = search(root / "run", src, root / "design", model="trial")
            # A second load with no observed cells only bounds the temperature margin.
            plan["cases"].append(dict(id="empty", conditions={"p": 1, "zone": 0}))
            src.write_text(json.dumps(plan))
            partial = search(root / "run", src, root / "partial", model="trial")
        evidence = briefing(summary, "追加計算する2条件は？")["evidence"]
        a, b = summary["candidates"]
        self.assertEqual(evidence["near_limit"], {"constraints.0": b["id"], "constraints.1": a["id"]})
        self.assertEqual(evidence["model"], "trial")
        self.assertIsNone(evidence["selected"])
        self.assertNotIn("SECRET", json.dumps(evidence))
        self.assertEqual(evidence["counts"], {"feasible": 1, "infeasible": 1})
        facts = briefing(partial, "観測が足りない案は？")["evidence"]
        example = facts["examples"][facts["partial_example"]]
        self.assertFalse(example["complete"])
        self.assertLess(example["worst"]["constraints.0"]["margin_upper_bound"], 0)
        self.assertNotIn("constraints.0", facts["near_limit"])
