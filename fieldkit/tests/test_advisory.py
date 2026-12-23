import json
import unittest

from pl_field.advisory import advise, briefing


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
        summary = {
            "stage": "design",
            "best": "A",
            "front": ["A"],
            "candidates": [
                {"id": "A", "status": "qualified", "margins": {"temp": 2, "gap": 1e-4}},
                {
                    "id": "B",
                    "status": "infeasible",
                    "margins": {"temp": -0.1, "gap": 1e-3},
                    "design": "SECRET",
                },
                {"id": "C", "status": "failed"},
            ],
        }
        evidence = briefing(summary, "追加計算する2条件は？")["evidence"]
        self.assertEqual(evidence["near_limit"], {"temp": "B", "gap": "A"})
        self.assertNotIn("SECRET", json.dumps(evidence))
        self.assertEqual(evidence["counts"]["failed"], 1)
