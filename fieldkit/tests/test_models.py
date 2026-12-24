"""Behavior of candidate-specific fitting, validation selection and trajectory models."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from pl_field import Predictor, audit, fit, run_prediction


class ModelComparison(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "run"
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

    def test_fine_coarse_and_conditioned_models(self):
        self.job["models"] = {
            "table": {"kind": "vector", "features": ["V"]},
            "local": {"kind": "film_unet", "condition": ["V"]},
            "operator": {"kind": "fno", "modes": [2, 3]},
            "data": {
                "kind": "uno",
                "modes": [2, 3],
                "padding": 1,
                "physics_weights": {},
            },
            "physics": {
                "kind": "uno",
                "modes": [2, 3],
                "padding": 1,
                "physics_weights": {"right": 2.0},
            },
        }
        for options in self.job["models"].values():
            options.update(width=4, epochs=2)
        self.job["selection"] = {"masks": {"u": "strip"}, "scales": {"u": 2.0}}
        src = self.write(self.job)
        self.assertEqual(audit(src)["models"]["table"]["training_max"], [5.0])
        report = fit(src, self.run)
        request = self.write({"cases": [self.row]})
        predictions = {}
        for label, result in report["models"].items():
            model = Predictor(self.run, model=label)
            pred = model.predict(self.row)
            a = pred["fields"]["u"]
            self.assertEqual(a.shape, (1, 5, 7))
            self.assertAlmostEqual(pred["physics"]["right"]["max_abs"], abs(a[:, :, -1] - 3).max())
            val = self.job["cases"][-1]
            u = model.predict({**self.row, "conditions": val["conditions"]})["fields"]["u"]
            # The strip contains two interior columns. The two y endpoints have half weight.
            sq = (u - np.array(val["truth"]["u"])) ** 2
            mse = np.average(sq[:, :, 2:4].mean(2)[0], weights=[1, 2, 2, 2, 1])
            self.assertAlmostEqual(result["score"], np.sqrt(mse) / 2)
            folder = self.root / label
            batch = run_prediction(self.run, request, folder, model=label)
            with np.load(folder / batch["cases"][0]["file"]) as z:
                np.testing.assert_allclose(z["u"], a)
            predictions[label] = a
        self.assertGreater(abs(predictions["physics"] - predictions["data"]).max(), 1e-8)

    def test_no_winner_when_required_physics_is_unmet(self):
        self.job["models"] = {"m": {"kind": "mlp", "epochs": 1}}
        self.job["physics"] = [{"name": "offset", "expr": "u-u+1", "unit": "V"}]
        self.job["selection"] = {"max_residual": {"offset": 0.5}}
        self.assertIsNone(fit(self.write(self.job), self.run)["selected"])
        with self.assertRaises(ValueError):
            Predictor(self.run)
        with self.assertRaisesRegex(ValueError, "validation winner"):
            run_prediction(
                self.run, self.write(self.job), self.root / "holdout", model="m", test=True
            )
        self.assertEqual(
            Predictor(self.run, "m").predict(self.row)["physics"]["offset"]["max_abs"],
            1.0,
        )

    def test_weighted_pod_recovers_physical_projection_space(self):
        # Independently form annular areas and normalized temporal quadrature per trajectory.
        snapshots = np.random.default_rng(33).normal(size=(5, 2, 3))
        time = np.array([1 / 8, 1 / 2, 3 / 8, 1 / 2, 1 / 2]) / 2
        w = np.tile(np.diff(np.array([0.0, 0.1, 0.6, 1.0]) ** 2), 2)
        flat = snapshots.reshape(5, -1)
        center = time @ flat
        weighted = np.sqrt(time[:, None]) * (flat - center) * np.sqrt(w)
        direction = np.linalg.svd(weighted, full_matrices=False)[2][0] / np.sqrt(w)
        row = {"id": "new", "times": [0, 1, 4], "conditions": {"V": 1}}
        src = self.write(
            {
                "grid": {"x": [0, 0.2, 1], "y": [0, 1]},
                "measure": "axisymmetric",
                "targets": {"u": "V"},
                "units": {"V": "V"},
                "models": {"pod": {"kind": "pod", "rank": 1, "weighted": True, "epochs": 2}},
                "cases": [
                    {
                        **row,
                        "id": "a",
                        "split": "train",
                        "truth": {"u": snapshots[:3].tolist()},
                    },
                    {
                        **row,
                        "id": "b",
                        "split": "train",
                        "times": [0, 1],
                        "truth": {"u": snapshots[3:].tolist()},
                    },
                    {
                        **row,
                        "id": "c",
                        "split": "val",
                        "truth": {"u": (100 + snapshots[:3]).tolist()},
                    },
                ],
            }
        )
        fit(src, self.run)
        value = Predictor(self.run).predict(row)["fields"]["u"].reshape(3, -1) - center
        projected = np.outer(value @ direction / (direction @ direction), direction)
        self.assertGreater(np.linalg.norm(value), 1e-6)
        np.testing.assert_allclose(value, projected, atol=1e-10)

    def test_causal_history_does_not_mix_trajectories(self):
        def request(first, last):
            return {
                "id": "probe",
                "times": [0, 1, 2],
                "signals": {
                    "a": {"unit": "V", "time": [0, 1, 2], "value": [first, 0, last]},
                    "b": {"unit": "V", "time": [0, 2], "value": [1, 0]},
                },
            }

        src = self.write(
            {
                "grid": self.job["grid"],
                "targets": {"u": "V"},
                "models": {"h": {"kind": "gru", "width": 4, "epochs": 2}},
                "cases": [
                    {
                        **request(i, i + 1),
                        "id": str(i),
                        "split": part,
                        "truth": {"u": np.full((3, 5, 7), i).tolist()},
                    }
                    for i, part in enumerate(["train", "train", "val"])
                ],
            }
        )
        fit(src, self.run)
        predictor = Predictor(self.run)

        def probe(a, b):
            return predictor.predict(request(a, b))["fields"]["u"]

        base = probe(1, 0)
        np.testing.assert_allclose(base[:2], probe(1, 2)[:2])
        self.assertGreater(abs(base[1] - probe(0, 0)[1]).max(), 1e-8)
        np.testing.assert_allclose(base, probe(1, 0))

    def test_invalid_grid_is_rejected_before_training(self):
        self.job["grid"]["x"][1] = 0.12
        self.job["models"] = {"trial": {"kind": "uno", "epochs": 1}}
        src = self.write(self.job)
        with self.assertRaisesRegex(ValueError, "uniform"):
            audit(src)
        with self.assertRaisesRegex(ValueError, "uniform"):
            fit(src, self.run)
