"""Independent checks of physical quadrature, fitted scales and observed points."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from pl_field import Predictor, fit, observe_tensor


class FieldQuadrature(unittest.TestCase):
    def fit_temperature(self, model, **job):
        job.update(targets={"T": "K"}, models={"net": model})
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        source = Path(tmp.name) / "train.json"
        source.write_text(json.dumps(job, allow_nan=False), encoding="utf-8")
        run = source.parent / "run"
        return run, fit(source, run)["models"]["net"]

    def test_case_measures_are_independent_of_mesh_order_and_memory_split(self):
        end = torch.tensor(1., dtype=torch.float64, requires_grad=True)
        grids = [{"x": [0, 1, 2]}, {"x": [0, .5, 2]}]
        error = end * torch.tensor([0., 0., 1.], dtype=end.dtype)
        costs = [observe_tensor({"e": error.square()}, dict(field="e", spatial="mean"),
                                grid=g, targets={"e": "K2"}) for g in grids]
        np.testing.assert_allclose([v.item() for v in costs], [.25, .375])
        mse = torch.stack(costs).mean()
        self.assertAlmostEqual(mse.item(), .3125)
        mse.backward()
        self.assertAlmostEqual(end.grad.item(), .625)

        rows = [dict(id=str(i), grid=g, conditions={"p": i}, split="train" if i < 2 else "val",
                     truth={"T": [0, 0, 1]}) for i, g in enumerate([*grids, grids[1]])]
        probe = dict(id="new", conditions={"p": .4}, grid={"x": [0, .25, .75, 2]})

        def predict(order, micro):
            model = dict(kind="coordinate", epochs=2, microbatch=micro, width=4)
            run, report = self.fit_temperature(model, grid=grids[0], cases=order, units={"p": "W"})
            self.assertAlmostEqual(report["selection_scales"]["T"], np.sqrt(.3125 * .6875))
            return Predictor(run).predict(probe)["fields"]["T"]

        # Distinct case grids must keep their own widths even when two cases fit in memory.
        np.testing.assert_allclose(predict(rows, 1), predict(rows[::-1], 2), rtol=1e-12, atol=1e-12, equal_nan=False)

    def test_sparse_volume_uses_physical_seconds_and_only_observed_edges(self):
        grid = dict(x=[0, .5, 2], y=[0, 2], z=[0, 1, 3])
        times = [.1, .3, 1.]
        source = np.arange(18).reshape(3, 2, 3)
        case = dict(maps={"Q": [source.tolist(), (source * 2).tolist()]},
                    map_times={"Q": [0., 1.]}, times=times)
        truth = np.stack([source + t for t in times]).tolist()
        truth[1][1][1][1] = None
        other = dict(case, maps={"Q": [source.tolist(), (source * 3).tolist()]})
        rows = [dict(row, id=part, split=part, truth={"T": truth})
                for row, part in ((case, "train"), (other, "val"))]
        model = dict(kind="mlp", epochs=1, width=4, lr=1e-30, loss_scales={"T": 1},
                     gradient_length={"T": .2})
        run, report = self.fit_temperature(model, grid=grid, cases=rows, units={"Q": "W/m3"})
        predictor = Predictor(run)
        ref = np.array(truth, float)
        r = predictor.predict(dict(case, id="fresh"))["fields"]["T"] - ref
        validation = predictor.predict(dict(other, id="independent"))["fields"]["T"] - ref
        widths = [[.1, .45, .35], [.5, 1.5, 1.], [1., 1.], [.25, 1., .75]]

        def average(error, observed, factors):
            w = np.einsum("t,z,y,x->tzyx", *factors)
            return np.average(error[observed]**2, weights=w[observed])

        # Only missing labels can exclude a node or either endpoint of an edge.
        observed = np.isfinite(ref)
        loss = average(r, observed, widths)
        metric = report["metrics"]["T"]
        self.assertAlmostEqual(metric["rmse"]**2, average(validation, observed, widths))
        self.assertAlmostEqual(metric["coverage"], 1 - .45 * 1.5 / (.9 * 3 * 2 * 2))
        for dim, axis in enumerate((grid["z"], grid["y"], grid["x"]), 1):
            steps = np.diff(axis)
            slope = np.diff(r, axis=dim) / steps.reshape(-1, *(1,) * (3 - dim))
            edges = np.isfinite(np.diff(ref, axis=dim))
            loss += average(.2 * slope, edges, [*widths[:dim], steps, *widths[dim + 1:]])
        record = json.loads((run / "net/validation.json").read_bytes())
        self.assertAlmostEqual(record["history"][0]["loss"], loss)

    def test_point_interpolation_uses_only_required_space_time_support(self):
        grid = dict(x=[0, 1], y=[0, 1], z=[0, 1])
        t, z, y, x = np.indices((2, 2, 2, 2))
        a = torch.tensor(300. + 2*x + 3*y + 5*z + 4*t, requires_grad=True)
        rule = dict(field="T", spatial="profile", points=[[0, .5, 1], [.25, 1, 0]],
                    unit="K", times=[.25, .75])

        def probe(field=a, clock=(0, 1), **overrides):
            return observe_tensor({"T": field}, dict(rule, **overrides),
                                  grid=grid, targets={"T": "K"}, times=clock)

        np.testing.assert_allclose(probe().detach(), [[307.5, 304.5], [309.5, 306.5]])
        mean = probe(spatial="mean", weights=[1, 3], time="mean")
        self.assertAlmostEqual(mean.item(), 306.25)
        mean.backward()
        self.assertAlmostEqual(a.grad[0, 0, 1, 1].item(), .5 * .75 * .25)
        self.assertAlmostEqual(a.grad.sum().item(), 1.)
        missing = a.detach().clone()
        missing[1] = torch.nan
        np.testing.assert_allclose(probe(missing, times=[0]), [[306.5, 303.5]])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            probe(missing)
        for change in [dict(spatial="mean"), dict(spatial="integral", weights=[1, 3]),
                       dict(weights=[1]), dict(weights=[1, 0]), dict(points=[[0, 1]]),
                       dict(points=[[1, 1, 2]]), dict(times=[.5, .25]), dict(times=[2])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                probe(**change)
        with self.assertRaisesRegex(ValueError, "timed"):
            probe(a[0], clock=None)

    def test_log_field_is_restored_before_supervision_at_sensor_time(self):
        grid = dict(x=[0, 1], y=[0, 1], z=[0, 1])
        rule = dict(field="T", unit="K", spatial="profile", times=[.5],
                    points=[[.5, .5, .5], [1, 0, 0]], weights=[3, 1])
        request = dict(id="q", times=[.1, .9], origin_time=0., conditions={"p": 3})
        rows = [dict(request, id=part, split=part, conditions={"p": p}, truth={"scan": [[p, p+2]]})
                for p, part in ((2, "train"), (3, "val"))]
        initial = dict(name="start", expr="T-p", unit="K", region="initial", weight=.5)
        model = dict(kind="coordinate", epochs=1, width=4, log_targets=["T"])
        job = dict(grid=grid, units={"p": "K"}, teachers={"scan": rule}, cases=rows, physics=[initial])
        run, report = self.fit_temperature(model, **job)
        result = Predictor(run).predict(request, observations={"scan": rule})
        field = result["fields"]["T"]
        self.assertEqual(field.shape, (2, 2, 2, 2))
        expected = np.array([field.mean(), field[:, 0, 0, 1].mean()])
        scan = result["observations"]["scan"]["values"][0]
        self.assertEqual(scan["time"], .5)
        np.testing.assert_allclose(scan["value"], expected)
        self.assertAlmostEqual(report["selection_scales"]["scan"], np.sqrt(.75))
        error = expected - [3, 5]
        self.assertAlmostEqual(report["metrics"]["scan"]["rmse"]**2, .75*error[0]**2 + .25*error[1]**2)
        record = json.loads((run / "net/validation.json").read_bytes())
        worst = rule["points"][np.abs(error).argmax()]
        self.assertEqual(record["cases"]["val"]["errors"]["scan"]["worst_tzyx"], [.5, *worst[::-1]])
        rule["times"] = [.05]
        with self.assertRaisesRegex(ValueError, "outside requested"):
            self.fit_temperature(model, **job)
