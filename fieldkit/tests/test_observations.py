"""Physical quantities checked against analytic fields or independent specifications."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from hypothesis import example, given, settings, strategies as st

import pl_field
from pl_field import confirm, measure, observe_tensor


class TensorObservations(unittest.TestCase):
    def test_required_neighbours_and_invalid_sections(self):
        grid = dict(x=[0, 1], y=[0, 1], z=[0, .5, 1])
        field = torch.ones(3, 2, 2, dtype=torch.float64)
        field[-1] = torch.nan
        line = dict(origin=[0, .5, .5], basis=[[1, 0, 0]], u=[0, 1])
        rule = dict(field="T", spatial="mean", section=line)

        def sample(section=line, mesh=grid, **options):
            return observe_tensor({"T": field}, dict(rule, section=section, **options),
                                  grid=mesh, targets={"T": "K"})

        self.assertEqual(sample().item(), 1.)  # z=.5 uses no data from z=1
        with self.assertRaisesRegex(ValueError, "incomplete"):
            sample(dict(line, origin=[0, .5, .51]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            sample(derivative="dz")
        for bad in (dict(line, origin=[.1, 0, 0]), dict(line, unit="mm"),
                    dict(line, basis=[[0, 0, 0]]), dict(line, u=[0, 0])):
            with self.subTest(section=bad), self.assertRaises(ValueError):
                sample(bad)
        for bad in (dict(grid, unit="mm"), dict(grid, order="xxz"),
                    dict(grid, placement="cell_average"), dict(grid, placement="face_total")):
            with self.subTest(grid=bad), self.assertRaises(ValueError):
                sample(mesh=bad)
        with self.assertRaisesRegex(ValueError, "expected K"):
            sample(unit="V")
        with self.assertRaisesRegex(ValueError, "source axis"):
            observe_tensor({"T": field[0]}, dict(field="T", spatial="mean", derivative="dz"),
                           grid=dict(x=[0, 1], y=[0, 1]), targets={"T": "K"})

    def test_axis_cut_roundoff_needs_no_missing_neighbour(self):
        field = torch.tensor([[300., 300., torch.nan]] * 2, dtype=torch.float64)

        def integral(axis, section):
            return observe_tensor({"T": field}, dict(field="T", spatial="integral", section=section),
                                  grid=dict(x=axis, y=[0, 1]), targets={"T": "K"}).item()

        x = [0, .3, .7]
        at = .1 + .2
        line = dict(origin=[at, 0], basis=[[0, 1]], u=[0, 1])
        self.assertEqual(integral(x, dict(axis="x", at=at)), integral(x, line))
        with self.assertRaisesRegex(ValueError, "outside"):
            integral(x, dict(axis="x", at=.71))
        # Halfway across a short, resolvable interval far from the origin.
        end = 1. + 8 * np.finfo(float).eps
        with self.assertRaisesRegex(ValueError, "incomplete"):
            integral([0, 1, end], dict(axis="x", at=float((1 + end) / 2)))
        # Three distinct nodes collapse to one path parameter in double precision.
        # A hole between them cannot be skipped to declare complete coverage.
        with self.assertRaisesRegex(ValueError, "resolve"):
            observe_tensor({"T": torch.tensor([1., 1., torch.nan, 1., 1.])},
                           dict(field="T", spatial="mean", section=dict(origin=[-1], basis=[[2]], u=[0, 1])),
                           grid={"x": [-1, 0, 1e-18, 2e-18, 1]}, targets={"T": "K"})

    def test_short_cut_samples_the_interpolant_with_its_gradient(self):
        x = [0, .5, 1]
        a = torch.tensor(2., dtype=torch.float64, requires_grad=True)
        T = (1 + a * a.new_tensor(x)).expand(2, -1)
        axis = dict(axis="y", at=.5, span=[.1, .2])
        line = dict(origin=[0, .5], basis=[[1, 0]], u=[.1, .2])

        def read(section, mode):
            return observe_tensor({"T": T}, dict(field="T", spatial=mode, section=section),
                                  grid=dict(x=x, y=[0, 1]), targets={"T": "K"})

        reverse = dict(origin=[.2, .5], basis=[[-1, 0]], u=[0, .1])
        for section in (axis, line, reverse):
            for mode, expected, slope in [("mean", 1.3, .15), ("integral", .13, .015)]:
                result = read(section, mode)
                self.assertAlmostEqual(result.item(), expected)
                self.assertAlmostEqual(torch.autograd.grad(result, a, retain_graph=True)[0].item(), slope)
        # Existing recorded sampled sections still use clipped nodal weights.
        self.assertEqual(read(dict(axis, quadrature="sampled"), "mean").item(), 1)
        self.assertEqual(read(axis, "mean").item(), read(reverse, "mean").item())
        with self.assertRaisesRegex(ValueError, "quadrature"):
            read(dict(axis, quadrature="continuous"), "max")

    def test_oblique_line_moments_and_tangent_use_physical_distance(self):
        x, y, z = [0, .4, 1], [0, 1], [0, .7, 1]
        Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
        a = torch.tensor(2., dtype=torch.float64, requires_grad=True)
        # On the reverse diagonal T = a*(x**3 - 1/4), with zero mean.
        T = a * torch.from_numpy(X * Y * Z - .25)
        section = dict(origin=[1, 1, 1], basis=[[-2, -2, -2]], u=[0, .5])

        def read(mode, **options):
            rule = dict(field="T", spatial=mode, section=section, **options)
            return observe_tensor({"T": T}, rule, grid=dict(x=x, y=y, z=z), targets={"T": "K"})

        self.assertAlmostEqual(read("integral", derivative="du").item(), -2)
        spread = read("std", unit="K")
        self.assertAlmostEqual(spread.item(), 2 * np.sqrt(1/7 - 1/16))
        self.assertAlmostEqual(torch.autograd.grad(spread, a)[0].item(), np.sqrt(1/7 - 1/16))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            read("cv")

    def test_line_crossing_a_grid_corner_uses_only_traversed_cells(self):
        # .1/.3 and .5/1.5 differ by one ulp despite the common corner.
        field = torch.full((3, 3), 300., dtype=torch.float64)
        field[0, 2] = field[2, 0] = torch.nan

        def read(start, direction, mode="integral"):
            section = dict(origin=start, basis=[direction], u=[0, 1])
            return observe_tensor({"T": field}, dict(field="T", spatial=mode, section=section),
                                  grid=dict(x=[0, .1, .3], y=[0, .5, 1.5]), targets={"T": "K"})

        for start, direction in [([0, 0], [.3, 1.5]), ([.3, 1.5], [-.3, -1.5])]:
            self.assertAlmostEqual(read(start, direction).item(), 300 * np.hypot(.3, 1.5))
            self.assertEqual(read(start, direction, "std").item(), 0)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            read([0, 0], [.3, 1.5 - 1e-10])

    def test_mean_of_reconstructed_values_preserves_the_gradient(self):
        logs = torch.tensor([1., 9.], dtype=torch.float64).log().requires_grad_()
        T = logs.exp()
        params = dict(grid={"x": [0, 2]}, targets={"T": "K"})
        mean = observe_tensor({"T": T}, dict(field="T", spatial="mean"), **params)
        self.assertAlmostEqual(mean.item(), 5.)
        self.assertAlmostEqual(logs.mean().exp().item(), 3.)
        (mean - 4).square().backward()
        np.testing.assert_allclose(logs.grad.numpy(), [1, 9])

    @settings(max_examples=24, derandomize=True)
    @example(steps=[[8]], clock=[1, 7], slope=0)  # T = 2t, integral 8, derivative 4
    @example(steps=[[1, 3], [6, 1], [1, 2, 5]], clock=[3, 1], slope=-2)
    @given(
        steps=st.lists(st.lists(st.integers(1, 8), min_size=1, max_size=4), min_size=1, max_size=3),
        clock=st.lists(st.integers(1, 8), min_size=1, max_size=4),
        slope=st.integers(-3, 3),
    )
    def test_affine_integral_and_sensitivity_on_nonuniform_grids(self, steps, clock, slope):
        # Dyadic spacings isolate quadrature from endpoint rounding. Tensor order is t,[z,y,]x.
        times, *axes = [np.cumsum([0, *widths]) / 4 for widths in [clock, *steps]]
        grid = {name: axis.tolist() for name, axis in zip("xyz", axes)}
        coords = [torch.from_numpy(axis) for axis in [times, *reversed(axes)]]
        rate = torch.tensor(2., dtype=torch.float64, requires_grad=True)
        field, *space = torch.meshgrid(rate * coords[0], *coords[1:], indexing="ij")
        if slope:  # Keep the expanded, zero-stride field when spatially constant.
            field = field + slope * sum(i * x for i, x in enumerate(reversed(space), 1))
        unit = ("m", "m2", "m3")[len(axes) - 1]
        rule = dict(field="T", spatial="integral", time="integral", unit=f"((K)*{unit})*s")
        result = observe_tensor({"T": field}, rule, grid=grid, times=coords[0], targets={"T": "K"})

        # The mean of an affine field over a box is its value at the centroid.
        spans = np.array([axis[-1] for axis in axes])
        volume = times[-1] * spans.prod()
        center = times[-1] + slope * np.dot(spans, np.arange(1, len(axes) + 1)) / 2
        self.assertAlmostEqual(result.item(), volume * center, places=9)
        result.backward()
        self.assertAlmostEqual(rate.grad.item(), volume * times[-1] / 2, places=9)

    def test_nodal_roundoff_and_temporal_support(self):
        grid = dict(x=[0, .1, .3, 1], y=[0, 1])
        field = torch.tensor([[0., 1., 3., torch.nan]] * 2)
        line = dict(origin=[.1, .5], basis=[[1, 0]], u=[0, .2])
        profile = dict(field="T", section=line, spatial="profile")
        actual = observe_tensor({"T": field}, profile, grid=grid, targets={"T": "K"})
        np.testing.assert_array_equal(actual.numpy(), [[1, 3]])
        with self.assertRaisesRegex(ValueError, "positions vary"):
            observe_tensor({"T": torch.ones(2, 3)}, dict(field="T", spatial="profile", mask="area"),
                           grid={"x": [0, 1, 2]}, targets={"T": "K"}, times=[0, 1],
                           maps={"area": [[1, 1, 0], [0, 1, 1]]})
        for mode, level in (("cv", 1.), ("rms", 0.)):
            values = torch.full((2,), level, requires_grad=True)
            stat = observe_tensor({"T": values}, dict(field="T", spatial=mode),
                                  grid={"x": [0, 1]}, targets={"T": "K", "U": "V"},
                                  masks={"U": "other"}, maps={"other": torch.ones(2, 3, 4)})
            stat.backward()
            self.assertTrue(torch.isfinite(values.grad).all())


class SavedFieldsAndDesign(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)

    def write(self, name, data):
        path = self.base / name
        path.write_text(json.dumps(data))
        return path

    def test_volume_plane_and_line_in_world_coordinates(self):
        x, y, z = [0, .2, 1], [0, 1], [0, .35, .6, 1]
        grid = dict(x=x, y=y, z=z, order="xyz")
        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        field = 300 + 2 * X + 3 * Y + 5 * Z
        plane = dict(origin=[0, 0, .25], basis=[[1, 0, .25], [0, 1, .5]], u=[0, .3, 1], v=[0, 1])
        line = dict(origin=[0, .5, .5], basis=[[1, 0, .25]], u=plane["u"])
        rule = dict(field="T", spatial="mean", section=plane)
        self.write("fields.json", dict(grid=grid, targets={"T": "K"},
                   cases=[dict(id="cube", fields={"T": field.tolist()})]))
        rules = dict(plane=rule, line=dict(rule, section=line, spatial="profile"),
                     flux=dict(rule, spatial="integral"),
                     reverse=dict(rule, spatial="integral", section=dict(plane, normal=-1)),
                     tangent=dict(rule, derivative="du"), volume=dict(rule, derivative="dz"))
        source = self.write("request.json", dict(observations=rules))
        obs = measure(self.base, source, self.base / "out")["cases"]["cube"]
        self.assertAlmostEqual(obs["plane"]["values"][0]["value"], 305.625)
        self.assertAlmostEqual(obs["flux"]["measure_total"], np.sqrt(21) / 4)
        self.assertEqual(obs["flux"]["unit"], "(K)*m2")
        self.assertAlmostEqual(obs["flux"]["values"][0]["value"], 305.625 * np.sqrt(21) / 4)
        self.assertEqual(obs["reverse"]["values"][0]["value"], -obs["flux"]["values"][0]["value"])
        self.assertEqual(obs["line"]["position"][1], [.3, .5, .575])
        np.testing.assert_allclose(obs["line"]["values"][0]["value"], 304 + 3.25 * np.array(plane["u"]))
        self.assertAlmostEqual(obs["tangent"]["values"][0]["value"], 13 / np.sqrt(17))
        self.assertAlmostEqual(obs["volume"]["values"][0]["value"], 5)
        a = torch.tensor(2., dtype=torch.float64, requires_grad=True)
        T = torch.from_numpy(field) + (a - 2) * torch.from_numpy(X)
        mean = observe_tensor({"T": T}, rule, grid=grid, targets={"T": "K"})
        (mean - 304.625).square().backward()
        self.assertAlmostEqual(a.grad.item(), 1.)

    def test_transient_external_grid_and_only_required_inputs(self):
        x, y = [0, 1, 2], [0, 1]
        grid = dict(x=x, y=y, z=[0, 1], order="xyz")
        times = [0, .25, 2]
        T = np.array(times)[:, None, None, None] + np.ones((3, 3, 2, 2))
        row = dict(id="a", fields={"T": T.tolist()}, times=times, maps={"sensor": [2, 3]})
        task = dict(grid=grid, cases=[row], targets={"T": "K"}, units={"sensor": "K"})
        self.write("fields.json", task)
        rule = dict(field="T", spatial="integral", time="integral")
        request = self.write("measure.json", dict(observations={"total": rule}))
        out = measure(self.base, request, self.base / "out")
        self.assertEqual(out["times"]["a"], times)
        total = out["cases"]["a"]["total"]
        self.assertEqual(total["unit"], "((K)*m3)*s")
        self.assertAlmostEqual(total["values"][0]["value"], 8.)
        row.update(fields={"T": T[:, :, :, 0].transpose(0, 2, 1).tolist()})
        self.write("fields.json", dict(task, grid=dict(x=x, y=y)))
        term = dict(name="balance", unit="K/s", expr="dt(T)-1")
        request = self.write("balance.json", dict(physics=[term]))
        report = measure(self.base, request, self.base / "check")
        self.assertEqual(report["physics"]["a"]["balance"]["max_abs"], 0.)
        request = self.write("bad.json", dict(physics=[dict(term, expr="sensor-T")]))
        with self.assertRaisesRegex(ValueError, "sensor"):
            measure(self.base, request, self.base / "invalid")

    def test_surface_flux_gradient_and_balance(self):
        x = [0, 0.25, 1]
        y = [0, 1]
        t = [0, 0.5, 2]
        tt, yy, xx = np.meshgrid(t, y, x, indexing="ij")
        np.savez(self.base / "f.npz", phi=2 * xx + 3 * yy, jr=xx, jz=2 + tt, n=tt)
        self.write(
            "fields.json",
            dict(
                grid=dict(x=x, y=y),
                # Another target's domain does not restrict this subset of fields.
                targets={"phi": "V", "jr": "A/m2", "jz": "A/m2", "n": "C/m3", "T": "K"},
                masks={"T": "line"},
                units={"line": "1"},
                measure="axisymmetric",
                cases=[dict(id="sample", times=t, fields="f.npz", maps={"line": [[0, 1, 0]] * 2})],
            ),
        )
        cut = {"axis": "y", "at": 0.3}
        observations = dict(
            plane=dict(field="phi", spatial="profile", section=cut, time="final"),
            axis=dict(field="phi", spatial="profile", section=dict(axis="x", at=0), time="final"),
            field=dict(field="phi", spatial="mean", mask="line", derivative="-dx", time="mean"),
            charge=dict(
                field="jz", spatial="integral", section=dict(cut, normal=-1), time="integral"
            ),
            area=dict(
                field="jz", spatial="integral", section=dict(cut, span=[0, 0.5]), time="final"
            ),
        )
        request = dict(
            observations=observations,
            physics=[dict(name="balance", expr="continuity_rz(n,jr,jz,3)", unit="A/m3")],
        )
        report = measure(self.base, self.write("read.json", request), self.base / "measured")
        values = {k: v["values"][0]["value"] for k, v in report["cases"]["sample"].items()}
        np.testing.assert_allclose(values["plane"], [0.9, 1.4, 2.9])
        np.testing.assert_allclose(values["axis"], [0, 3])
        self.assertAlmostEqual(values["field"], -2.0)
        self.assertAlmostEqual(values["charge"], -6 * np.pi)
        self.assertAlmostEqual(values["area"], np.pi)
        self.assertLess(report["physics"]["sample"]["balance"]["max_abs"], 1e-10)

    def test_same_axisymmetric_domain_in_memory_saved_and_external(self):
        layout = dict(grid=dict(x=[0, 1, 2, 3], y=[0, 1]), measure="axisymmetric",
                      targets={"phi": "V"}, masks={"phi": "inside"})
        maps = dict(inside=[[1, 1, 1, 0]] * 2, probe=[[0, 1, 0, 0]] * 2)
        units = {"inside": "1", "probe": "1"}
        np.savez(self.base / "regions.npz", **maps)
        rows = [dict(id=str(i), conditions={"bias": i}, maps="regions.npz", split=part,
                     truth={"phi": [[0, 2, 4, 1e20]] * 2})
                for i, part in enumerate(["train", "train", "val"])]
        task = dict(layout, units=dict(units, bias="V"), cases=rows,
                    models={"m": dict(kind="rbf", features=["bias"])})
        run, saved = self.base / "run", self.base / "pred"
        pl_field.fit(self.write("train.json", task), run)
        row = dict(id="one", conditions={"bias": 0.5}, maps="regions.npz")
        cut = dict(axis="y", at=0.5)
        rules = dict(disk=dict(field="phi", spatial="integral", section=cut, mask="inside"),
                     slope=dict(field="phi", spatial="mean", derivative="-dx", mask="probe"),
                     line=dict(field="phi", spatial="profile", derivative="-dx", section=cut, mask="inside"))
        predictor = pl_field.Predictor(run)
        with self.assertRaisesRegex(ValueError, "probe: unknown spatial reduction"):
            predictor.predict(row, root=self.base, observations={"probe": {"field": "phi"}})
        single = predictor.predict(row, root=self.base, observations=rules)
        self.assertEqual(single["measure"], "axisymmetric")
        self.assertFalse(single["timed"])
        np.testing.assert_array_equal(single["masks"]["phi"], [maps["inside"]])
        obs = single["observations"]
        # The last valid annulus ends at r=2.5. The gradient at r=2 needs the excluded node.
        self.assertEqual(obs["disk"]["unit"], "(V)*m2")
        self.assertAlmostEqual(obs["disk"]["values"][0]["selected_measure"], 6.25 * np.pi)
        self.assertAlmostEqual(obs["disk"]["values"][0]["value"], 20 * np.pi)
        self.assertEqual(obs["slope"]["unit"], "(V)/m")
        self.assertAlmostEqual(obs["slope"]["values"][0]["value"], -2)
        self.assertFalse(obs["line"]["complete"])
        self.assertEqual(obs["line"]["values"][0]["position"], [0, 1, 2])
        self.assertIsNone(obs["line"]["values"][0]["value"][-1])

        pl_field.run_prediction(run, self.write("predict.json", dict(cases=[row])), saved)
        run.rename(self.base / "unavailable")
        (self.base / "regions.npz").unlink()
        request = self.write("read.json", dict(observations=rules))
        self.assertEqual(measure(saved, request, self.base / "stored")["cases"]["one"], obs)
        phi = single["fields"]["phi"].copy()
        phi[:, :, -1] = 1e20
        external = dict(id="one", fields={"phi": phi.tolist()}, maps=maps)
        self.write("fields.json", dict(layout, units=units, cases=[external]))
        self.assertEqual(measure(self.base, request, self.base / "external")["cases"]["one"], obs)
        # A unit change in the index must not relabel the same numerical values.
        index = json.loads((saved / "index.json").read_bytes())
        index["spec"]["targets"]["phi"] = "kV"
        (saved / "index.json").write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "physical metadata"):
            measure(saved, request, self.base / "wrong-units")

    def test_section_gaps_are_not_full_integrals_in_either_syntax(self):
        x, y = [0, .5, 1], [0, .25, .5, .75, 1]
        inside = [[1, int(v != .5), 1] for v in y]
        row = dict(id="a", conditions={"p": .5}, maps={"inside": inside})
        job = dict(grid=dict(x=x, y=y), targets={"T": "K"}, masks={"T": "inside"},
                   units={"p": "W", "inside": "1"}, models={"m": dict(kind="rbf", features=["p"])},
                   cases=[dict(row, id=str(i), conditions={"p": i}, truth={"T": [[300]*3]*5}, split=part)
                          for i, part in enumerate(["train", "train", "val"])])
        run = self.base / "run"
        pl_field.fit(self.write("train.json", job), run)
        for name, section in dict(axis=dict(axis="x", at=.25),
                                  line=dict(origin=[.25, 0], basis=[[0, 1]], u=[0, 1])).items():
            rule = dict(field="T", section=section, spatial="integral", unit="(K)*m")
            obs = pl_field.Predictor(run).predict(row, observations=dict(full=rule, part=dict(rule, mask="inside")))
            full, part = (obs["observations"][k] for k in ("full", "part"))
            self.assertFalse(full["complete"])
            self.assertEqual(full["values"], [])
            gap = full["partial"][0]
            self.assertEqual(full["quadrature"], "continuous")
            self.assertAlmostEqual(gap["covered_measure"], .5)
            self.assertAlmostEqual(gap["selected_measure"], 1)
            self.assertAlmostEqual(gap["partial_integral"], 150)
            self.assertTrue(part["complete"])
            self.assertAlmostEqual(part["values"][0]["value"], 150)
            plan = dict(cases=[row], fixed_maps=True, constraints=[dict(rule, upper=200)],
                        objectives=[dict(field="T", unit="K", spatial="mean", goal="min")])
            result = pl_field.search(run, self.write("plan.json", plan), self.base / name)
            self.assertEqual(result["counts"], {"unassessed": 1})
            self.assertIsNone(result["best"])

    def test_product_precedes_cut_and_respects_common_support(self):
        maps = dict(fluid=[[0, 0], [1, 1], [1, 1], [1, 1]],
                    moving=[[1, 1], [1, 1], [1, 1], [0, 0]])
        self.write("fields.json", dict(
            grid=dict(x=[0, 1], y=[0, 1, 2, 3]), targets={"c": "mol/m3", "v": "m/s"},
            masks={"c": "fluid", "v": "moving"}, units={"fluid": "1", "moving": "1"},
            cases=[dict(id=key, maps=maps, fields=dict(
                c=[[1, 3]] * 4, v=[[9, 9], [3, 1], [1, v], [9, 9]]))
                for key, v in [("full", 3), ("gap", None)]],
        ))
        rule = dict(field={"product": ["c", "v"]}, section=dict(axis="x", at=0.5, span=[.5, 2.5]))
        sampled = dict(rule, section=dict(rule["section"], quadrature="sampled"))
        request = self.write("read.json", dict(observations=dict(
            profile=dict(rule, spatial="profile"), flux=dict(sampled, spatial="integral"),
            entire=dict(rule, spatial="profile", section=dict(axis="x", at=.5)),
            slope=dict(sampled, spatial="mean", derivative="dx"),
            continuous=dict(rule, spatial="integral"),
        )))
        cases = measure(self.base, request, self.base / "out")["cases"]
        full, gap = cases["full"], cases["gap"]
        # Interpolating each factor first would give [4, 4].
        self.assertEqual(full["profile"]["values"][0]["value"], [3, 5])
        self.assertEqual(full["entire"]["values"][0]["value"], [None, 3, 5, None])
        self.assertEqual(full["flux"]["unit"], "((mol/m3)*(m/s))*m")
        self.assertEqual(full["flux"]["values"][0]["value"], 8)
        self.assertEqual(full["slope"]["values"][0]["value"], 4)
        # Only y in [1, 2] has both neighbours in the common physical domain.
        self.assertFalse(full["continuous"]["complete"])
        self.assertAlmostEqual(full["continuous"]["partial"][0]["partial_integral"], 4)
        self.assertEqual(gap["profile"]["values"][0]["value"], [3, None])
        self.assertFalse(gap["flux"]["complete"])
        self.assertEqual(gap["flux"]["values"], [])

    def test_trapezoid_near_large_coordinate_and_clock_offsets(self):
        times = [36000, 36000 + 1e-9]
        self.write("fields.json", dict(
            grid=dict(x=[1, 1 + 2e-12], y=[0, 1]), targets={"V": "V"},
            cases=[dict(id="a", times=times, fields={"V": [[[0, 1]] * 2, [[1, 2]] * 2]})],
        ))
        rule = dict(field="V", spatial="mean", time="mean")
        request = self.write("read.json", dict(observations=dict(
            bulk=rule, cut=dict(rule, section=dict(axis="y", at=0.5)),
        )))
        report = measure(self.base, request, self.base / "out")
        for item in report["cases"]["a"].values():
            self.assertAlmostEqual(item["values"][0]["value"], 1.0)

    def test_cell_centered_cylinder(self):
        grid = dict(x=[0.25, 0.75], y=[0.5, 1.5], x_edges=[0, 0.5, 1], y_edges=[0, 1, 2])
        external = dict(
            grid=grid, targets={"j": "A/m2"}, measure="axisymmetric",
            cases=[dict(id="one", fields={"j": [[1, 1], [1, 1]]})],
        )
        self.write("fields.json", external)
        request = self.write("cut.json", dict(
            observations=dict(disk=dict(field="j", section=dict(axis="y", at=1), spatial="integral")),
            physics=[dict(name="bulk", expr="j", unit="A/m2")],
        ))
        result = measure(self.base, request, self.base / "out")
        self.assertAlmostEqual(result["cases"]["one"]["disk"]["values"][0]["value"], np.pi)
        self.assertEqual(result["physics"]["one"]["bulk"]["measure_unit"], "m3")
        self.assertAlmostEqual(result["physics"]["one"]["bulk"]["signed_integral"], 2 * np.pi)
        grid["x_edges"][0] = 0.1
        self.write("fields.json", external)
        with self.assertRaisesRegex(ValueError, "x_edges"):
            measure(self.base, request, self.base / "invalid")

    def test_linked_shift_distinguishes_blocked_controls_from_unchanged_input(self):
        def assembly(dx):
            parts = {key: dict(shape="box", size=[.5, 1], center=[x + dx, .5])
                     for key, x in (("a", .25), ("b", .75))}
            return dict(parts=parts, links=[dict(a="a", b="b", max_gap=0)])

        # Constant temperature makes the response identical even though the SDF changes.
        task = dict(
            grid=dict(x=[.25, .75], y=[.25, .75]), targets={"T": "K"},
            models={"m": dict(kind="rbf", features=["geom_sdf"])},
            cases=[dict(id=str(i), geometry=assembly(dx), split=split, truth={"T": [[300]*2]*2})
                   for i, (dx, split) in enumerate(((0, "train"), (.01, "train"), (.005, "val")))],
        )
        left, right = "geometry.parts.a.center.0", "geometry.parts.b.center.0"
        plan = dict(
            cases=[dict(id="pair", geometry=assembly(0))], variables={left: [.251], right: [.751]},
            objectives=[dict(field="T", unit="K", spatial="mean", goal="min")],
            constraints=[dict(field="T", unit="K", spatial="max", upper=299)],
        )
        run = self.base / "run"
        pl_field.fit(self.write("train.json", task), run)
        result = pl_field.search(run, self.write("plan.json", plan), self.base / "search")
        moved = result["candidates"][0]
        self.assertIn("gap", moved["individual_unavailable"][left])
        self.assertIn("overlap", moved["individual_unavailable"][right])
        self.assertEqual(moved["inactive"], [])
        self.assertTrue(moved["joint_input_changed"])
        self.assertTrue(moved["identifiable"])
        self.assertEqual(moved["feasibility"], "infeasible")
        self.assertAlmostEqual(moved["margins"]["constraints.0"], -1.)
        self.assertTrue(moved["physical_input_changed"])
        self.assertTrue(moved["model_input_changed"])
        load = moved["cases"][0]
        self.assertAlmostEqual(moved["loads"][load]["constraints.0"]["delta"], 0)

        # A partial control may not remove a required face contact.
        plan["cases"][0]["geometry"]["links"][0]["contact"] = True
        plan["variables"] = {"geometry.links.0.contact": [False]}
        bad = pl_field.search(run, self.write("contact.json", plan), self.base / "contact")
        self.assertEqual(bad["counts"], {"invalid_input": 1})

        link = plan["cases"][0]["geometry"]["links"][0]
        plan["constraints"] = []
        plan["variables"] = {"geometry.links.0": [link, dict(link, a="b", b="a")]}
        same = pl_field.search(run, self.write("reverse.json", plan), self.base / "reverse")
        self.assertEqual(same["counts"], {"feasible": 2})
        for item in same["candidates"]:
            self.assertFalse(item["physical_input_changed"])
            self.assertFalse(item["model_input_changed"])

    def test_portable_assemblies_and_incomplete_evidence(self):
        def shape(x):
            return dict(parts=dict(wall=dict(shape="box", center=[x, 1], size=[0.5, 0.5])))

        rows = []
        for i, part in enumerate(["train", "train", "val"]):
            np.savez(self.base / f"{i}.npz", k=np.full((3, 3), i), inside=np.ones((3, 3)))
            rows.append(dict(
                id=str(i), split=part, maps=f"{i}.npz", conditions={"power": 1},
                geometry=shape(i), truth={"T": np.full((3, 3), 300 + i).tolist()},
            ))
        run = self.base / "run"
        job = dict(
            grid={"x": [0, 1, 2], "y": [0, 1, 2]}, targets={"T": "K"},
            units={"k": "1", "inside": "1", "power": "W"}, masks={"T": "inside"},
            models={"m": dict(kind="mlp", epochs=2)}, cases=rows,
        )
        pl_field.fit(self.write("fit.json", job), run)
        plan = dict(
            cases=[dict(id=k, geometry=shape(0), conditions={"power": 1}, maps="0.npz")
                   for k in ["light", "heavy"]],
            assemblies={"changed": dict(geometry=shape(1))},
            objectives=[dict(field="T", unit="K", spatial="mean", goal="min")],
            constraints=[dict(field="T", unit="K", spatial="max", upper=306)],
        )
        with self.assertRaisesRegex(ValueError, "fixed_maps"):
            pl_field.search(run, self.write("search.json", plan), self.base / "bad")
        plan["assemblies"]["changed"]["maps"] = dict(light="1.npz", heavy="0.npz")
        stale = dict(plan, variables={"conditions.power": [2, 3]})
        with self.assertRaisesRegex(ValueError, "fixed_maps"):
            pl_field.search(run, self.write("stale.json", stale), self.base / "stale")
        pl_field.search(run, self.write("search.json", plan), self.base / "search")
        folder = (self.base / "search").rename(self.base / "moved")
        for f in self.base.glob("*.npz"):
            f.unlink()
        run.rename(self.base / "unavailable")
        stricter = {
            "objectives": plan["objectives"],
            "constraints": [dict(plan["constraints"][0], upper=1)],
        }
        revised = measure(
            folder, self.write("request.json", dict(criteria=stricter)), self.base / "revised"
        )
        self.assertEqual(revised["design"]["counts"], {"infeasible": 1})
        refs = json.loads((folder / "requests.json").read_text())
        for row in refs["cases"]:
            row["truth"] = {"T": np.full((3, 3), 301.).tolist()}
        refs["criteria"] = stricter
        refs["targets"] = {"T": "K"}
        strict = self.write(folder / "strict.json", refs)
        checked = confirm(folder, strict, self.base / "strict")
        self.assertEqual(checked["counts"], {"infeasible": 1})
        self.assertEqual(checked["predicted_best"], revised["design"]["best"])
        self.assertEqual(checked["false_accepts"], [])
        request = refs["cases"][0]
        request["geometry"] = shape(1.0)
        # Only one of two required loads has been measured and its center is missing.
        request["truth"] = {"T": [[307, 300, 300], [300, None, 300], [300, 300, 300]]}
        for i, expected in enumerate(["infeasible", "unconfirmed"]):
            labels = self.write(folder / "labels.json", dict(targets={"T": "K"}, cases=[request]))
            result = confirm(folder, labels, self.base / f"verify{i}")
            self.assertEqual(result["counts"], {expected: 1})
            self.assertEqual(result["incomplete"], 1)
            self.assertEqual(result["physical_comparison"]["comparable"], int(expected == "infeasible"))
            self.assertIsNone(result["best"])
            self.assertIsNone(result["candidates"][0]["score"])
            request["truth"]["T"][0][0] = 300
        saved = folder / "summary.json"
        saved.write_text(json.dumps(dict(json.loads(saved.read_text()), model_digest="other")))
        with self.assertRaisesRegex(ValueError, "model_digest"):
            confirm(folder, labels, self.base / "mixed")

    def test_repeated_zero_drive_and_partial_limits(self):
        # Reversing a terminal with no drive changes the sign of zero only.
        row = dict(
            id="idle", times=[0, 1, 2],
            signals={"rf": dict(time=[0, 2], value=[0, 0], unit="W")},
            geometry=dict(
                terminals={"P": 0},
                parts={"a": dict(shape="circle", center=[0, 0], radius=1, terminal="P", gain=1)},
            ),
        )
        active = dict(row, id="active", signals={"rf": dict(time=[0, 2], value=[0, 1], unit="W")})
        task = dict(
            grid=dict(x=[0, 1], y=[0, 1]), targets={"T": "K"},
            drives={"P": "rf"}, features=["drive_P"],
            models={"m": dict(kind="mlp", epochs=1)},
            cases=[
                dict(active, split="train", truth={"T": np.ones((3, 2, 2)).tolist()}),
                dict(row, split="val", truth={"T": np.zeros((3, 2, 2)).tolist()}),
            ],
        )
        run, folder = self.base / "run", self.base / "search"
        pl_field.fit(self.write("train.json", task), run)
        plan = dict(
            cases=[row], variables={"geometry.parts.a.gain": [1, 1, -1]},
            objectives=[dict(field="T", unit="K", spatial="max", goal="min")],
            constraints=[
                dict(field="T", unit="1", spatial="cv", upper=0.5),
                dict(field="T", unit="K", spatial="max", time="mean", upper=2),
            ],
        )
        result = pl_field.search(run, self.write("search.json", plan), folder)
        self.assertIsNone(result["best"])
        self.assertTrue(all(not c["identifiable"] for c in result["candidates"]))
        ref = json.loads((folder / "requests.json").read_text())["cases"][0]
        ref["truth"] = {"T": [[[0, 4], [0, 4]], [[0, 0], [0, 0]], [[5, None], [5, 3]]]}
        check = confirm(folder, self.write("ref.json", dict(targets={"T": "K"}, cases=[ref])), self.base / "check")
        candidate = check["candidates"][0]
        self.assertFalse(candidate["identifiable"])
        self.assertEqual(candidate["predicted_feasibility"], "feasible")
        self.assertEqual(check["comparable"], 0)
        self.assertEqual(
            check["physical_comparison"], dict(comparable=1, predicted_feasible=1,
                                               reference_feasible=0, false_accepts=[candidate["id"]], missed=[])
        )
        self.assertEqual(candidate["confirmation"], "partial")
        self.assertEqual(candidate["status"], "infeasible")
        self.assertEqual(candidate["margins"], {"constraints.0": -0.5, "constraints.1": -0.25})

    def test_tied_scores_still_select_a_nondominated_design(self):
        # Three sections trade off within the score tolerance. The first
        # design loses to the second on the left without gaining elsewhere.
        rows = [dict(id=str(i), conditions={"power": i}) for i in range(4)]
        task = dict(
            grid=dict(x=[0, 1, 2], y=[0, 1]), units={"power": "W"}, targets={"V": "V"},
            models={"m": dict(kind="mlp", epochs=1, width=4)},
            cases=[dict(row, split="val" if i == 1 else "train", truth={"V": [[i]*3]*2})
                   for i, row in enumerate(rows)],
        )
        plan = dict(
            cases=rows[:1], variables={"conditions.power": [0, 1, 2, 3]},
            objectives=[dict(field="V", unit="V", spatial="max", section=dict(axis="x", at=i),
                             goal="min", scale=1) for i in range(3)],
        )
        run, folder = self.base / "run", self.base / "search"
        pl_field.fit(self.write("train.json", task), run)
        pl_field.search(run, self.write("plan.json", plan), folder)
        requests = json.loads((folder / "requests.json").read_text())["cases"]
        for row, offsets in zip(requests, [(2, 1, 2), (0, 1, 2), (2, 0, 1), (1, 2, 0)]):
            row["truth"] = {"V": [[1 + 0.75e-12 * k for k in offsets]] * 2}
        result = confirm(folder, self.write("ref.json", dict(targets={"V": "V"}, cases=requests)), self.base / "ref")
        self.assertEqual(result["front"], ["d000001", "d000002", "d000003"])
        self.assertEqual(result["best"], "d000001")
