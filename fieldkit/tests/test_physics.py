import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pl_field import audit, evaluate_physics, fit


def vec(*a):
    return torch.tensor(a, dtype=torch.float64)


class EquationChecks(unittest.TestCase):
    def test_temperature_table_scopes_range_to_required_samples_and_preserves_gradient(self):
        T = vec(280, 315)[None].requires_grad_()
        terms = dict(name="rate", expr="k*density-offset", region="right", unit="mol/m3/s", weight=1,
                     coefficients={
                         "k": dict(argument="T", argument_unit="K", unit="1/s", source="example v1",
                                   table=[[300, 1], [310, 2], [320, 5]]),
                         "density": dict(input="c", range=[0, 3], unit="mol/m3", source="known v1"),
                         "offset": dict(value=3, unit="mol/m3/s", source="example v1"),
                     })
        args = dict(axes={"x": vec(0, 1)}, t=vec(0), fields={"T": T}, inputs={"c": vec(-1, 2)[None]})
        loss, _ = evaluate_physics([terms], **args)
        self.assertAlmostEqual(loss.item(), 16.)
        torch.testing.assert_close(torch.autograd.grad(loss, T)[0], vec(0, 4.8)[None])
        for expr in ("dx(k)", "dx(density)"):
            with self.subTest(expr=expr), self.assertRaisesRegex(ValueError, "outside range"):
                evaluate_physics([dict(terms, expr=expr)], **args)
        # A float32 endpoint should equal the same decimal in the JSON table.
        terms["coefficients"]["k"]["table"] = [[0, 0], [.1, 1]]
        args["fields"]["T"] = torch.tensor([[0., .1]])
        _, report = evaluate_physics([dict(terms, expr="k-1")], **args)
        self.assertEqual(report["rate"]["max_abs"], 0.)

    def setUp(self):
        self.x, self.y = vec(0, 0.2, 0.4, 0.6, 0.8), vec(0, 0.1, 0.4, 0.9)
        self.t = vec(0, 0.2, 0.7)
        self.T, self.Y, self.X = torch.meshgrid(self.t, self.y, self.x, indexing="ij")
        self.axes = (self.x, self.y, self.t)

    def test_line_has_no_hidden_transverse_measure_or_derivative(self):
        x = vec(0, .5, 2.)
        a = torch.tensor(1., dtype=x.dtype, requires_grad=True)
        u = vec(0, 0, 1)[None] * a
        config = dict(axes={"x": x}, t=vec(0), timed=False)
        term = dict(name="line", expr="u", unit="K", weight=1.)
        loss, result = evaluate_physics([term], {"u": u}, {}, **config)
        self.assertAlmostEqual(float(loss.detach()), .375)
        self.assertAlmostEqual(torch.autograd.grad(loss, a)[0].item(), .75)
        self.assertAlmostEqual(result["line"]["measure_total"], 2.)
        self.assertEqual(result["line"]["worst_index_tx"], [0, 2])
        for option in (dict(expr="dy(u)"), dict(expr="dt(u)"), dict(measure="axisymmetric"),
                       dict(region="top"), dict(region="initial")):
            with self.subTest(option=option), self.assertRaises(ValueError):
                evaluate_physics([dict(term, **option)], {"u": u}, {}, **config)
        centers = vec(.5, 1.5, 2.5)
        cells = dict(axes={"x": centers}, t=vec(0), grid={"x_edges": [0., 1., 2., 3.]})
        _, samples = evaluate_physics([term], {"u": u}, {}, **cells)
        self.assertAlmostEqual(samples["line"]["measure_total"], 3.)
        with self.assertRaisesRegex(ValueError, "cell centers"):
            evaluate_physics([dict(term, region="right")], {"u": u}, {}, **cells)

    def test_cell_faces_must_match_the_equation_axes(self):
        centers = vec(.25, .75)
        term = dict(name="heat", expr="T", unit="K", weight=1.)
        field = vec(1, 2).expand(1, 2, 2).requires_grad_()
        args = ([term], {"T": field}, {}, centers, centers, vec(0))
        grid = dict(x_edges=[0, .5, 1], y_edges=[0, .5, 1])
        loss, report = evaluate_physics(*args, grid=dict(grid, x=centers.requires_grad_(), x_edges=vec(0, .5, 1)))
        self.assertAlmostEqual(report["heat"]["signed_integral"], 1.5)
        torch.testing.assert_close(torch.autograd.grad(loss, field)[0], field / 2)
        for invalid in (dict(grid, x_edges=[0, 2, 1]), dict(grid, x_edges=[0, 1, 2]),
                        dict(x_edges=grid["x_edges"]), dict(x=[0, 1])):
            with self.subTest(grid=invalid), self.assertRaises(ValueError):
                evaluate_physics(*args, grid=invalid)

    def test_volume_operators_use_real_axes_and_face_area(self):
        z = vec(-1, -.3, .2, .4, 1., 2.)
        mesh = torch.meshgrid(self.t, z, self.y, self.x, indexing="ij")
        coords = {k: q.clone().requires_grad_() for k, q in zip("tzyx", mesh)}
        t, zc, y, x = coords.values()
        gain = torch.tensor(2., dtype=x.dtype, requires_grad=True)
        u = gain * zc.square() + x.square() + 3 * y.square() + t.square()
        terms = [
            dict(name="bulk", expr="laplace(u)-11", region="interior", unit="K/m²", weight=1.),
            dict(name="flux", expr="dz(u)-8", region="back", unit="K/m"),
            dict(name="charge", expr="poisson(u,2,-24)", region="interior", unit="1"),
            dict(name="mass", expr="continuity(u,x,y,z,2*t+3)", unit="1"),
        ]
        for method in ("grid", "autograd"):
            loss, result = evaluate_physics(
                [dict(term, method=method) for term in terms], {"u": u}, {},
                axes={"x": self.x, "y": self.y, "z": z}, t=self.t, coordinates=coords,
            )
            self.assertAlmostEqual(float(loss.detach()), 1.)
            self.assertAlmostEqual(torch.autograd.grad(loss, gain, retain_graph=True)[0].item(), 4.)
            self.assertAlmostEqual(result["flux"]["measure_total"], .8 * .9 * .7)
            self.assertEqual(result["flux"]["worst_index_tzyx"][1], len(z) - 1)
            for key in ("flux", "charge", "mass"):
                self.assertLess(result[key]["max_abs"], 1e-10)

    def test_initial_time_and_command_change_are_not_sample_indices(self):
        t = vec(0., .1, .2, .3, .4, .6)
        fields = {"u": t[:, None].expand(-1, len(self.x))}
        term = dict(name="rate", expr="dt(u)-1", unit="K/s")
        args = dict(axes={"x": self.x}, t=t, origin=0.,
                    realized={"P": dict(kind="command", time=[0., .25], drive=[1., 2.],
                                        interpolation="step")})
        _, report = evaluate_physics([dict(term, time=[.3, .6], mask="valid")], fields,
                                     {"valid": fields["u"] >= .4}, **args)
        self.assertAlmostEqual(report["rate"]["max_abs"], 0.)
        with self.assertRaisesRegex(ValueError, "command change"):
            evaluate_physics([term], fields, {}, **args)
        args["realized"]["P"].update(time=[0., .6])
        with self.assertRaisesRegex(ValueError, "command change"):
            evaluate_physics([term], fields, {}, **args)
        # A linear ramp to the final query is continuous over every used interval.
        args["realized"]["P"]["interpolation"] = "linear"
        _, report = evaluate_physics([term], fields, {}, **args)
        self.assertAlmostEqual(report["rate"]["max_abs"], 0.)
        initial = dict(name="start", expr="u", region="initial", unit="K")
        _, report = evaluate_physics([initial], fields, {}, **args)
        self.assertEqual(report["start"]["max_abs"], 0.)
        with self.assertRaisesRegex(ValueError, "origin_time"):
            evaluate_physics([initial], {"u": fields["u"][1:]}, {}, **dict(args, t=t[1:]))

    def test_gauss_law_with_axis_and_nonuniform_spacing(self):
        # V = 2r² + 3z² + 1. Laplacian is 10 in Cartesian, 14 in cylindrical.
        phi = 2 * self.X.square() + 3 * self.Y.square() + 1
        terms = [
            dict(name="flat", expr="poisson(V,2,-20)", region="interior", unit="C/m³"),
            dict(
                name="axis",
                expr="poisson_rz(V,2,-28)",
                region="axis_interior",
                measure="axisymmetric",
                unit="C/m³",
            ),
            dict(name="wrong", expr="poisson(V,2,-21)", region="interior", unit="C/m³"),
        ]
        _, result = evaluate_physics(terms, {"V": phi}, {}, *self.axes)
        self.assertLess(result["flat"]["max_abs"], 1e-11)
        self.assertLess(result["axis"]["max_abs"], 1e-11)
        self.assertEqual(result["axis"]["count"], 3 * 4 * 2)
        self.assertAlmostEqual(result["wrong"]["rms"], 1)
        json.dumps(result, allow_nan=False)

    def test_poisson_coefficient_scale_and_sampled_constant(self):
        x = vec(0, .5, 1).float()
        X = x[None].clone().requires_grad_()
        args = dict(axes={"x": x}, t=x[:1])
        term = dict(name="p", region="interior", expr="poisson(V,e,0)/e", unit="V/m2")
        for scale in (1e-25, 1e20):
            _, data = evaluate_physics([term], {"V": X.square()}, {"e": torch.full_like(X, scale)}, **args)
            self.assertAlmostEqual(data["p"]["max_abs"], 2., places=5)
        # All samples of e equal one, but de/dx = -1/4 at the center.
        eps = 1 + X * (X - .5) * (X - 1)
        with self.assertRaisesRegex(ValueError, "varying permittivity"):
            evaluate_physics([dict(term, method="autograd")], {"V": X}, {"e": eps},
                             coordinates={"x": X}, **args)

    def test_piecewise_permittivity_flux(self):
        # D constant through an interface halfway between x=.2 and x=.4.
        phi = vec(0, 0.2, 0.35, 0.45, 0.55).expand_as(self.X)
        eps = vec(1, 1, 2, 2, 2).expand_as(self.X)
        term = dict(name="match", expr="poisson(V,eps,0)", region="interior", unit="C/m³")
        _, result = evaluate_physics([term], {"V": phi}, {"eps": eps}, *self.axes)
        self.assertLess(result["match"]["max_abs"], 1e-12)

        # A declared face may differ from the midpoint by less than one float32 ULP.
        x = torch.arange(5, dtype=torch.float32) + 10_000
        faces = [9999.5, 10000.5, 10001.50008, 10002.5, 10003.5, 10004.5]
        distance = x.double() - faces[2]
        phi = torch.where(distance < 0, distance, distance / 2)
        _, result = evaluate_physics([term], {"V": phi[None]}, {"eps": vec(1, 1, 2, 2, 2)[None]},
                                     axes={"x": x}, t=x[:1] * 0, grid={"x_edges": faces})
        self.assertLess(result["match"]["max_abs"], 1e-12)

    def test_contact_conserves_flux_and_needs_both_sides(self):
        # Total resistance .5/1 + .75 + .5/2 = 1.5, q = 6/1.5.
        face = dict(axis="x", position=.5, resistance="Rc")
        heat = dict(name="q", expr="face_flux(T,k)", region="interface", interface=face,
                    unit="W/m2", weight=1.)
        bulk = dict(name="bulk", expr="conduction(T,k)", region="interior", interface=face, unit="W/m3")
        T = vec(10, 9, 4.5, 4).expand(1, 3, 4)
        rc = T.new_tensor(.75, requires_grad=True)
        args = dict(fields={"T": T}, inputs={"k": vec(1, 1, 2, 2).expand_as(T), "Rc": rc.expand_as(T)},
                    axes={"x": vec(0, .25, .75, 1), "y": vec(0, 3, 4)}, t=vec(0))
        loss, report = evaluate_physics([heat, bulk], **args)
        self.assertAlmostEqual(report["q"]["signed_integral"], 16.)
        self.assertLess(report["bulk"]["max_abs"], 1e-12)
        self.assertAlmostEqual(torch.autograd.grad(loss, rc)[0].item(), -32 / 1.125)
        _, check = evaluate_physics([dict(heat, expr="face_flux(T,k)-8*x")], **args)
        self.assertAlmostEqual(check["q"]["max_abs"], 0.)
        for change in (dict(position=.4), dict(resistance=-1)):
            with self.assertRaises(ValueError):
                evaluate_physics([dict(heat, interface=face | change)], **args)
        args["inputs"]["valid"] = vec(1, 1, 0, 1).expand_as(T)
        with self.assertRaisesRegex(ValueError, "outside the domain"):
            evaluate_physics([heat], masks={"T": "valid"}, **args)

    def test_wall_flux_balances_transient_inventory(self):
        # c=2-t, Jx=x, so the loss per unit area is length * duration.
        wall = dict(name="out", expr="normal(J,0)", region="right", unit="mol/m2/s")
        terms = [wall, dict(wall, name="in", region="left"),
                 dict(name="gas", expr="continuity(c,J,0,0)", unit="mol/m3/s")]
        fields = {"c": 2 - self.T, "J": self.X}
        _, report = evaluate_physics(terms, fields, {}, *self.axes)
        self.assertLess(report["gas"]["max_abs"], 1e-12)
        self.assertAlmostEqual(report["out"]["signed_integral"], .8 * .9 * .7)
        self.assertAlmostEqual(report["in"]["signed_integral"], 0.)
        with self.assertRaisesRegex(ValueError, "boundary"):
            evaluate_physics([dict(wall, expr="dx(normal(J,0))")], fields, {}, *self.axes)

    def test_small_steps_with_large_origins_and_backgrounds(self):
        x = 1 + vec(0, 1, 3, 5, 9) * 1e-9
        t = vec(0, 1, 3, 8) * 1e-9
        shape = (len(t), len(self.y), len(x))
        fields = {"T": x.new_full(shape, 300.), "u": (x - 1).square().expand(shape)}
        terms = [dict(name="steady", expr="dt(T)", unit="K/s"),
                 dict(name="curvature", expr="dxx(u)-2", unit="1")]
        _, report = evaluate_physics(terms, fields, {}, x, self.y, t)
        self.assertEqual(report["steady"]["max_abs"], 0.)
        self.assertLess(report["curvature"]["max_abs"], 1e-12)

    def test_autograd_pinn_and_grid_training_gradients(self):
        coords = {k: v.clone().requires_grad_() for k, v in zip("tyx", (self.T, self.Y, self.X))}
        param = torch.tensor(2.0, requires_grad=True, dtype=torch.float64)
        phi = param * coords["x"].square() + coords["y"]
        term = dict(
            name="eq", expr="laplace(V)-3", region="interior", unit="V/m²", scale=2, weight=3
        )
        for method in ("grid", "autograd"):
            loss, _ = evaluate_physics(
                [dict(term, method=method)],
                {"V": phi},
                {},
                *self.axes,
                coordinates=coords,
                training=True,
            )
            (grad,) = torch.autograd.grad(loss, param, retain_graph=True)
            self.assertAlmostEqual(float(loss.detach()), 0.75)
            self.assertAlmostEqual(float(grad), 3.0)

        # The permittivity expression as a whole must be spatially constant.
        eps = {"a": self.X, "b": 2 - self.X}
        term = dict(name="p", method="autograd", expr="poisson(V,a+b,-8)", unit="C/m³")
        _, report = evaluate_physics([term], {"V": phi}, eps, *self.axes, coordinates=coords)
        self.assertEqual(report["p"]["max_abs"], 0.)
        with self.assertRaisesRegex(ValueError, "varying permittivity"):
            evaluate_physics([dict(term, expr="poisson(V,a+1,-8)")], {"V": phi}, eps,
                             *self.axes, coordinates=coords)

    def test_unobserved_field_needs_an_active_gradient(self):
        # This checks learning a gradient only. An absolute voltage needs a reference.
        train = dict(id="a", split="train", conditions={"sigma": 1})
        job = dict(
            grid=dict(x=[0, 1], y=[0, 1]),
            targets={"V": "V"},
            physical_scales={"V": 1},
            units={"sigma": "S/m"},
            models={"pin": dict(kind="coordinate", epochs=1, width=4)},
            physics=[
                dict(name="flux", expr="sigma*(dx(V)-1)", method="autograd", unit="A/m2", weight=1)
            ],
            cases=[
                train,
                dict(id="b", split="val", conditions={"sigma": 2}, truth={"V": [[0, 1], [0, 1]]}),
            ],
        )
        with TemporaryDirectory() as root:
            src = Path(root) / "task.json"
            src.write_text(json.dumps(job))
            fit(src, Path(root) / "conducting")
            bad = dict(job, physics=[dict(job["physics"][0], expr="dx(typo)")])
            src.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "flux.*typo"):
                audit(src)
            train["conditions"]["sigma"] = 0
            src.write_text(json.dumps(job))
            with self.assertRaisesRegex(ValueError, "gradient"):
                fit(src, Path(root) / "insulator")

    def test_autograd_distinguishes_missing_coordinate_links_from_constants(self):
        x = self.X.clone().requires_grad_()
        y = self.Y.clone().requires_grad_()
        term = dict(name="slope", method="autograd", expr="dx(k*u)", unit="1", region="right")

        def slope(u, k, coord=x):
            return evaluate_physics([term], {"u": u}, {"k": k}, *self.axes,
                                    coordinates={"x": coord, "y": y})[1]["slope"]["rms"]

        self.assertAlmostEqual(slope(x, x), 2 * self.x[-1].item())
        self.assertEqual(slope(y, torch.ones_like(x, requires_grad=True)), 0.)
        normalized = x / 2
        with self.assertRaisesRegex(ValueError, "physical"):
            slope(2 * normalized, torch.ones_like(x), normalized)
        with self.assertRaisesRegex(ValueError, "disconnected"):
            slope(x.square(), torch.ones_like(x), x.clone())
        with self.assertRaisesRegex(ValueError, "disconnected"):
            slope(x, x.detach().requires_grad_())

    def test_grid_residual_needs_only_its_stencil(self):
        v = self.X.clone()
        v[:, :, [0, -1]] = float("nan")
        terms = [dict(name="field", expr="dx(V)-1", mask="center", unit="V/m")]
        masks = {"center": self.X == 0.4, "valid": torch.isfinite(v)}
        _, result = evaluate_physics(terms, {"V": v}, masks, *self.axes)
        self.assertLess(result["field"]["max_abs"], 1e-12)
        # A model can return finite values even where the field is undefined.
        domain = {"V": "valid"}
        _, masked = evaluate_physics(terms, {"V": self.X}, masks, *self.axes, masks=domain)
        self.assertEqual(masked, result)
        masks["valid"][:, :, 1] = False
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            evaluate_physics(terms, {"V": self.X}, masks, *self.axes, masks=domain)
        self.assertTrue(torch.isfinite(self.X).all())
        v[:, :, 1] = float("nan")
        with self.assertRaises(ValueError):
            evaluate_physics(terms, {"V": v}, masks, *self.axes)

    def test_only_referenced_quantities_must_share_the_equation_grid(self):
        x = self.X.clone().requires_grad_()
        fields = {"V": 2 * x, "volume": x.unsqueeze(1), "phasor": 1j * x}
        inputs = {"line": x[0, 0], "slice": x[0] > 0}
        term = dict(name="slope", expr="dx(V)-2", unit="V/m")
        coords = {"x": x, "y": self.y}
        for method in ("grid", "autograd"):
            _, report = evaluate_physics(
                [dict(term, method=method)], fields, inputs, *self.axes,
                coordinates=coords, masks={"volume": "unneeded"},
            )
            self.assertLess(report["slope"]["max_abs"], 1e-12)

        with self.assertRaisesRegex(ValueError, "real"):
            evaluate_physics([dict(term, expr="phasor")], fields, inputs, *self.axes)
        # Even a broadcastable mask or differentiating coordinate is not aligned.
        for change, masks in [
            (dict(expr="field('volume')"), {}),
            (dict(expr="input('line')"), {}),
            (dict(mask="slice"), {}),
            ({}, {"V": "slice"}),
            (dict(method="autograd", expr="dy(V)"), {}),
        ]:
            with self.subTest(change=change, masks=masks), self.assertRaisesRegex(ValueError, "shape"):
                evaluate_physics([dict(term, **change)], fields, inputs, *self.axes,
                                 coordinates=coords, masks=masks)

    def test_equal_shapes_on_different_meshes_are_not_colocated(self):
        term = dict(name="difference", expr="T", unit="K")
        job = dict(
            grid={"x": [0, 1, 2]}, targets={"T": "K"}, units={"known": "K"},
            map_grids={"source": dict(maps=["known"], grid={"x": [0, .25, 2]})},
            models={"pin": dict(kind="coordinate", epochs=1, width=4)}, physics=[term],
            cases=[dict(id=s, split=s, maps={"known": [0, 1, 2]}, truth={"T": [0, 0, 0]})
                   for s in ("train", "val")],
        )
        with TemporaryDirectory() as root:
            src = Path(root) / "task.json"
            src.write_text(json.dumps(job))
            audit(src)
            term["expr"] = "T-known"
            src.write_text(json.dumps(job))
            with self.assertRaisesRegex(ValueError, "difference.*known"):
                audit(src)

    def test_masked_ratio_and_derivative_have_different_supports(self):
        coords = {k: v.clone().requires_grad_() for k, v in zip("tyx", (self.T, self.Y, self.X))}
        a = torch.tensor(2., dtype=torch.float64, requires_grad=True)
        fields = {"u": a * coords["x"]}
        masks = {"positive": self.X > 0}
        term = dict(name="r", expr="dx(u)+u/x-3", mask="positive", unit="1", weight=1)
        for method in ("grid", "autograd"):
            for training in (False, True):
                loss, report = evaluate_physics(
                    [dict(term, method=method)], fields, masks, *self.axes,
                    coordinates=coords, training=training,
                )
                self.assertAlmostEqual(loss.item(), 1.)
                if training:
                    self.assertAlmostEqual(torch.autograd.grad(loss, a, retain_graph=True)[0].item(), 4.)
                else:
                    self.assertAlmostEqual(report["r"]["rms"], 1.)
        # The first positive grid point really needs u/x at zero in this expression.
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            evaluate_physics([dict(term, expr="dx(u/x)")], fields, masks, *self.axes)

        # A detached coefficient is constant only in the initial frame.
        data = {"k": torch.where(self.T == 0, 2., self.X)}
        initial = dict(name="r", expr="dx(k*u)-4", method="autograd", region="initial", unit="1")
        _, report = evaluate_physics([initial], fields, data, *self.axes, coordinates=coords)
        self.assertEqual(report["r"]["max_abs"], 0.)
        with self.assertRaisesRegex(ValueError, "spatially varying"):
            evaluate_physics([dict(initial, expr="dt(dx(k*u))")], fields, data, *self.axes, coordinates=coords)

    def test_outer_derivative_cannot_use_undefined_boundary_residuals(self):
        x = torch.linspace(0, 1, 9, dtype=torch.float64)
        X = x.expand(1, 5, -1)
        term = dict(name="r", expr="dx(poisson(u,1,0))+6", region="interior", unit="1")
        args = ({"u": X**3}, {"valid": (X > x[1]) & (X < x[-2])}, x, self.x, vec(0))
        with self.assertRaisesRegex(ValueError, "interior"):
            evaluate_physics([term], *args)
        _, report = evaluate_physics([dict(term, mask="valid")], *args)
        self.assertEqual(report["r"]["count"], 15)
        self.assertLess(report["r"]["max_abs"], 1e-12)

    def test_masked_time_integral_excludes_inactive_intervals(self):
        t = vec(0, 1, 3, 4, 5, 8)
        valid = ((t != 0) & (t != 4))[:, None, None].expand(-1, len(self.y), len(self.x))
        term = dict(name="linear", expr="t", mask="valid", unit="s")
        _, result = evaluate_physics([term], {}, {"valid": valid}, self.x, self.y, t)
        # Integrate t over [1,3] and [5,8] on a 0.8 x 0.9 rectangle.
        self.assertAlmostEqual(result["linear"]["signed_integral"], (4 + 19.5) * 0.8 * 0.9)

    def test_boundary_normalization_partial_constraint_and_units(self):
        # Constant 2 V error over the entire left side, independent of grid width.
        fields = {"V": 2 + 3 * self.X}
        mask = (self.Y >= 0.4).double()
        terms = [
            dict(name="wall", expr="V", region="left", weight=1.0, loss="mae", unit="V"),
            dict(name="ef", expr="-dx(V)+3", unit="V/m"),
            dict(
                name="cv",
                expr="input('a.b') - 1",
                region="bottom",
                measure="axisymmetric",
                unit="K",
                tolerance=0.5,
            ),
            dict(
                name="hot",
                expr="V-1",
                relation="le",
                region="left",
                mask="active",
                time=[0.2, 0.2],
                weight=2.0,
                loss="huber",
                delta=0.5,
                unit="V",
            ),
        ]
        loss, report = evaluate_physics(
            terms, fields, {"a.b": self.X * 0, "active": mask}, *self.axes
        )
        self.assertAlmostEqual(float(loss), 2 + 2 * 0.375)
        self.assertAlmostEqual(report["wall"]["rms"], 2.0)
        self.assertLess(report["ef"]["max_abs"], 1e-12)
        self.assertEqual(report["hot"]["count"], 2)
        self.assertAlmostEqual(report["cv"]["signed_integral"], -math.pi * 0.8**2 * 0.7)
        self.assertAlmostEqual(report["cv"]["violation_fraction"], 1.0)

    def test_transient_balance_and_excluded_singularity(self):
        term = dict(name="balance", expr="continuity(n,jx,jy,2*t+3)", unit="1/(m³ s)")
        fields = {"n": self.T.square(), "jx": self.X, "jy": 2 * self.Y}
        _, result = evaluate_physics([term], fields, {}, *self.axes)
        self.assertLess(result["balance"]["max_abs"], 1e-12)
        p = torch.tensor(1.0, requires_grad=True)
        loss, _ = evaluate_physics(
            [dict(name="ratio", expr="v/x", mask="right", weight=1.0, unit="V/m")],
            {"v": p * self.X},
            {"right": self.X > 0},
            *self.axes,
            training=True,
        )
        loss.backward()
        self.assertAlmostEqual(float(p.grad), 2.0)

    def test_invalid_expressions_empty_area_and_duplicate_names_fail(self):
        term = dict(name="law", expr="V", unit="V")
        for expr in ["__import__('os')", "V.__class__", "V[0]", "V/0", "missing", "x**t"]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                evaluate_physics([dict(term, expr=expr)], {"V": self.X}, {}, *self.axes)
        for terms in [
            [term, term],
            [dict(term, time=[10, 11])],
            [dict(term, scale=0)],
            [dict(term, method="autograd")],
            [dict(term, weight=-1)],
        ]:
            with self.assertRaises(ValueError):
                evaluate_physics(terms, {"V": self.X}, {}, *self.axes)

    def test_optional_empty_support_is_not_zero_error(self):
        term = dict(name="pulse", expr="V", unit="V", optional=True)
        absent = dict(term, time=[10, 11], expr="V/x")
        _, result = evaluate_physics([absent], {"V": self.X}, {}, *self.axes)
        self.assertEqual(result["pulse"]["count"], 0)
        self.assertNotIn("rms", result["pulse"])
        for bad in (dict(relation="oops"), dict(expr="dx(V,V)"), dict(expr="input('missing')")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "pulse"):
                evaluate_physics([dict(absent, **bad)], {"V": self.X}, {}, *self.axes)
        with self.assertRaises(ValueError):
            evaluate_physics([term], {}, {}, *self.axes)

    def test_coupled_queries_hold_other_coordinates_fixed(self):
        x = vec(0, .5, 1.5, 2.)
        X = x[None].clone().requires_grad_()
        gain = vec(2).requires_grad_()
        # At each point d(mean(X))/dX_i = 1/4. Differentiating a sum would
        # mix the other three outputs into the requested slope and curvature.
        u = gain * X * (X - X.mean())
        terms = [
            dict(name="slope", method="autograd", expr="dx(u)-3.5*x+2", unit="K/m"),
            dict(name="bend", method="autograd", expr="dxx(u)-2", unit="K/m²", weight=1),
        ]
        loss, report = evaluate_physics(terms, {"u": u}, {}, axes={"x": x}, t=vec(0), coordinates={"x": X})
        self.assertEqual(report["slope"]["max_abs"], 0.)
        self.assertEqual(loss.item(), 1.)
        self.assertAlmostEqual(torch.autograd.grad(loss, gain)[0].item(), 3.)
