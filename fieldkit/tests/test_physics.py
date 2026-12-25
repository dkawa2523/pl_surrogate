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
    def setUp(self):
        self.x, self.y = vec(0, 0.2, 0.4, 0.6, 0.8), vec(0, 0.1, 0.4, 0.9)
        self.t = vec(0, 0.2, 0.7)
        self.T, self.Y, self.X = torch.meshgrid(self.t, self.y, self.x, indexing="ij")
        self.axes = (self.x, self.y, self.t)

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

    def test_piecewise_permittivity_flux(self):
        # D constant through an interface halfway between x=.2 and x=.4.
        phi = vec(0, 0.2, 0.35, 0.45, 0.55).expand_as(self.X)
        eps = vec(1, 1, 2, 2, 2).expand_as(self.X)
        term = dict(name="match", expr="poisson(V,eps,0)", region="interior", unit="C/m³")
        _, result = evaluate_physics([term], {"V": phi}, {"eps": eps}, *self.axes)
        self.assertLess(result["match"]["max_abs"], 1e-12)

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
