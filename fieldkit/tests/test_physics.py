import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from pl_field import evaluate_physics, fit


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
            train["conditions"]["sigma"] = 0
            src.write_text(json.dumps(job))
            with self.assertRaisesRegex(ValueError, "gradient"):
                fit(src, Path(root) / "insulator")

    def test_grid_residual_needs_only_its_stencil(self):
        v = self.X.clone()
        v[:, :, [0, -1]] = float("nan")
        terms = [dict(name="field", expr="dx(V)-1", mask="center", unit="V/m")]
        masks = {"center": self.X == 0.4}
        _, result = evaluate_physics(terms, {"V": v}, masks, *self.axes)
        self.assertLess(result["field"]["max_abs"], 1e-12)
        v[:, :, 1] = float("nan")
        with self.assertRaises(ValueError):
            evaluate_physics(terms, {"V": v}, masks, *self.axes)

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
        absent = dict(term, time=[10, 11])
        _, result = evaluate_physics([absent], {"V": self.X}, {}, *self.axes)
        self.assertEqual(result["pulse"]["count"], 0)
        self.assertNotIn("rms", result["pulse"])
        with self.assertRaises(ValueError):
            evaluate_physics([term], {}, {}, *self.axes)
