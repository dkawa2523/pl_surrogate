"""Plot saved values without a training run or model."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from pl_field import plot


class SavedPlot(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "view.png"

    def save(self, grid, values, times=None, mask=None, **layout):
        spec = dict(grid=grid, targets={"T": "K"}, **layout)
        row = dict(id="probe", input_id="old", file="values.npz", times=times or [0], timed=times is not None)
        if mask is not None:
            spec["masks"] = {"T": "valid"}
            row["support"] = "mask.npz"
            np.savez(self.root / row["support"], valid=mask)
        np.savez(self.root / row["file"], T=values)
        (self.root / "index.json").write_text(json.dumps(dict(spec=spec, cases=[row])))

    def render(self, frame=0, **options):
        from matplotlib.figure import Figure
        save = Figure.savefig
        with patch.object(Figure, "savefig", autospec=True, side_effect=save) as output:
            plot(self.root, "T", "probe", frame, self.out, **options)
        self.assertTrue(self.out.read_bytes().startswith(b"\x89PNG"))
        return output.call_args.args[0].axes

    def test_physical_line_and_steady_label(self):
        self.save({"x": [0, .1, 1]}, [[300., 302., 297.]])
        ax, = self.render()
        self.assertIn("steady", ax.get_title())
        self.assertEqual(ax.get_ylabel(), "T [K]")
        np.testing.assert_allclose(ax.lines[0].get_xdata(), [0, .1, 1])
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [300, 302, 297])

    def test_surface_values_are_already_on_local_axes(self):
        surface = dict(origin=[0, .25, 0], basis=[[1, 0, 0], [0, 0, 1]])
        values = [[300., 303.], [301., 304.]]
        self.save({"x": [0, 1], "y": [0, 1]}, [values], [.2], surface=surface)
        ax, _ = self.render()
        self.assertEqual([ax.get_xlabel(), ax.get_ylabel()], ["u [m]", "v [m]"])
        self.assertIn("0.2 s", ax.get_title())
        self.assertTrue(any("(0, 0.25, 0)" in text.get_text() for text in ax.figure.texts))
        np.testing.assert_allclose(ax.collections[0].get_array().reshape(2, 2), values)

    def test_volume_cut_requires_physical_position_and_preserves_domain(self):
        grid = dict(x=[0., .3, .5], y=[1., 2., 4.], z=[0., 1.])
        z, y, x = np.meshgrid(grid["z"], grid["y"], grid["x"], indexing="ij")
        values = 300 + x + 2*y + 4*z
        mask = np.ones_like(values)
        mask[0, 1, 2] = 0
        mask[1, 0, 0] = 0  # outside the interpolation stencil
        self.save(grid, np.stack([values, values+10]), [.1, .4], mask)
        for options in ({}, dict(axis="x", at=.6)):
            with self.assertRaises(ValueError):
                plot(self.root, "T", "probe", 1, self.out, **options)
        ax, scale = self.render(1, axis="x", at=.4)
        self.assertIn("0.4 s", ax.get_title())
        self.assertIn("x=0.4 m", ax.get_title())
        self.assertEqual([ax.get_xlabel(), ax.get_ylabel(), scale.get_ylabel()], ["y [m]", "z [m]", "T [K]"])
        field = ax.collections[0].get_array().reshape(2, 3)
        self.assertTrue(field.mask[0, 1])
        np.testing.assert_allclose(field[1], [316.4, 318.4, 322.4])
        self.out = self.root / "on_node.png"
        node, _ = self.render(1, axis="x", at=.1 + .2)
        cut = node.collections[0].get_array().reshape(2, 3)[0]
        self.assertFalse(np.ma.is_masked(cut))
        np.testing.assert_allclose(cut, [312.3, 314.3, 318.3])
