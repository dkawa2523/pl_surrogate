"""Known dimensions, material assignment, contact and wiring under design changes."""

import unittest

import numpy as np

from pl_field import encode_geometry


def circle(x, y, r, **attributes):
    return dict(shape="circle", center=[x, y], radius=r, **attributes)


class AssemblyTests(unittest.TestCase):
    def test_material_cannot_replace_an_absent_geometry_channel(self):
        part = dict(shape="box", size=[1], center=[.5], material="base")
        g = dict(parts={"rod": part}, materials={})
        for key in ("bc_T", "boundary_T", "link_thermal", "contact", "port_P",
                    "solid_wall", "sdf_wall", "near_k"):
            g["materials"]["base"] = {key: 300}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                encode_geometry(g, [0, .5, 1], channels=["geom_" + key])
        g["materials"]["base"] = {"bc_300": 2, "contact_resistance": 3}
        fields = encode_geometry(g, [0, .5, 1])
        np.testing.assert_array_equal(fields["geom_bc_300"], [2, 2, 2])
        np.testing.assert_array_equal(fields["geom_contact_resistance"], [3, 3, 3])

    def test_interval_gap_contact_and_boundary(self):
        tip = dict(shape="box", size=[1], center=[1.5], boundary={"T": 300})
        g = dict(parts=dict(tip=tip, base=dict(shape="box", size=[1], center=[0.5])),
                 links=[dict(a="tip", b="base", contact=True)])
        x = [-0.5, 0.25, 1, 1.5, 3]
        field = encode_geometry(g, x)
        np.testing.assert_allclose(field["geom_sdf"], [0.5, -0.25, 0, -0.5, 1])
        self.assertEqual(field["geom_bc_T"][2], 300)
        self.assertEqual(field["geom_contact"][2], 1)
        tip["boundary"]["T"] = 0
        grounded = encode_geometry(g, x)
        self.assertFalse(grounded["geom_bc_T"].any())
        self.assertEqual(grounded["geom_boundary_T"][2], 1)
        tip["center"][0] += 1e-5
        with self.assertRaisesRegex(ValueError, "contact"):
            encode_geometry(g, x)

    def test_rotated_boxes_and_partial_face_contact(self):
        base = dict(shape="box", center=[0, 0, 0], size=[2, 4, 6], angle_deg=[90, 0, 90])
        tip = dict(shape="box", center=[1.5, 0, 2], size=[1, 2, 4], parent="base", role="probe")
        g = dict(parts=dict(tip=tip, base=base), bounds=[-3, -1, -2, 4, 2, 2],
                 links=[dict(a="base", b="tip", contact=True, couplings={"thermal": 4})])
        # x→y, y→z, z→x. The common face at y=1 spans [0,3] × [-1,1].
        axes = ([-3, 2, 4, 5], [1, 1.5], [0, 1, 3])
        field = encode_geometry(g, *axes)
        self.assertEqual(field["geom_contact"][0, 0, 1], 6)
        self.assertEqual(field["geom_link_thermal"][0, 0, 1], 4)
        self.assertEqual(field["geom_sdf_probe"][0, 1, 1], -0.5)
        self.assertAlmostEqual(field["geom_sdf_probe"][2, 1, 3], np.sqrt(5))
        tip["center"][0] -= .00001
        with self.assertRaisesRegex(ValueError, "overlap"):
            encode_geometry(g, *axes, channels=["geom_count"])
        tip["center"] = [1.5, 0, 5]
        del g["bounds"]
        with self.assertRaisesRegex(ValueError, "contact"):
            encode_geometry(g, *axes)
        base["angle_deg"] = 5
        with self.assertRaisesRegex(ValueError, "angle_deg"):
            encode_geometry(g, *axes)

    def test_mirrored_connections_need_a_volume_to_disambiguate(self):
        def box(x, z):
            return dict(shape="box", size=[.2] * 3, center=[x, 0, z])

        # The common endpoint sorts after 'down' and before 'up'.
        g = dict(parts=dict(down=box(0, -.5), up=box(0, .5), feed=box(.35, 0)),
                 links=[dict(a="down", b="feed", couplings={"electric": 2.5})])
        plane = dict(origin=[0, 0, 0], basis=[[0, 1, 0], [1, 0, 0]])
        x, y, z = [-.5, 0, .5], [-.5, 0, .5], [-.5, 0, .5]
        key = "geom_link_electric"
        before = encode_geometry(g, x, y, z)
        g["links"][0]["a"] = "up"
        after = encode_geometry(g, x, y, z, channels=["geom_sdf", key])
        surface = encode_geometry(g, y, x, surface=plane, channels=[key])
        # The two wires look identical on z=0, despite different connections.
        np.testing.assert_array_equal(surface[key], before[key][1].T)
        np.testing.assert_array_equal(before["geom_sdf"], after["geom_sdf"])
        np.testing.assert_array_equal(before[key], after[key][::-1])
        self.assertGreater(before[key][0, 0, 0], after[key][0, 0, 0])
        with self.assertRaisesRegex(ValueError, "unavailable"):
            encode_geometry(g, x, y, z, channels=["geom_link_thermal"])

    def test_contact_parent_motion_and_material_follow_part(self):
        grid = np.arange(0, 5, 0.5)
        base = {"shape": "box", "center": [2, 1], "size": [2, 1], "material": "Al"}
        tip = circle(1.5, 0, 0.5, parent="base", material="Cu")
        assembly = {
            "parts": {"tip": tip, "base": base},
            "materials": {"Cu": {"k": 400}, "Al": {"k": 205}, "air": {"k": 0.026}},
            "background": "air",
            "min_gap": 0.1,
            "links": [{"a": "base", "b": "tip", "min_gap": 0, "max_gap": 0}],
            "bounds": [0, 0, 4, 4],
        }
        field = encode_geometry(assembly, grid, grid)
        self.assertEqual(field["geom_k"][2, 7], 400)
        self.assertEqual(field["geom_k"][2, 4], 205)
        base["angle_deg"] = 90
        field = encode_geometry(assembly, grid, grid)
        self.assertEqual(field["geom_k"][2, 7], 0.026)
        self.assertEqual(field["geom_k"][5, 4], 400)
        self.assertAlmostEqual(field["geom_sdf"][5, 4], -0.5)
        tip["center"][0] += 0.01
        with self.assertRaisesRegex(ValueError, "gap"):
            encode_geometry(assembly, grid, grid)

    def test_subgrid_interference_and_pairwise_clearance(self):
        # No sampled point lies in either bar, even where their interiors cross.
        grid = np.array([-5.0, 5.0])
        a = {"shape": "box", "center": [0, 0], "size": [2, 0.02]}
        b = {"shape": "box", "center": [0, 0], "size": [0.02, 2]}
        assembly = {"parts": {"a": a, "b": b}, "min_gap": 0.005}
        with self.assertRaisesRegex(ValueError, "overlap"):
            encode_geometry(assembly, grid, grid)
        b["center"] = [1.014, 0]
        with self.assertRaisesRegex(ValueError, "gap"):
            encode_geometry(assembly, grid, grid)
        b["center"] = [1.015, 0]
        field = encode_geometry(assembly, grid, grid)
        self.assertEqual(field["geom_solid"].sum(), 0)

    def test_concave_material_boundary(self):
        plate = {
            "shape": "polygon",
            "center": [0, 0],
            "vertices": [[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]],
        }
        grid = np.array([0.5, 1.5])
        g = {"parts": {"plate": plate}}
        sdf = encode_geometry(g, grid, grid)["geom_sdf"]
        np.testing.assert_allclose(sdf, [[-0.5, -0.5], [-0.5, 0.5]])
        g["parts"]["pin"] = circle(1.5, 1.5, 0.4)
        g["min_gap"] = 0.1
        self.assertAlmostEqual(encode_geometry(g, grid, grid)["geom_sdf"][1, 1], -0.4)
        plate["vertices"] = [[0, 0], [2, 2], [0, 2], [2, 0]]
        with self.assertRaisesRegex(ValueError, "self-intersecting"):
            encode_geometry(g, grid, grid)

    def test_identical_shapes_different_wiring(self):
        x, y = np.array([0, 1, 2]), np.array([0, 1])
        parts = {
            "a": circle(0, 0, 0.1, terminal="P"),
            "b": circle(1, 0, 0.1),
            "c": circle(2, 0, 0.1, terminal="Q"),
        }
        g = {
            "parts": parts,
            "terminals": {"P": 1, "Q": -1},
            "links": [{"a": "a", "b": "b", "weight": 3}],
        }
        initial = encode_geometry(g, x, y)
        g["parts"] = dict(reversed(parts.items()))
        g["terminals"] = {"Q": -1, "P": 1}
        for k, v in encode_geometry(g, x, y).items():
            np.testing.assert_array_equal(v, initial[k])
        parts["a"]["terminal"], parts["c"]["terminal"] = "Q", "P"
        g["links"][0]["a"] = "c"
        changed = encode_geometry(g, x, y)
        np.testing.assert_array_equal(initial["geom_sdf"], changed["geom_sdf"])
        self.assertGreater(initial["geom_link"][0, 0], changed["geom_link"][0, 0])
        self.assertGreater(initial["geom_drive"][0, 0], 0)
        np.testing.assert_allclose(initial["geom_drive"], -changed["geom_drive"])
        parts["a"]["terminal"] = "P"
        with self.assertRaisesRegex(ValueError, "not connected"):
            encode_geometry(g, x, y)

    def test_role_distance_and_independent_contact_channels(self):
        assembly = dict(
            parts={"a": circle(1, 1, .5, role="wall"), "b": circle(2, 1, .5, role="source")},
            links=[dict(a="a", b="b", couplings=dict(thermal=2, electric=0))],
        )
        fields = encode_geometry(assembly, [1, 1.5, 2], [0, 1])
        self.assertAlmostEqual(fields["geom_sdf_wall"][1, 2], 0.5)
        self.assertAlmostEqual(fields["geom_link_thermal"][1, 1], 2)
        self.assertFalse(fields["geom_link_electric"].any())
