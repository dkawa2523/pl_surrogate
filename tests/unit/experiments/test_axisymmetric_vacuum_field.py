from __future__ import annotations

import numpy as np

from experiments.icp_stage4.axisymmetric_vacuum_field import (
    MU0,
    circular_loop_vacuum_field,
    coil_layout_vacuum_field,
    complete_elliptic_ke,
)


def test_complete_elliptic_ke_matches_reference_values() -> None:
    k, e = complete_elliptic_ke(np.asarray([0.0, 0.5], dtype=np.float64))
    np.testing.assert_allclose(k, [np.pi / 2.0, 1.854074677], rtol=1.0e-8)
    np.testing.assert_allclose(e, [np.pi / 2.0, 1.350643881], rtol=1.0e-8)


def test_circular_loop_axis_and_midplane_symmetry() -> None:
    radius = 0.1
    r = np.asarray([[0.0, 0.05]], dtype=np.float64)
    z = np.zeros_like(r)
    aphi, br, bz = circular_loop_vacuum_field(
        r,
        z,
        loop_radius=radius,
        loop_axial=0.0,
        softening=1.0e-6,
    )
    assert aphi[0, 0] == 0.0
    np.testing.assert_allclose(br, 0.0, atol=1.0e-10)
    np.testing.assert_allclose(bz[0, 0], MU0 / (2.0 * radius), rtol=1.0e-5)
    assert bz[0, 1] > 0.0


def test_coil_layout_field_is_finite_and_order_invariant() -> None:
    coils = [
        {"active": 1, "r_center": 8.0, "z_center": 12.0, "width": 1.0, "height": 1.0},
        {"active": 1, "r_center": 12.0, "z_center": 12.0, "width": 1.0, "height": 1.0},
    ]
    kwargs = {
        "r_coords": np.linspace(0.025, 15.0, 20),
        "z_coords": np.linspace(0.025, 15.0, 18),
        "length_unit_to_m": 1.0e-2,
    }
    first = coil_layout_vacuum_field(coils=coils, **kwargs)
    second = coil_layout_vacuum_field(coils=list(reversed(coils)), **kwargs)
    assert set(first) == {
        "vacuum_aphi_unit",
        "vacuum_br_unit",
        "vacuum_bz_unit",
        "vacuum_bmag_unit",
    }
    for name in first:
        assert first[name].shape == (18, 20)
        assert np.all(np.isfinite(first[name]))
        np.testing.assert_allclose(first[name], second[name], rtol=1.0e-6, atol=1.0e-12)
