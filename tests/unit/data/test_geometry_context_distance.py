import numpy as np

from plasma_surrogate.data.geometry_context import build_signed_distance_fields


def test_signed_distance_fields_match_simple_center_square() -> None:
    mask = np.zeros((5, 5), dtype=np.float32)
    mask[1:4, 1:4] = 1.0

    signed = build_signed_distance_fields(mask)

    assert signed.shape == mask.shape
    assert signed[2, 2] == 1.0
    assert np.all(signed[1:4, 1] == 0.0)
    assert np.all(signed[1:4, 3] == 0.0)
    assert np.all(signed[1, 1:4] == 0.0)
    assert np.all(signed[3, 1:4] == 0.0)
    assert signed[0, 0] == -2.0
    assert signed[0, 2] == -1.0
    assert signed[4, 4] == -2.0
