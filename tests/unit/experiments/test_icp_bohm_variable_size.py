from __future__ import annotations

import pytest

torch = pytest.importorskip('torch')

from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_500trials_v4 import (
    _coil_heights_variable_size,
    _coil_sizes,
    _independent_centers_variable_size,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import (
    Bounds,
)


def _decoded(batch: int = 1) -> dict[str, torch.Tensor]:
    return {
        "llcoil": torch.full((batch,), 1.0),
        "rrc": torch.full((batch,), 2.5),
        "rrce": torch.full((batch,), 25.0),
        "zzc": torch.full((batch,), 3.0),
        "pp": torch.full((batch,), 1700.0),
        "pp0": torch.full((batch,), 0.04),
    }


def test_coil_sizes_follow_one_bounded_linear_trend() -> None:
    bounds = Bounds()
    decoded = _decoded()
    sizes, amplitude = _coil_sizes(
        decoded, torch.tensor([[2.0]]), count=5, bounds=bounds
    )

    torch.testing.assert_close(torch.diff(sizes[0]), torch.diff(sizes[0])[:1].expand(4))
    assert float(sizes.min()) >= bounds.llcoil[0]
    assert float(sizes.max()) <= bounds.llcoil[1]
    torch.testing.assert_close(0.5 * (sizes[:, -1] - sizes[:, 0]), amplitude)


def test_variable_size_centers_respect_edges_and_pair_clearance() -> None:
    bounds = Bounds()
    decoded = _decoded()
    sizes, _ = _coil_sizes(
        decoded, torch.tensor([[1.5]]), count=4, bounds=bounds
    )
    centers = _independent_centers_variable_size(
        decoded,
        torch.tensor([[1.0, -0.5, 0.25, 0.75, -1.0]]),
        sizes,
        count=4,
        bounds=bounds,
    )

    assert float(centers[0, 0] - 0.5 * sizes[0, 0]) >= float(decoded["rrc"][0])
    assert float(centers[0, -1] + 0.5 * sizes[0, -1]) <= float(decoded["rrce"][0])
    required = (1.0 + bounds.min_gap_fraction) * 0.5 * (
        sizes[:, :-1] + sizes[:, 1:]
    )
    assert torch.all(torch.diff(centers, dim=1) >= required)


def test_variable_size_centers_enforce_half_larger_size_edge_clearance() -> None:
    bounds = Bounds(min_gap_fraction=0.5)
    decoded = _decoded()
    sizes, _ = _coil_sizes(
        decoded, torch.tensor([[1.5]]), count=4, bounds=bounds
    )
    centers = _independent_centers_variable_size(
        decoded,
        torch.tensor([[1.0, -0.5, 0.25, 0.75, -1.0]]),
        sizes,
        count=4,
        bounds=bounds,
        edge_gap_size_fraction=0.5,
    )

    edge_gaps = torch.diff(centers, dim=1) - 0.5 * (
        sizes[:, :-1] + sizes[:, 1:]
    )
    required = 0.5 * torch.maximum(sizes[:, :-1], sizes[:, 1:])
    assert torch.all(edge_gaps >= required - 1.0e-6)


def test_variable_size_height_line_remains_inside_chamber() -> None:
    bounds = Bounds()
    decoded = _decoded()
    sizes, _ = _coil_sizes(
        decoded, torch.tensor([[2.0]]), count=5, bounds=bounds
    )
    centers = torch.tensor([[3.0, 7.0, 11.0, 15.0, 19.0]])
    heights, _ = _coil_heights_variable_size(
        decoded,
        centers,
        sizes,
        torch.tensor([[5.0]]),
        max_height_offset=1.5,
    )

    assert torch.all(heights - 0.5 * sizes >= 14.0)
    assert torch.all(heights + 0.5 * sizes <= 22.0)
