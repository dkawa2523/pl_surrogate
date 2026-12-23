from __future__ import annotations

import numpy as np

import pytest

pytest.importorskip('torch')

from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_insertion_beam_v1 import (
    _incumbent_vectors,
    expand_parent_layout,
    insertion_positions,
    select_diverse_beam,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import Bounds


def _row(rank: float, centers: list[float]) -> dict[str, float]:
    row = {"rank": rank}
    row.update({f"r_center_{index:02d}": value for index, value in enumerate(centers, start=1)})
    return row


def test_insertion_expands_inner_and_outer_gaps_with_feasible_layouts() -> None:
    centers = [4.0, 10.0, 18.0]
    positions = insertion_positions(
        centers, lower=1.0, upper=24.0, minimum_gap=2.0, positions_per_gap=3
    )
    assert {slot for slot, _ in positions} == {0, 1, 2, 3}

    expanded = expand_parent_layout(
        centers, lower=1.0, upper=24.0, minimum_gap=2.0, positions_per_gap=7
    )
    assert len(expanded) == (len(centers) + 1) * 7
    for _, candidate in expanded:
        assert candidate.shape == (4,)
        assert np.all(np.diff(candidate) >= 2.0 - 1.0e-8)
        assert candidate[0] >= 1.0 and candidate[-1] <= 24.0


def test_global_slack_shrink_keeps_all_slots_when_parent_inner_gaps_are_tight() -> None:
    expanded = expand_parent_layout(
        [2.0, 4.0, 6.0], lower=1.0, upper=9.0,
        minimum_gap=2.0, positions_per_gap=7,
    )
    assert len(expanded) == 4 * 7
    assert {slot for slot, _ in expanded} == {0, 1, 2, 3}
    assert all(np.all(np.diff(candidate) >= 2.0 - 1.0e-8) for _, candidate in expanded)


def test_diverse_beam_preserves_best_and_a_distinct_basin() -> None:
    rows = [
        _row(0.100, [2.0, 4.0, 6.0, 8.0]),
        _row(0.101, [2.01, 4.01, 6.01, 8.01]),
        _row(0.103, [2.02, 4.02, 6.02, 8.02]),
        _row(0.104, [10.0, 12.0, 14.0, 16.0]),
    ]
    selected = select_diverse_beam(
        rows, count=4, beam_width=2, pool_factor=8,
        diversity_weight=1.0, radial_span=24.0,
    )
    assert selected[0] is rows[0]
    assert selected[1] is rows[3]


def test_incumbent_loader_prefers_exact_saved_vectors(tmp_path) -> None:
    saved = np.linspace(-1.0, 1.0, 9, dtype=np.float32)
    seed_dir = tmp_path / "coil_4" / "seed_411"
    seed_dir.mkdir(parents=True)
    np.save(seed_dir / "best_vector.npy", saved)

    vectors = _incumbent_vectors(tmp_path, 4, Bounds())

    assert len(vectors) == 1
    np.testing.assert_array_equal(vectors[0], saved)


def test_required_incumbent_survives_performance_pool_pruning() -> None:
    rows = [_row(0.10 + index * 0.001, [2.0 + index, 4.0 + index]) for index in range(20)]
    incumbent = _row(0.50, [30.0, 32.0])
    selected = select_diverse_beam(
        rows + [incumbent], count=2, beam_width=4, pool_factor=2,
        diversity_weight=0.2, radial_span=40.0, required_rows=[incumbent],
    )
    assert incumbent in selected
