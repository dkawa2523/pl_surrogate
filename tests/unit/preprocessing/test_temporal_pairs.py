from __future__ import annotations

from plasma_surrogate.preprocessing.sampling import (
    build_phase_wrap_pairs,
    build_time_adjacent_pairs,
    build_training_temporal_pairs,
)


def test_build_phase_wrap_pairs_uses_axis_endpoints():
    sample_ids = [10, 11, 12, 13]
    axis_values = [0.40, 0.98, 0.02, 0.70]
    pairs = build_phase_wrap_pairs(sample_ids, axis_values=axis_values)
    assert pairs == [(12, 11)]


def test_build_time_adjacent_pairs_sorted_by_axis():
    sample_ids = [20, 21, 22, 23]
    axis_values = [0.50, 0.10, 0.30, 0.20]
    pairs = build_time_adjacent_pairs(sample_ids, axis_values=axis_values)
    assert pairs == [(21, 23), (23, 22), (22, 20)]


def test_training_time_pairs_respect_trajectory_and_do_not_bridge_a_heldout_sample():
    cases = [
        {"case_id": "a0", "base_case_id": "a", "split_group": "same geometry", "axis": 0.0},
        {"case_id": "b1", "base_case_id": "b", "split_group": "same geometry", "axis": 2.5},
        {"case_id": "a2", "base_case_id": "a", "split_group": "same geometry", "axis": 0.8},
        {"case_id": "a1", "base_case_id": "a", "split_group": "same geometry", "axis": 0.5},
        {"case_id": "b0", "base_case_id": "b", "split_group": "same geometry", "axis": 2.0},
        {"case_id": "independent", "split_group": "same geometry", "axis": 2.1},
    ]
    pairs = build_training_temporal_pairs(cases, ["a0", "a2", "b0", "b1", "independent"], axis_mode="time")
    assert pairs == [(4, 1)]


def test_phase_wrap_requires_whole_trajectory_in_training():
    cases = [
        {"case_id": "a0", "base_case_id": "a", "axis": 0.9},
        {"case_id": "b0", "base_case_id": "b", "axis": 0.9},
        {"case_id": "a1", "base_case_id": "a", "axis": 0.1},
        {"case_id": "b1", "base_case_id": "b", "axis": 0.1},
        {"case_id": "b2", "base_case_id": "b", "axis": 0.4},
    ]
    pairs = build_training_temporal_pairs(cases, ["a0", "a1", "b0", "b1"], axis_mode="phase_sincos")
    assert pairs == [(2, 0)]
