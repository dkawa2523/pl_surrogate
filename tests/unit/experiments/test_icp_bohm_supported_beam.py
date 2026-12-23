from __future__ import annotations

import math

import pytest

pytest.importorskip('torch')

from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_supported_beam_v1 import (
    TrainingSupport,
    _annotate,
    conservative_density_factor,
    observed_bounds,
)


def _row(base: str, shift: float, *, count: int = 4) -> dict[str, object]:
    return {
        "case_id": f"{base}_{shift}", "base_case_id": base, "nncoil": count,
        "llcoil": 1.0 + 0.02 * shift, "rrc": 3.0 + shift,
        "rrce": 23.0 + shift, "zzc": 2.0 + 0.1 * shift,
        "pp": 1000.0 + 100.0 * shift, "pp0": 0.02 + 0.005 * shift,
    }


def test_observed_bounds_use_exact_extrema() -> None:
    rows = [_row("a", 0.0), _row("b", 1.0), _row("c", 2.0)]
    bounds = observed_bounds(rows)
    assert bounds.pp == (1000.0, 1200.0)
    assert bounds.pp0 == pytest.approx((0.02, 0.03))
    assert bounds.rrc == (3.0, 5.0)
    assert bounds.rrce == (23.0, 25.0)


def test_training_support_accepts_anchor_and_rejects_far_layout() -> None:
    rows = [_row("a", 0.0), _row("a", 0.2), _row("b", 1.0), _row("b", 1.2)]
    support = TrainingSupport(rows, [4], quantile=1.0)
    assert support.distance(rows[0], 4) == pytest.approx(0.0)
    far = dict(_row("far", 10.0))
    assert support.distance(far, 4) > support.limits[4]


def test_density_factor_and_joint_feasibility_are_conservative() -> None:
    factor = conservative_density_factor(
        [math.log(0.4), math.log(0.5), math.log(0.8)], quantile=0.0
    )
    assert factor == pytest.approx(0.4)
    rows = [_row("a", 0.0), _row("b", 1.0), _row("c", 2.0)]
    support = TrainingSupport(rows, [4], quantile=1.0)
    candidate = {
        **rows[0], "mean_density": 2.0e17, "bohm_max_deviation": 0.2, "rank": 0.2,
    }
    annotated = _annotate(
        [candidate], count=4, support=support, density_factor=factor,
        physical_threshold=1.0e17,
    )[0]
    assert annotated["mean_density_raw"] == 2.0e17
    assert annotated["mean_density"] == pytest.approx(0.8e17)
    assert annotated["support_feasible"] is True
    assert annotated["density_feasible"] is False
    assert annotated["search_feasible"] is False
    assert annotated["rank"] > 1000.0
