from __future__ import annotations

import numpy as np
import pytest
torch = pytest.importorskip('torch')

from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_hierarchical_layout_v1 import (
    _decode_direct_ordered,
    _encode_direct_ordered,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import Bounds


def test_direct_ordered_centers_are_feasible_and_differentiable() -> None:
    bounds = Bounds()
    count = 6
    x = torch.zeros((1, count + 5), dtype=torch.float64, requires_grad=True)

    decoded, centers = _decode_direct_ordered(x, count=count, bounds=bounds)
    gaps = torch.diff(centers[0])

    assert centers.shape == (1, count)
    ll_value = float(decoded["llcoil"][0].detach())
    assert float(centers[0, 0].detach()) >= bounds.rrc[0] + 0.5 * ll_value
    assert float(centers[0, -1].detach()) <= bounds.rrce[1] - 0.5 * ll_value
    assert torch.all(gaps >= (1.0 + bounds.min_gap_fraction) * decoded["llcoil"][0])
    centers.square().sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_direct_ordered_encoder_round_trips_regular_training_layout() -> None:
    bounds = Bounds()
    count = 4
    row = {
        "llcoil": 1.0,
        "rrc": 4.0,
        "rrce": 26.0,
        "zzc": 2.0,
        "pp": 1800.0,
        "pp0": 0.04,
    }
    expected_pitch = (row["rrce"] - row["rrc"]) / count
    expected = np.asarray(
        [row["rrc"] + index * expected_pitch + 0.5 * row["llcoil"] for index in range(count)]
    )

    encoded = _encode_direct_ordered(row, count=count, bounds=bounds, slope=0.0)
    _, centers = _decode_direct_ordered(
        torch.from_numpy(encoded)[None], count=count, bounds=bounds
    )

    assert encoded.shape == (count + 5,)
    assert centers[0].numpy() == pytest.approx(expected, abs=2.0e-5)


def test_polish_scores_start_and_final_design_individually(monkeypatch):
    from types import SimpleNamespace
    from experiments.icp_stage4.scripts import optimize_bohm_flux_sdf_hierarchical_layout_v1 as layout

    def predict(model, x, *, count, args, bounds):
        _, centers = _decode_direct_ordered(x, count=count, bounds=bounds)
        return x, None, centers, torch.zeros_like(centers), x[:, 6]

    def objective(x, beta=None):
        deviation = 0.1 + (x[:, 0] - 1).square()
        return {
            "max_deviation": deviation, "smooth_max_deviation": deviation,
            "mean_density": 2e17 * torch.ones_like(deviation), "mean_flux": torch.ones_like(deviation),
        }

    monkeypatch.setattr(layout, "_predict", predict)
    # A spuriously low batch score must neither win nor hide an improving step.
    start = {"vector": np.zeros(7, dtype=np.float32), "rank": 0.0, "bohm_max_deviation": 0.0}
    args = SimpleNamespace(center_parameterization="direct_ordered", eval_batch_size=8,
                           density_threshold=1e17, threshold_penalty=10)
    result, history = layout._polish(
        SimpleNamespace(device="cpu"), objective, start, count=2, candidate_id=0,
        args=args, bounds=Bounds(), smoke=True,
    )
    assert 0 < result["rank"] == min(row["rank"] for row in history) < history[0]["rank"]
    assert result["rank"] == pytest.approx(0.1 + (result["vector"][0] - 1) ** 2)
    assert not start["vector"].any()
