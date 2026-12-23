from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
torch = pytest.importorskip('torch')

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics, constrained_bohm_score
from experiments.icp_stage4.scripts.plot_best_bohm_profile_high_resolution import select_feasible


def _surrogate() -> SimpleNamespace:
    return SimpleNamespace(
        radial_np=np.asarray([0.5, 1.0, 1.5, 2.0]),
        device=torch.device("cpu"),
        selector=torch.ones((2, 4), dtype=torch.bool),
        profile_columns=torch.arange(4),
        profile_counts=torch.full((4,), 2.0),
        radial_weights=torch.ones(4),
    )


def test_uniform_profile_has_zero_bohm_deviation() -> None:
    metric = BohmMetrics(_surrogate(), radial_bins=2, radial_min=0.0, radial_max=2.0)
    fields = {
        "ne": torch.full((1, 2, 4), 2.0e17),
        "ni": torch.full((1, 2, 4), 2.0e17),
        "Te": torch.full((1, 2, 4), 3.0),
    }

    result = metric(fields)

    assert result["max_deviation"].item() == pytest.approx(0.0)
    assert result["mean_density"].item() == pytest.approx(2.0e17, rel=1.0e-6)
    assert metric.radial_range == (0.0, 2.0)


def test_invalid_or_empty_radial_interval_is_rejected() -> None:
    surrogate = _surrogate()
    with pytest.raises(ValueError, match="invalid radial interval"):
        BohmMetrics(surrogate, radial_bins=1, radial_min=2.0, radial_max=1.0)
    with pytest.raises(ValueError, match="no profile columns"):
        BohmMetrics(surrogate, radial_bins=1, radial_min=3.0, radial_max=4.0)


def test_uniform_radius_binning_resolves_axis_near_interval() -> None:
    surrogate = _surrogate()
    surrogate.radial_np = np.asarray([0.25, 0.75, 1.25, 1.75])
    metric = BohmMetrics(
        surrogate,
        radial_bins=4,
        radial_min=0.0,
        radial_max=2.0,
        radial_binning="uniform_radius",
    )

    assert metric.radial_binning == "uniform_radius"
    assert metric.radial_edges.tolist() == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])


def test_unknown_radial_binning_is_rejected() -> None:
    with pytest.raises(ValueError, match="radial_binning"):
        BohmMetrics(_surrogate(), radial_bins=2, radial_binning="unknown")

def test_density_constraint_uses_the_declared_threshold():
    density = torch.tensor([1e17, 1.01e17], dtype=torch.float32)
    assert density[0].item() < 1e17
    values = {"mean_density": density, "max_deviation": torch.tensor([0.0, 0.2]),
              "smooth_max_deviation": torch.zeros_like(density)}
    _, ranks, feasible = constrained_bohm_score(values, 1e17, 20.0)
    assert feasible.tolist() == [False, True]
    assert ranks.argmin().item() == 1
    values["mean_density"] = torch.tensor([1e17, 0.99e17], dtype=torch.float64)
    assert constrained_bohm_score(values, 1e17, 20.0)[2].tolist() == [True, False]
    values["mean_density"][0] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        constrained_bohm_score(values, 1e17, 20.0)

def test_saved_profile_selection_requires_consistent_feasibility():
    low = {"mean_density": 9e16, "bohm_max_deviation": 0.01, "density_feasible": False}
    valid = {"mean_density": 1e17, "bohm_max_deviation": 0.12, "density_feasible": True}
    assert select_feasible([low, valid], 1e17) is valid
    with pytest.raises(ValueError, match="No feasible"):
        select_feasible([low], 1e17)
    with pytest.raises(ValueError, match="disagrees"):
        select_feasible([{**low, "density_feasible": True}, valid], 1e17)
