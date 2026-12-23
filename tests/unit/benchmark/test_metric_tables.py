from __future__ import annotations

import csv

from plasma_surrogate.benchmark.metric_tables import write_leaderboard
from plasma_surrogate.core.artifact_store import ArtifactStore


def test_metric_tables_keep_comparison_and_optional_diagnostics(tmp_path):
    store = ArtifactStore(tmp_path)
    leaderboard = [
        {
            "model_id": "m",
            "score": 1.0,
            "test_rmse_group_density": 0.3,
            "test_rmse_density_boundary_band": 0.4,
            "positive_violation_rate_density": 0.1,
            "_diagnostics": {"physics_potential_grid_laplacian_mae": 0.2},
        },
        {
            "model_id": "n",
            "score": 2.0,
            "_diagnostics": {"other_diagnostic": 0.7},
        },
    ]

    path = write_leaderboard(store, leaderboard)
    assert path == tmp_path / "leaderboard.csv"
    assert (tmp_path / "diagnostics" / "diagnostics.csv").exists()
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["test_rmse_group_density"] == "0.3"
    assert rows[0]["test_rmse_density_boundary_band"] == "0.4"
    assert rows[0]["positive_violation_rate_density"] == "0.1"
    assert rows[1]["test_rmse_group_density"] == ""
    assert rows[1]["test_rmse_density_boundary_band"] == ""
    assert rows[1]["positive_violation_rate_density"] == ""

    with (tmp_path / "diagnostics" / "diagnostics.csv").open("r", encoding="utf-8") as f:
        diagnostics = list(csv.DictReader(f))
    assert diagnostics[0]["other_diagnostic"] == ""
    assert diagnostics[1]["physics_potential_grid_laplacian_mae"] == ""
