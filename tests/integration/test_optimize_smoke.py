from __future__ import annotations

from pathlib import Path

import json

import pytest
from tests._runtime_requirements import require_optuna

from plasma_surrogate.data.geometry_provider import FixedGeometryProvider
from plasma_surrogate.infer import Predictor
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


@pytest.mark.parametrize("backend", ["random", "optuna"])
def test_optimize_saves_best_feasible_trial(tmp_path: Path, geometry_root: Path, backend: str):
    if backend == "optuna":
        require_optuna()
    model = GlobalMLP(input_dim=2, grid_shape=(8, 8), output_keys=["ne", "Te", "phi"], seed=2)
    engine = Predictor(
        model=model,
        cond_schema=CondSchema(order=["c0", "c1"]),
        axis_schema=AxisSchema(mode="steady"),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "infer",
        ood_cfg={"qoi": {"uniformity": {"target": "ne"}}},
    )

    result = engine.optimize(
        space={"c0": (0.0, 1.0), "c1": (0.0, 1.0)},
        geom_space=None,
        n_trials=5,
        geom={"geom_id": "default"},
        axis={"mode": "steady", "value": 0.0},
        seed=3,
        backend=backend,
        backend_cfg={"sampler": "tpe", "n_startup_trials": 2} if backend == "optuna" else {},
        output_cfg={"save_fields": "top_k", "top_k": 1},
    )
    root = tmp_path / "infer" / "optimize"
    best = json.loads((root / "best.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    trials = json.loads((root / "trials.json").read_text())["trials"]
    assert summary["backend"] == backend
    assert summary["status"] == "succeeded"
    assert summary["objective_mode"] == "weighted_sum"
    assert result["feasible"] is True
    assert result["objective_value"] == best["objective_value"] == min(t["objective_value"] for t in trials)
    assert result["search_value"] == summary["search_value"] == best["search_value"]
    assert summary["output"]["save_fields"] == "top_k"
    single_dirs = list((tmp_path / "infer" / "single").glob("*"))
    assert len(single_dirs) == 1
