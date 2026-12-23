from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_runner():
    repo = Path(__file__).resolve().parents[3]
    path = repo / "runs" / "gec_ccp_nongrid_tuning_n78" / "run_nongrid_tuning.py"
    spec = importlib.util.spec_from_file_location("gec_nongrid_validation_runner_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_top_recipes_ranks_validation_not_test_quality() -> None:
    runner = _load_runner()
    rows = [
        {
            "model_id": "global_mlp",
            "recipe": "test_winner",
            "status": "passed",
            "quality": 0.01,
            "validation_selection_value": 0.2,
            "validation_selection_mode": "max",
            "validation_selection_reliable": True,
        },
        {
            "model_id": "global_mlp",
            "recipe": "validation_winner",
            "status": "passed",
            "quality": 0.99,
            "validation_selection_value": 0.8,
            "validation_selection_mode": "max",
            "validation_selection_reliable": True,
        },
    ]

    assert runner.top_recipes(rows, model="global_mlp", n=1) == ["validation_winner"]


def test_top_recipes_fails_closed_for_legacy_test_only_summary() -> None:
    runner = _load_runner()
    with pytest.raises(ValueError, match="must be retrained"):
        runner.top_recipes(
            [
                {
                    "model_id": "global_mlp",
                    "recipe": "legacy",
                    "status": "passed",
                    "quality": 0.01,
                }
            ],
            model="global_mlp",
            n=1,
        )


def test_stage2_seed_and_recipe_selection_ignore_test_quality(tmp_path, monkeypatch) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "RUN_ROOT", tmp_path)
    monkeypatch.setattr(
        runner,
        "STAGE1",
        {"global_mlp": [{"name": "recipe_a"}, {"name": "recipe_b"}]},
    )
    rows = [
        {
            "model_id": "global_mlp",
            "recipe": "recipe_a",
            "seed": "1",
            "status": "passed",
            "quality": 0.01,
            "validation_selection_value": 0.90,
            "validation_selection_mode": "max",
            "validation_selection_reliable": True,
        },
        {
            "model_id": "global_mlp",
            "recipe": "recipe_a",
            "seed": "2",
            "status": "passed",
            "quality": 0.001,
            "validation_selection_value": 0.70,
            "validation_selection_mode": "max",
            "validation_selection_reliable": True,
        },
        {
            "model_id": "global_mlp",
            "recipe": "recipe_b",
            "seed": "3",
            "status": "passed",
            "quality": 0.99,
            "validation_selection_value": 0.95,
            "validation_selection_mode": "max",
            "validation_selection_reliable": True,
        },
    ]

    summary = runner.summarize_stage2(rows)
    by_recipe = {row["recipe"]: row for row in summary}
    assert by_recipe["recipe_a"]["best_seed"] == "1"
    best = runner.best_by_model(summary, [])
    assert best[0]["recipe"] == "recipe_b"
    assert best[0]["validation_selection_value"] == 0.95
