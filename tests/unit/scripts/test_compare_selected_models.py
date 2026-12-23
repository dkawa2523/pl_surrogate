from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from scripts.compare_selected_models import compare
from plasma_surrogate.eval.quality_score import resolve_quality_score_protocol

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/compare_selected_models.py"


def _write_run(path: Path, model: str, value: object) -> Path:
    path.mkdir(parents=True)
    row = {
        "model_id": model, "input_mode_effective": "table_plus_structure",
        "primary_metric": "surrogate_quality_score", "primary_metric_value": value,
        "surrogate_quality_score": value, "target_metrics_valid": True, "primary_metric_reliable": True,
        "evaluation_region": "plasma_only", "quality_score_definition_hash": resolve_quality_score_protocol({"mode": "spatial_huber"})["definition_hash"],
        "evaluation_boundary_distance_channels": "['distance_any']",
        "test_rmse_electron_density": 0.11, "test_rmse_electron_temperature": 0.22,
    }
    _write_row(path / "leaderboard.csv", row)
    split = path / "preprocessing/split"
    split.mkdir(parents=True)
    membership = {"train": ["train"], "val": ["val"], "test": ["test"]}
    (split / "split_random_v1.json").write_text(json.dumps(membership))
    (path / "manifest.json").write_text(json.dumps({"artifacts": {"split": {"random": membership}}}))
    targets = ["electron_density", "electron_temperature"]
    scalers = path / "preprocessing/scalers/by_split/random"
    scalers.mkdir(parents=True)
    (scalers / "cond_scaler.json").write_text(json.dumps({
        "fit_split": "random",
        "target_transforms": {name: {"value_transform": "identity", "clip": {"mode": "none"}} for name in targets},
    }))
    (scalers / "y_scalers.json").write_text(json.dumps({
        name: {"type": "zscore", "mean": [0.0], "std": [1.0]} for name in targets
    }))
    cfg = {
        "dataset": {"type": "csv_npz", "root": str(path.parent / "data"), "index_csv": "index.csv",
                    "targets": [{"id": name} for name in targets]},
        "eval_protocol": {"mode": "single"},
        "eval": {"primary_metric": "surrogate_quality_score", "objective_mode": "min",
                 "target_vars_for_score": targets, "mask_metrics": "plasma_only", "quality_score": {"mode": "spatial_huber"}},
    }
    (path / "resolved_config.yaml").write_text(yaml.safe_dump(cfg))
    (path / "preprocessing/schema.json").write_text(json.dumps({
        "axis_schema": {"mode": "steady", "harmonics": 1},
        "targets": [
            {"id": "electron_density", "role": "density_electron", "field_family": "density", "units": "1"},
            {"id": "electron_temperature", "role": "temperature_electron", "field_family": "temperature", "units": "1"},
        ],
        "base_geometry_hash": "reference", "grid_spec": {"axes_order": ["y", "x"], "coord_components": ["x", "y"],
        "shape": [2, 2], "coord_source": "normalized", "coord_system": "cartesian", "coord_grid_hash": "coordinates", "domain_kind": "plasma"},
    }))
    return path / "leaderboard.csv"


def _write_row(path: Path, row: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def _change_row(path: Path, **updates) -> None:
    with path.open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream)
    row.update(updates)
    _write_row(path, row)


@pytest.fixture
def saved_comparison(tmp_path):
    first = _write_run(tmp_path / "global", "global_mlp", 0.42)
    second = _write_run(tmp_path / "ffno", "ffno", 0.31)
    config = tmp_path / "compare.yaml"
    config.write_text(yaml.safe_dump({"compare": {
        "output_dir": "comparison", "objective_metric": "auto_primary", "objective_mode": "auto",
        "global_reference_mode": "frozen", "rows": [
            {"name": "global", "model_id": "global_mlp", "leaderboard_csv": "global/leaderboard.csv"},
            {"name": "ffno", "model_id": "ffno", "leaderboard_csv": "ffno/leaderboard.csv"},
        ],
    }}))
    return config, first, second


def test_comparison_cli_uses_yaml_paths_and_records_actual_evidence(saved_comparison, tmp_path):
    config, _, _ = saved_comparison
    other = tmp_path / "elsewhere"
    other.mkdir()
    subprocess.run([sys.executable, str(SCRIPT), "--config", str(config)], cwd=other, check=True)
    with (tmp_path / "comparison/selected_models_comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["model_id"] for row in rows] == ["ffno", "global_mlp"]
    assert rows[1]["reference_type"] == "frozen"
    assert rows[0]["test_rmse_electron_temperature"] == "0.22"
    evidence = json.loads((tmp_path / "comparison/comparison_conditions.json").read_text())
    assert evidence["evaluation"]["test_cases"] == {"random": ["test"]}
    assert all(source["evidence"] == "metadata_only_or_partial" for source in evidence["sources"])


@pytest.mark.parametrize("change,reason", [
    ({"surrogate_quality_score": ""}, "Required metric.*missing or nonnumeric"),
    ({"surrogate_quality_score": "wrong"}, "Required metric.*missing or nonnumeric"),
    ({"surrogate_quality_score": "nan"}, "Required metric.*nonfinite"),
    ({"surrogate_quality_score": "inf"}, "Required metric.*nonfinite"),
    ({"target_metrics_valid": False}, "target_metrics_valid=false"),
    ({"primary_metric_reliable": False}, "primary_metric_reliable=false"),
    ({"primary_metric_reliable": ""}, "primary_metric_reliable must be an explicit boolean"),
    ({"quality_score_definition_hash": "different"}, "quality score definition hash"),
])
def test_comparison_rejects_invalid_required_metrics(saved_comparison, change, reason):
    config, _, second = saved_comparison
    _change_row(second, **change)
    with pytest.raises(ValueError, match=reason):
        compare(config)


@pytest.mark.parametrize("kind,reason", [
    ("metric", "primary_metric"), ("case", "test_cases"), ("units", "target_units"),
    ("grid", "grid"), ("region", "evaluation_region"), ("input", "input_mode_effective"),
])
def test_comparison_rejects_different_evaluation_conditions(saved_comparison, kind, reason):
    config, _, second = saved_comparison
    run = second.parent
    cfg_path = run / "resolved_config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    if kind == "metric":
        _change_row(second, primary_metric="test_rmse_electron_density", primary_metric_value=0.11)
        cfg["eval"]["primary_metric"] = "test_rmse_electron_density"
    elif kind == "case":
        (run / "preprocessing/split/split_random_v1.json").write_text(json.dumps({"test": ["another"]}))
    elif kind in {"units", "grid"}:
        task_path = run / "preprocessing/schema.json"
        task = json.loads(task_path.read_text())
        if kind == "units":
            task["targets"][0]["units"] = "m^-3"
        else:
            task["grid_spec"]["coord_grid_hash"] = "different-coordinates"
        task_path.write_text(json.dumps(task))
    elif kind == "region":
        cfg["eval"]["mask_metrics"] = "none"
        _change_row(second, evaluation_region="all_domain")
    else:
        _change_row(second, input_mode_effective="table_only")
    cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=reason):
        compare(config)


@pytest.mark.parametrize("change", ["clip", "scale", "missing", "split"])
def test_spatial_score_requires_the_same_fitted_normalization(saved_comparison, change):
    config, _, second = saved_comparison
    scalers = second.parent / "preprocessing/scalers/by_split/random"
    path = scalers / ("cond_scaler.json" if change in {"clip", "split"} else "y_scalers.json")
    fit = json.loads(path.read_text())
    if change == "clip":
        fit["target_transforms"]["electron_density"]["clip"] = {
            "mode": "quantile", "clip_low": 0.0, "clip_high": 1.0,
        }
    elif change == "scale":
        fit["electron_density"]["std"] = [2.0]
    elif change == "missing":
        del fit["electron_density"]
    else:
        fit["fit_split"] = "interp"
    path.write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="score_target_transforms|missing fitted|fit_split"):
        compare(config)

    if change == "scale":
        # Physical RMSE is independent of normalization in the fitted loss space.
        compare_cfg = yaml.safe_load(config.read_text())
        compare_cfg["compare"].update(objective_metric="test_rmse_electron_density", objective_mode="min")
        config.write_text(yaml.safe_dump(compare_cfg))
        assert compare(config).is_file()


@pytest.mark.parametrize("difference", ["region_bands", "positive_targets"])
def test_composite_score_requires_matching_regions_and_positive_targets(saved_comparison, difference):
    config, first, second = saved_comparison
    quality = {"mode": "composite"}
    for board in (first, second):
        _change_row(board, quality_score_definition_hash=resolve_quality_score_protocol(quality)["definition_hash"])
        cfg_path = board.parent / "resolved_config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text())
        cfg["eval"]["quality_score"] = quality
        if board == second:
            if difference == "region_bands":
                cfg["eval"]["region_bands"] = {"boundary_in_px": 4.0}
            else:
                schema = board.parent / "preprocessing/schema.json"
                targets = json.loads(schema.read_text())
                targets["targets"][0]["positive"] = True
                schema.write_text(json.dumps(targets))
        cfg_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=difference):
        compare(config)


def test_explicit_unknown_objective_cannot_be_ranked_as_zero(saved_comparison):
    config, _, _ = saved_comparison
    cfg = yaml.safe_load(config.read_text())
    cfg["compare"]["objective_metric"] = "missing_metric"
    cfg["compare"]["objective_mode"] = "min"
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="Required metric 'missing_metric'"):
        compare(config)


def test_frozen_reference_requires_a_global_row(saved_comparison):
    config, _, _ = saved_comparison
    cfg = yaml.safe_load(config.read_text())
    cfg["compare"]["rows"] = cfg["compare"]["rows"][1:]
    config.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="global_reference_mode=frozen requires"):
        compare(config)
