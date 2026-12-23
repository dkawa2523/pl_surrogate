"""GEC publication uses one independent validation competition per size and axis."""

import csv
import json
import hashlib
import sys

import pytest

from tests._config_presets import record_comparison

from scripts import summarize_gec_ccp_trustworthy as summary


def _run(root, size, seed, **overrides):
    run = root / f"seed_{seed}" / f"n{size}" / "global_mlp"
    splits = run / "preprocessing/split"
    splits.mkdir(parents=True, exist_ok=True)
    (run / "manifest.json").write_text(json.dumps({"artifacts": {"source_provenance": {"package_sha256": "abc"}}}))
    row = {"model_id": "global_mlp", "validation_selection_value_dual": 0.01 if seed == 412 else 10}
    for axis, offset in (("interp", 1), ("extrap", 2)):
        ids = [str(i) for i in range(size)]
        membership = {"train": ids[2:], "val": [ids[1]], "test": [ids[0]]}
        (splits / f"split_{axis}_v1.json").write_text(json.dumps(membership))
        scalers = run / "preprocessing/scalers/by_split" / axis
        scalers.mkdir(parents=True)
        (scalers / "cond_scaler.json").write_text(json.dumps({
            "fit_split": axis, "target_transforms": {"ne": {"value_transform": "identity", "scaler": "zscore"}},
        }))
        (scalers / "y_scalers.json").write_text(json.dumps({
            "ne": {"type": "zscore", "mean": [0], "std": [size + offset]},
        }))
        checkpoint = run / "models/global_mlp/eval_protocol" / axis / "checkpoints"
        checkpoint.mkdir(parents=True, exist_ok=True)
        weights = f"{size}-{seed}-{axis}".encode()
        (checkpoint / "weights.npz").write_bytes(weights)
        (checkpoint / "meta.json").write_text(json.dumps({
            "model_id": "global_mlp", "effective_seed": seed + offset, "output_keys": ["ne"],
            "scaler_fit_split": axis, "weights_sha256": hashlib.sha256(weights).hexdigest(),
            "scaler_train_only": True, "case_supervision_pack_used": True,
            "case_supervision_channels": ["mask_plasma", "distance_any", "part_sdf_nearest"],
            "loss_protocol_effective": "plasma_surrogate_v3", "loss_protocol_definition_hash": "loss",
            "target_schema_hash": "targets", "feature_schema_hash": "features",
        }))
        winner = (411 if axis == "interp" else 413) if size == 78 else 412
        lane = {
            "model_id": "global_mlp", "selection_split": axis, "scaler_fit_split": axis,
            "input_mode_effective": "table_only", "scaler_train_only": True, "validation_selection_mode": "min",
            "validation_selection_metric": "selected_epoch_score", "validation_selection_reliable": True,
            "validation_selection_value": 0.1 if seed == winner else 0.9, "validation_selected_epoch": 2,
            "validation_selection_objective_version": "v3", "protocol_variant": "v2",
            "quality_score_definition_hash": "versioned", "quality_score_protocol_version": 2,
            "evaluation_geometry_case_aligned": True, "evaluation_geometry_source": "case_structure_feature_pack",
            "evaluation_region": "plasma_only", "primary_metric": "surrogate_quality_score",
            "primary_metric_value": 10 if seed == winner else 0, "primary_metric_reliable": True,
            "surrogate_quality_score": 10 if seed == winner else 0,
            "test_r2_plasma_mean": 0.7, "target_metrics_valid": True, "target_metrics_invalid_vars": "",
        }
        row.update({f"{key}_{axis}": value for key, value in lane.items()})
        row[f"test_r2_plasma_mean_{axis}_reliable"] = True
    row.update(overrides)
    with (run / "leaderboard.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    record_comparison(run, 12.5)
    return run


def test_axes_compete_independently_and_publish_only_the_largest_size(tmp_path, monkeypatch):
    assert len(set(summary.MODEL_ORDER)) == 19
    for size in (27, 54, 78):
        for seed in (411, 412, 413):
            _run(tmp_path, size, seed)
    monkeypatch.setattr(sys, "argv", ["summary", "--run-root", str(tmp_path), "--models", "global_mlp"])
    assert summary.main() == 0
    with (tmp_path / "summary/all_seeds.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 18
    with (tmp_path / "summary/selected_by_size.csv").open() as stream:
        selected = list(csv.DictReader(stream))
    assert all(float(row["quality_mean"]) == pytest.approx(10/3) for row in selected)
    assert [row["seed"] for row in selected] == ["412"] * 4 + ["411", "413"]
    with (tmp_path / "validation_selected/best_by_model.csv").open() as stream:
        published = list(csv.DictReader(stream))
    assert published == selected[-2:]
    assert [row["effective_seed"] for row in published] == ["412", "415"]
    assert all(row["test_metrics_used_for_selection"] == "False" for row in published)


@pytest.mark.parametrize("override", [
    {"validation_selection_reliable_interp": False},
    {"validation_selection_value_extrap": "nan"},
    {"validation_selection_objective_version_interp": ""},
    {"evaluation_geometry_case_aligned_extrap": False},
    {"validation_selection_objective_version_extrap": "v1"},
    {"scaler_fit_split_interp": "extrap"},
    {"quality_score_protocol_version_interp": "1"},
])
def test_unsafe_selection_or_metric_definition_is_rejected(tmp_path, override):
    for seed in (411, 412, 413):
        _run(tmp_path, 27, seed, **(override if seed == 412 else {}))
    with pytest.raises(ValueError):
        summary.collect(tmp_path, [27], ["global_mlp"])


def test_selection_requires_three_complete_seeds_with_identical_ids(tmp_path):
    for seed in (411, 412):
        _run(tmp_path, 27, seed)
    with pytest.raises(FileNotFoundError):
        summary.collect(tmp_path, [27], ["global_mlp"])
    run = _run(tmp_path, 27, 413)
    scale = run / "preprocessing/scalers/by_split/extrap/y_scalers.json"
    fitted = scale.read_text()
    changed = json.loads(fitted)
    changed["ne"]["std"][0] += 1
    scale.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="target scales"):
        summary.collect(tmp_path, [27], ["global_mlp"])
    scale.write_text(fitted)
    path = run / "preprocessing/split/split_extrap_v1.json"
    split = json.loads(path.read_text())
    split["val"], split["test"] = split["test"], split["val"]
    path.write_text(json.dumps(split))
    with pytest.raises(ValueError, match="Different case IDs"):
        summary.collect(tmp_path, [27], ["global_mlp"])
