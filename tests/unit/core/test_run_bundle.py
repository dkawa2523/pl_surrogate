from __future__ import annotations

import json

import pytest

from plasma_surrogate.core.data_cleaning_audit import run_data_audit
from plasma_surrogate.core.run_bundle import (
    RunBundleLoader,
    require_artifacts,
)


def test_run_bundle_loader_loads_assets(run_dir):
    bundle = RunBundleLoader.load(run_dir)
    assert bundle.task_spec.grid_spec.shape == (8, 8)
    assert "cond_schema" in bundle.schemas
    assert bundle.transforms["random"]["cond_scaler"]["type"] == "zscore"


@pytest.mark.parametrize("changed", ["order", "units", "conditions"])
def test_run_bundle_rejects_metadata_that_disagrees_with_fitted_schemas(run_dir, changed):
    path = run_dir / "preprocessing/schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    if changed == "order":
        schema["targets"].reverse()
    elif changed == "units":
        schema["targets"][0]["units"] = "different-unit"
    else:
        schema["cond_schema"]["order"].reverse()
    path.write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(ValueError, match="runtime_schema_hashes"):
        RunBundleLoader.load(run_dir).verified_schema_hashes()


@pytest.mark.parametrize("pack_name", ["static_spatial_feature_pack", "structure_descriptor_pack"])
def test_checkpoint_preprocessing_digest_tracks_numeric_feature_values(run_dir, pack_name):
    import numpy as np

    bundle = RunBundleLoader.load(run_dir)
    bundle.schemas[pack_name] = {"data": np.asarray([1.0, 2.0], dtype=np.float32)}
    expected = bundle.preprocessing_hash("random")
    bundle.schemas[pack_name]["data"][0] += 1.0
    assert bundle.preprocessing_hash("random") != expected


def test_run_bundle_does_not_read_stale_splits_not_generated_by_preprocessing(run_dir):
    pre = run_dir / "preprocessing"
    report = pre / "validation" / "report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["protocol_scaler_fit_splits"] == ["random"]
    old_split = pre / "split" / "split_interp_v1.json"
    old_split.parent.mkdir(parents=True, exist_ok=True)
    old_split.write_text('{"train":["old"]}', encoding="utf-8")
    old_scaler = pre / "scalers" / "by_split" / "interp" / "cond_scaler.json"
    old_scaler.parent.mkdir(parents=True, exist_ok=True)
    old_scaler.write_text('{"type":"old"}', encoding="utf-8")

    bundle = RunBundleLoader.load(run_dir)

    assert set(bundle.transforms) == {"random"}
    with pytest.raises(ValueError, match="Split 'interp' was not generated"):
        bundle.split("interp")


def test_run_bundle_preserves_split_case_order(run_dir):
    split = run_dir / "preprocessing/split/split_random_v1.json"
    saved = json.loads(split.read_text(encoding="utf-8"))
    bundle = RunBundleLoader.load(run_dir)
    assert bundle.split("random") == saved


@pytest.mark.parametrize(
    ("test_cases", "error"),
    [
        ([], "partition 'test' must be a nonempty list"),
        ("test_case", "partition 'test' must be a nonempty list"),
        (["t", "t"], "repeats case ID 't' in partitions 'test' and 'test'"),
        (["a"], "repeats case ID 'a' in partitions 'train' and 'test'"),
    ],
)
def test_run_bundle_rejects_invalid_split_membership(run_dir, test_cases, error):
    split = run_dir / "preprocessing" / "split" / "split_random_v1.json"
    split.parent.mkdir(parents=True, exist_ok=True)
    split.write_text(json.dumps({"train": ["a"], "val": ["v"], "test": test_cases}), encoding="utf-8")

    bundle = RunBundleLoader.load(run_dir)
    with pytest.raises(ValueError, match=error):
        bundle.split("random")


def test_run_bundle_checkpoint_spatial_scaler_uses_recorded_protocol(run_dir):
    bundle = RunBundleLoader.load(run_dir)
    bundle.transforms = {
        "extrap": {
            "cond_scaler": {"type": "sentinel"},
            "y_scalers": {"phi": {"type": "sentinel"}},
            "coord_feature_scaler": {"contract_version": 3, "enabled": False},
            "distance_transform_stats": {"enabled": True, "signed_tanh_tau_auto": 2.0},
        }
    }

    selected = bundle.spatial_transform_artifacts_for_checkpoint({"scaler_fit_split": "extrap"})

    assert selected["coord_feature_scaler"]["contract_version"] == 3
    assert selected["distance_transform_stats"]["signed_tanh_tau_auto"] == 2.0


def test_run_bundle_loader_requires_schema(run_dir):
    (run_dir / "preprocessing/schema.json").unlink()
    with pytest.raises(FileNotFoundError, match="schema.json"):
        RunBundleLoader.load(run_dir)


def test_require_artifacts_raises_with_missing_paths(tmp_path):
    run_dir = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="Missing required artifacts"):
        require_artifacts(run_dir, ["preprocessing/schema.json"])


def test_run_data_audit_counts_and_hist():
    cases = [
        {"case_id": "a", "cond": {"c0": 0.1, "c1": 0.2}, "axis": 0.0, "y": {"ne": [[0.0]], "Te": [[0.0]], "phi": [[0.0]]}},
        {"case_id": "b", "cond": {"c0": 1.2, "c1": 0.5}, "axis": 1.2, "y": {"ne": [[0.0]], "Te": [[0.0]], "phi": [[0.0]]}},
        {"case_id": "c", "cond": {"c0": 0.3}, "y": {"ne": [[0.0]], "Te": [[0.0]]}},
    ]
    out = run_data_audit(cases, cond_order=["c0", "c1"], axis_mode="time")
    assert out["n_cases"] == 3
    assert out["missing_counts"]["cond"] >= 1
    assert out["missing_counts"]["axis"] >= 1
    assert out["missing_counts"]["y_phi"] >= 1
    assert out["cond_range_summary"]["c0"]["max"] == 1.2
    assert out["range_violations"]["cond_non_finite"] == 0
    assert out["range_violations"]["axis_out_of_range"] >= 1
    assert out["axis_hist"]["mode"] == "time"
    assert len(out["axis_hist"]["counts"]) == 10
