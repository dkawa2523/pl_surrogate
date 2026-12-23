from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.cli.main import main
from plasma_surrogate.pipeline.workflows import execute


def _settings(tmp_path: Path) -> dict:
    return {
        "run_dir": str(tmp_path / "run"),
        "runtime": {"input_mode": "table_only", "structure": {"adapter_mode": "none"}},
        "dataset": {"type": "csv_npz", "root": str(tmp_path / "data")},
        "preprocessing": {"scalers": {"target_transforms": {
            "temperature": {"scaler": "zscore", "value_transform": "identity", "fit_scope": "all"},
        }}},
    }


def test_unused_features_are_reported_as_skipped_without_reading_teachers(tmp_path):
    cfg = _settings(tmp_path)
    config = tmp_path / "feature.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = execute("features", config)
    assert result["status"] == "skipped"
    assert "No spatial features" in result["reason"]
    assert json.loads(Path(result["feature_meta"]).read_text())["status"] == "skipped"
    assert "feature_hash" not in result
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "run/featurization").exists()


@pytest.mark.parametrize("source", ["normalized", "coord_grid", "rz_linear"])
def test_full_grid_features_use_declared_support_without_teachers(tmp_path, source):
    cfg = _settings(tmp_path)
    cfg["runtime"] = {"input_mode": "table_plus_structure", "structure": {"adapter_mode": "grid_pack"}}
    cfg["preprocessing"].update(
        coord_grid_source=source, coord_features={"enabled": True, "channels": ["x", "y"]},
    )
    shape = (3, 4)
    z, r = np.arange(shape[0], dtype=np.float32), np.arange(shape[1], dtype=np.float32)
    rr, zz = np.meshgrid(r, z, indexing="xy")
    geometry = tmp_path / "data/geometry"
    if source == "normalized":
        cfg["task_spec"] = {"grid_spec": {"shape": list(shape)}}
    else:
        geometry.mkdir(parents=True)
        if source == "coord_grid":
            np.save(geometry / "coord_grid.npy", np.stack([rr, zz], axis=0))
        else:
            np.save(geometry / "r_coords.npy", r)
            np.save(geometry / "z_coords.npy", z)
    config = tmp_path / "feature.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert main(["features", "--config", str(config)]) == 0
    metadata = json.loads((tmp_path / "run/features/feature_meta.json").read_text())
    assert metadata["status"] == "succeeded"
    assert metadata["feature_hash"]
    array = np.load(tmp_path / "run/featurization/geometry_cache/default/x_grid.npy")
    assert array.shape[1:] == shape
    if source != "normalized":
        np.testing.assert_array_equal(array[:2], np.stack([rr, zz], axis=0))
    assert not (tmp_path / "data/index.csv").exists()
    assert not (geometry / "mask_plasma.npy").exists()


def test_spatial_feature_request_without_grid_support_is_rejected(tmp_path):
    cfg = _settings(tmp_path)
    cfg["preprocessing"]["coord_features"] = {"enabled": True, "channels": ["x", "y"]}
    config = tmp_path / "feature.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match=r"task_spec.grid_spec.shape.*declared coordinate arrays"):
        execute("features", config)
