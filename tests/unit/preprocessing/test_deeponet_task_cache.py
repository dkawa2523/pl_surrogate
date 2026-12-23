from __future__ import annotations

import json

import numpy as np
import pytest
import yaml

from plasma_surrogate.core.run_bundle import RunBundleLoader
from plasma_surrogate.pipeline.workflows import execute
from tests._config_presets import default_target_transforms_four_field_example, runtime_table_plus_structure


def _sample(run_dir, deeponet):
    config = run_dir.parent / "sampling.yaml"
    config.write_text(yaml.safe_dump({
        "run_dir": str(run_dir),
        "runtime": runtime_table_plus_structure(),
        "dataset": {"type": "synthetic", "n_cases": 8, "height": 8, "width": 8, "cond_dim": 3, "seed": 17},
        "preprocessing": {
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
            "sampling": {"deeponet": deeponet},
        },
    }), encoding="utf-8")
    execute("prepare", config)
    return RunBundleLoader.load(run_dir).schemas


def test_deeponet_sampling_uses_only_current_tasks(tmp_path):
    run = tmp_path / "run"
    base = run / "preprocessing" / "sampling" / "deeponet"
    schemas = _sample(run, {"enabled": True, "n_sensors": 6, "n_queries": 10, "seed": 7})
    assert schemas["deeponet_index"]["seed"] == 7
    assert schemas["deeponet_index"]["strategy"] == "uniform_fixed"
    meta = schemas["deeponet_index_meta"]
    assert meta["flatten_order"] == "C"
    assert meta["grid_shape"] == [8, 8]
    assert meta["n_points"] == 64
    assert meta["coord_system"] == "cartesian"
    assert np.load(base / "default" / "sensor_coords.npy").shape == (6, 2)
    assert np.load(base / "default" / "query_coords.npy").shape == (10, 2)

    schemas = _sample(run, {"tasks": {"poisson_head": {"seed": 54}}})
    assert schemas["deeponet_index"]["seed"] == 54
    assert schemas["deeponet_index_meta"]["task"] == "poisson_head"
    assert list(schemas["deeponet_task_hashes"]) == ["poisson_head"]
    index = base / "poisson_head" / "sensor_query_index.json"
    index.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="poisson_head.*repro_hashes"):
        RunBundleLoader.load(run)
    (run / "preprocessing/validation/repro_hashes.json").unlink()
    inference = RunBundleLoader.load(run, load_case_features=False)
    assert "deeponet_index" not in inference.schemas

    schemas = _sample(run, {"enabled": False})
    assert not (base / "task_hashes.json").exists()
    assert not schemas["deeponet_task_hashes"]
    assert not schemas["deeponet_index"] and not schemas["deeponet_index_meta"]
    assert not schemas["deeponet_poisson_head_index"]


def test_boundary_sampling_hash_tracks_primary_qoi(tmp_path):
    run = tmp_path / "run"
    hashes = {}
    for key in ("Gamma_i", "Vs"):
        schemas = _sample(run, {"tasks": {
            "poisson_head": {"n_sensors": 8, "n_queries": 64, "seed": 5},
            "boundary_operator": {"n_sensors": 12, "n_queries": 20, "seed": 7, "primary_qoi_key": key},
        }})
        hashes[key] = schemas["deeponet_task_hashes"]
        base = run / "preprocessing"
        assert json.loads((base / "sampling/deeponet/task_hashes.json").read_text()) == hashes[key]
        assert json.loads((base / "validation/repro_hashes.json").read_text())["deeponet_index_hash"] == hashes[key]["poisson_head"]
        assert schemas["deeponet_index"]["seed"] == 5
        assert schemas["deeponet_boundary_operator_index"]["primary_qoi_key"] == key
        assert schemas["deeponet_boundary_operator_meta"]["boundary_sampling_spec"]["primary_qoi_key"] == key

    assert hashes["Gamma_i"]["boundary_operator"] != hashes["Vs"]["boundary_operator"]
    assert hashes["Gamma_i"]["poisson_head"] == hashes["Vs"]["poisson_head"]


@pytest.mark.parametrize("cfg, message", [
    ({"enabled": True, "strategy": "adaptive_sampling"}, "deeponet.strategy.*uniform_fixed"),
    ({"tasks": {"poisson_head": {"strategy": "unsupported"}}}, "poisson_head.strategy.*uniform_fixed"),
    ({"tasks": {"../invalid": {}}}, "task name"),
    ({"tasks": {"poisson_head": None}}, "poisson_head must be a mapping"),
])
def test_deeponet_rejects_invalid_sampling(tmp_path, cfg, message):
    with pytest.raises(ValueError, match=message):
        _sample(tmp_path / "run", cfg)
