from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.cli.main import main
from plasma_surrogate.data.geometry_provider import FixedGeometryProvider
from plasma_surrogate.infer.cases import parse_batch_cases
from plasma_surrogate.infer import InferenceCase, Predictor
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema
from tests._config_presets import default_target_transforms_four_field_example, runtime_table_only


@pytest.mark.parametrize("mode,window", [("time", False), ("phase_sincos", False), ("time", True), ("phase_sincos", True)])
def test_batch_sources_apply_shared_axis_and_geometry_to_real_predictions(tmp_path, geometry_root, mode, window):
    schema = AxisSchema(mode=mode, unit="ms" if mode == "time" else None)
    cond_schema = CondSchema(["power"])
    engine = Predictor(
        model=GlobalMLP(input_dim=1 + len(schema.encode()), grid_shape=(8, 8), hidden=[4],
                        out_channels=1, output_keys=["temperature"], seed=13, dropout=0),
        cond_schema=cond_schema, axis_schema=schema,
        geometry_provider=FixedGeometryProvider(geometry_root), output_dir=tmp_path / "inference",
        ood_cfg={"qoi": {"enabled": False}},
        case_structure_feature_pack_meta={"case_varying_domain": True},
    )
    cond = {"power": 0.3}
    axis = {"mode": mode, **({"unit": "ms"} if mode == "time" else {})}
    axis.update({"aggregation": "window_mean", "window": [0.0, 0.4], "n_points": 3} if window else {"value": 0.25})
    shared_mask = np.ones((8, 8), dtype=np.float32)
    shared_mask[:2] = 0
    override_mask = shared_mask.copy()
    override_mask[:, :2] = 0
    np.savez_compressed(tmp_path / "shared.npz", mask_plasma=shared_mask)
    np.savez_compressed(tmp_path / "override.npz", mask_plasma=override_mask)
    (tmp_path / "cases.csv").write_text("power\n0.3\n", encoding="utf-8")
    shared = {"axis": axis, "geom": {"structure_npz": "shared.npz"}}
    sources = [
        {"conds": [cond]}, {"cases": [{"cond": cond}]},
        {"csv": {"path": "cases.csv", "cond_columns": ["power"]}},
    ]
    results = []
    for source in sources:
        case, = parse_batch_cases({**shared, **source}, cond_schema=cond_schema, axis_schema=schema, config_dir=tmp_path)
        assert case.axis == axis
        result = engine.predict(case.cond, geom=case.geom, axis=case.axis)
        np.testing.assert_array_equal(result.geometry["mask_plasma"], shared_mask)
        assert result.metadata["geom"]["structure_npz"] == str((tmp_path / "shared.npz").resolve())
        results.append(result)
    for result in results[1:]:
        np.testing.assert_array_equal(result.fields_phys["temperature"], results[0].fields_phys["temperature"])
        assert result.metadata["axis"] == results[0].metadata["axis"]
    override_axis = {"mode": mode, "value": 0.7, **({"unit": "ms"} if mode == "time" else {})}
    case, = parse_batch_cases({**shared, "cases": [{
        "cond": cond, "axis": override_axis, "geom": {"structure_npz": "override.npz"},
    }]}, cond_schema=cond_schema, axis_schema=schema, config_dir=tmp_path)
    overridden = engine.predict(case.cond, geom=case.geom, axis=case.axis)
    assert overridden.metadata["axis"] == override_axis
    np.testing.assert_array_equal(overridden.geometry["mask_plasma"], override_mask)
    assert not np.array_equal(overridden.fields_phys["temperature"], results[0].fields_phys["temperature"])


def test_python_saved_results_replace_current_index_and_enter_cli_visualization(tmp_path: Path):
    run_dir = tmp_path / "run"
    config_path = tmp_path / "config.yaml"
    old_cond = {"c0": 0.2, "c1": 0.4, "c2": 0.6}
    config = {
        "run_dir": str(run_dir), "runtime": runtime_table_only(),
        "dataset": {"type": "synthetic", "n_cases": 8, "height": 8, "width": 8, "cond_dim": 3, "seed": 3},
        "preprocessing": {
            "split": {"seed": 1, "ratios": [0.6, 0.2, 0.2]},
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
        },
        "models": {"global_mlp": {"model_cfg": {"hidden": [4], "dropout": 0}}},
        "train": {"epochs": 1, "lr": 0.01},
        "inference": {"single": {"cond": old_cond}, "qoi": {"enabled": False}},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["fit", "--config", str(config_path)]) == 0
    assert main(["predict", "--config", str(config_path)]) == 0
    index_path = run_dir / "inference/cases_summary.json"
    old, = json.loads(index_path.read_text(encoding="utf-8"))["cases"]
    engine = Predictor.load(run_dir, inference={"qoi": {"uniformity": {"target": "ne"}}})
    cond = {"c0": 0.7, "c1": 0.3, "c2": 0.5}
    scalar = {"mode": "steady", "value": 0.0}
    result = engine.predict(cond, save_outputs=True)
    current, = json.loads(index_path.read_text(encoding="utf-8"))["cases"]
    assert current["case_key"] == result.case_key != old["case_key"]
    assert current["cond"] == cond
    with np.load(run_dir / "inference" / current["artifacts"]["fields_phys"]) as saved:
        np.testing.assert_array_equal(saved["ne"], result.fields_phys["ne"])
    assert main(["plot", "--config", str(config_path)]) == 0
    visualization = json.loads((run_dir / "viz/summary.json").read_text(encoding="utf-8"))
    assert visualization["case_count"] == 1
    assert visualization["source"] == str(index_path)
    engine.predict(old_cond)
    assert json.loads(index_path.read_text(encoding="utf-8"))["cases"] == [current]

    rows = engine.predict_batch([InferenceCase("old", old_cond, {}, scalar), InferenceCase("new", cond, {}, scalar)])
    assert [row["case_id"] for row in rows] == ["old", "new"]
    assert rows[1]["qoi"]["uniformity"] == result.qoi["uniformity"]
    for row in rows:
        case_dir = index_path.parent / "single" / row["case_key"]
        assert (case_dir / "fields_model.npz").is_file()
        assert (case_dir / "diagnostics.json").is_file()
        assert not (case_dir / "diagnostics_maps.npz").exists()
    indexed = json.loads(index_path.read_text(encoding="utf-8"))["cases"]
    assert [row["role"] for row in indexed] == ["batch", "batch"]
    assert [row["cond"] for row in indexed] == [old_cond, cond]
    assert (run_dir / "inference/batch/summary.csv").is_file()

    common = {
        "space": {name: (0.1, 0.9) for name in old_cond}, "geom_space": None, "n_trials": 2,
        "geom": {"geom_id": "default"}, "axis": scalar, "seed": 5,
    }
    optimized = engine.optimize(**common, output_cfg={"save_fields": "top_k", "top_k": 1})
    trials = json.loads(Path(optimized["trials_json"]).read_text(encoding="utf-8"))["trials"]
    indexed = json.loads(index_path.read_text(encoding="utf-8"))["cases"]
    assert len(indexed) == 1
    assert indexed[0]["role"] == "optimization"
    assert {row["case_key"] for row in indexed} == {trial["case_key"] for trial in trials if trial.get("artifacts")}
    engine.optimize(**common, output_cfg={"save_fields": "none"})
    assert not index_path.exists()

    # A refit must never pair the new training history with an old physical field.
    engine.predict(cond, save_outputs=True)
    config["seed"] = 130
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["fit", "--config", str(config_path)]) == 0
    with pytest.raises(ValueError, match="Run predict again"):
        main(["plot", "--config", str(config_path)])
