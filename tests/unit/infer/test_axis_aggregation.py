from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from plasma_surrogate.data.geometry_provider import FixedGeometryProvider
from plasma_surrogate.infer import Predictor
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


def test_saved_window_mean_and_max_follow_sample_predictions(tmp_path: Path, geometry_root: Path):
    engine = Predictor(
        model=GlobalMLP(input_dim=3, grid_shape=(8, 8), output_keys=["ne", "Te", "phi"], seed=1),
        cond_schema=CondSchema(order=["c0", "c1"]),
        axis_schema=AxisSchema(mode="time", unit="ms"),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "infer",
        ood_cfg={"qoi": {"uniformity": {"target": "ne"}}},
    )
    cond = {"c0": 0.2, "c1": 0.4}
    axis = {"mode": "time", "aggregation": "window_mean", "window": [0.0, 0.4], "n_points": 3}
    unsaved = engine.predict(cond, axis=axis)
    store = tmp_path / "infer" / "single"
    assert not store.exists()

    out = engine.predict(cond, axis=axis, save_outputs=True)
    assert "uniformity" in out.qoi
    sample_keys = out.diagnostics["axis_sample_keys"]
    resolved_values = [
        json.loads((store / key / "metadata.json").read_text())["axis"]["value"] for key in sample_keys
    ]
    assert resolved_values == pytest.approx([0.0, 0.2, 0.4])
    samples = []
    for key in sample_keys:
        with np.load(store / key / "fields_phys.npz") as sample:
            samples.append(sample["ne"])
    np.testing.assert_array_equal(out.fields_phys["ne"], np.mean(samples, axis=0, dtype=np.float64).astype(samples[0].dtype))
    assert out.case_key == unsaved.case_key
    assert out.case_key not in sample_keys
    assert {p.name for p in store.iterdir()} == {*sample_keys, out.case_key}
    with np.load(store / out.case_key / "fields_phys.npz") as saved:
        np.testing.assert_allclose(saved["ne"], out.fields_phys["ne"])
    metadata = json.loads((store / out.case_key / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["axis"] == axis
    assert metadata["axis_schema"]["unit"] == "ms"
    assert metadata["aggregation"]["sample_keys"] == sample_keys
    assert metadata["aggregation"]["fields_phys"] == "mean_of_physical_predictions"
    index, = json.loads((tmp_path / "infer/cases_summary.json").read_text(encoding="utf-8"))["cases"]
    assert index["case_key"] == out.case_key
    assert index["axis_value"] is None
    assert out.diagnostics["diagnostic_unavailable_reasons"]
    assert out.diagnostics["axis_sample_unavailable_reasons"]
    assert out.diagnostics["physics_diagnostics_available"] is False
    saved_diagnostics = json.loads((store / out.case_key / "diagnostics.json").read_text(encoding="utf-8"))
    assert saved_diagnostics["diagnostic_unavailable_reasons"] == out.diagnostics["diagnostic_unavailable_reasons"]

    scores = {
        key: json.loads((store / key / "qoi.json").read_text(encoding="utf-8"))["uniformity"]
        for key in sample_keys
    }
    maximum = engine.predict(cond, axis={**axis, "aggregation": "window_max"}, save_outputs=True)
    selected = max(scores, key=scores.__getitem__)
    assert maximum.metadata["aggregation"]["selected_sample_key"] == selected
    assert maximum.case_key not in sample_keys
    assert maximum.qoi["uniformity"] == max(scores.values())
    assert {p.name for p in store.iterdir()} == {*sample_keys, out.case_key, maximum.case_key}
    assert "aggregation" not in json.loads((store / selected / "metadata.json").read_text())
    index, = json.loads((tmp_path / "infer/cases_summary.json").read_text(encoding="utf-8"))["cases"]
    assert index["case_key"] == maximum.case_key
    selected_metadata = json.loads((store / maximum.case_key / "metadata.json").read_text(encoding="utf-8"))
    assert selected_metadata["axis_request"]["aggregation"] == "window_max"


@pytest.mark.parametrize("axis,reason", [
    ({"mode": "phase_sincos", "value": 0.1}, "axis mode mismatch"),
    ({"mode": "time", "unit": "s", "value": 0.1}, "axis unit mismatch"),
    ({"value": float("nan")}, "axis.value must be a finite scalar"),
    ({"value": float("inf")}, "axis.value must be a finite scalar"),
    ({"value": 1.0e100}, "axis.value must encode to finite model inputs"),
    ({"value": True}, "axis.value must be a finite scalar"),
    ({"value": [0.1]}, "axis.value must be a finite scalar"),
    ({"value": 0.1, "unused": True}, "axis has unsupported settings.*unused"),
    ({"aggregation": "window_mean"}, "axis.window is required"),
    ({"aggregation": "window_max", "window": [0, float("inf")]}, "axis.window.*finite scalar"),
    ({"aggregation": "window_mean", "window": [float("nan"), 1]}, "axis.window.*finite scalar"),
    ({"aggregation": "window_mean", "window": [0, 1], "n_points": 1.5}, "axis.n_points must be an integer"),
    ({"value": 0, "window": [0, 1]}, "axis.window and axis.n_points require"),
])
def test_public_axis_window_requires_valid_explicit_bounds(tmp_path, geometry_root, axis, reason):
    engine = Predictor(
        model=GlobalMLP(input_dim=2, grid_shape=(8, 8), hidden=[4]),
        cond_schema=CondSchema(order=["power"]), axis_schema=AxisSchema("time", unit="ms"),
        geometry_provider=FixedGeometryProvider(geometry_root), output_dir=tmp_path / "infer",
    )
    with pytest.raises(ValueError, match=reason):
        engine.predict({"power": 0.2}, axis=axis, save_outputs=True)
    assert not (tmp_path / "infer/cases_summary.json").exists()


def test_public_steady_axis_rejects_an_ignored_nonzero_value(tmp_path, geometry_root):
    engine = Predictor(
        model=GlobalMLP(input_dim=1, grid_shape=(8, 8), hidden=[4]),
        cond_schema=CondSchema(order=["power"]), axis_schema=AxisSchema(),
        geometry_provider=FixedGeometryProvider(geometry_root), output_dir=tmp_path / "infer",
    )
    with pytest.raises(ValueError, match="steady axis.value must be 0"):
        engine.predict({"power": 0.2}, axis={"value": 12})
