"""Exercise the descriptor branch and the hybrid spatial/descriptor model interface."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import plasma_surrogate.infer.engine as engine_mod
from plasma_surrogate.core.input_modes import build_input_mode_effective_metadata
from plasma_surrogate.data.geometry_provider import build_geometry_provider
from plasma_surrogate.features.structure_descriptors import build_structure_descriptor
from plasma_surrogate.infer import Predictor
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


class _RecordingModel:
    input_feature_channels = ["x", "y"]

    def __init__(self, model_type: str):
        self.model_type = model_type

    def predict_fields(self, cond_batch, *, spatial_features=None):
        self.cond = cond_batch[0]
        if self.model_type == "geom_deeponet_siren":
            assert spatial_features.shape == (1, 8, 8, 2)
        else:
            assert spatial_features is None
        return {"ne": np.ones((1, 1, 8, 8), dtype=np.float32)}


@pytest.fixture(params=["deeponet_pod", "geom_deeponet_siren"])
def descriptor_case(request, geometry_root: Path, tmp_path: Path):
    geom = geometry_root / "geometry"
    parts = np.zeros((2, 8, 8), dtype=np.float32)
    parts[0, 2:4, 2:4] = 1.0
    parts[1, 4:6, 5:7] = 1.0
    ids = ["p0", "p1"]
    np.savez(geom / "parts_pack.npz", mask_stack=parts, part_ids=ids)
    manifest = {
        "part_ids": ids,
        "param_specs": {f"part.{key}.tx": {"default": 0.0, "min": -0.2, "max": 0.2} for key in ids},
    }
    (geom / "parts_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    provider = build_geometry_provider(geometry_root, provider_mode="parametric_parts")
    profile = "struct_desc_v1"
    descriptor = build_structure_descriptor(profile, provider.get({"geom_id": "default", "geom_param": {}}))
    model_type = request.param
    mode = "descriptor_branch" if model_type == "deeponet_pod" else "hybrid_pack_descriptor"
    meta = build_input_mode_effective_metadata({
        "runtime": {
            "input_mode": "table_plus_structure",
            "structure": {
                "feature_profile": "geom_v1_mainline", "descriptor_profile": profile,
                "adapter_mode": mode, "provider_mode": "parametric_parts",
            },
        },
    })

    def create_engine(dim):
        return Predictor(
            model=_RecordingModel(model_type),
            cond_schema=CondSchema(order=["c0", "c1", "c2"]),
            axis_schema=AxisSchema(mode="steady"),
            geometry_provider=provider,
            output_dir=tmp_path / "infer",
            input_mode_meta=meta,
            checkpoint_meta={
                f"{model_type}_descriptor_dim_effective": dim,
                f"{model_type}_descriptor_profile_effective": profile,
            },
            ood_cfg={"qoi": {"uniformity": {"target": "ne"}}},
        )

    return create_engine, descriptor.vector


def test_descriptor_appended_after_conditions_in_order(descriptor_case):
    create, vector = descriptor_case
    engine = create(vector.size)
    result = engine.predict({"c2": 0.3, "c1": 0.2, "c0": 0.1})
    assert result.qoi["uniformity"] == 0
    np.testing.assert_allclose(engine.model.cond, np.r_[0.1, 0.2, 0.3, vector])


def test_descriptor_dim_mismatch_is_rejected(descriptor_case):
    create, vector = descriptor_case
    engine = create(vector.size + 1)
    with pytest.raises(ValueError, match="descriptor dim mismatch"):
        engine.predict({"c0": 0.2, "c1": 0.4, "c2": 0.3})


def test_descriptor_reused_only_for_same_geometry(descriptor_case, monkeypatch):
    create, vector = descriptor_case
    engine = create(vector.size)
    build = Mock(wraps=build_structure_descriptor)
    monkeypatch.setattr(engine_mod, "build_structure_descriptor", build)
    cond = {"c0": 0.1, "c1": 0.2, "c2": 0.3}
    engine.predict(cond)
    engine.predict({**cond, "c0": 0.4})
    assert build.call_count == 1
    engine.predict(cond, geom={"geom_param": {"part.p0.tx": 0.2}})
    assert build.call_count == 2
    assert not np.array_equal(engine.model.cond[3:], vector)


def test_geom_deeponet_siren_rejects_table_only(tmp_path: Path, geometry_root: Path) -> None:
    with pytest.raises(ValueError, match="table_only"):
        Predictor(
            model=_RecordingModel("geom_deeponet_siren"),
            cond_schema=CondSchema(order=["c0"]),
            axis_schema=AxisSchema(mode="steady"),
            geometry_provider=build_geometry_provider(geometry_root, provider_mode="fixed"),
            output_dir=tmp_path / "infer",
            input_mode="table_only",
        )
