from __future__ import annotations

from pathlib import Path

import pytest

from plasma_surrogate.features.structure_feature_registry import resolve_spatial_channels_for_feature_profile
from plasma_surrogate.preprocessing.runner import PreprocessRunner


@pytest.mark.parametrize("settings,reason", [
    ({"channels_from_profile": "part_lite_v1"}, "channels_from_profile"),
    ({"channels_from_profile": "part_lite_v1", "usage": "supervision_only"}, "requires enabled=true"),
])
def test_table_only_rejects_structure_inputs_for_the_model(tmp_path: Path, settings, reason):
    with pytest.raises(ValueError, match=reason):
        PreprocessRunner({"coord_features": settings}, tmp_path, runtime_cfg={"input_mode": "table_only"})


def test_table_only_allows_explicit_supervision_only_profile(tmp_path: Path):
    settings = {"enabled": True, "usage": "supervision_only", "channels_from_profile": "part_lite_v1"}
    pre = PreprocessRunner({"coord_features": settings}, tmp_path, runtime_cfg={"input_mode": "table_only"})
    channels = pre._resolve_coord_feature_channels(settings)
    assert channels == list(resolve_spatial_channels_for_feature_profile("part_lite_v1"))


def test_structure_features_honor_the_declared_order_and_profile(tmp_path: Path):
    explicit = PreprocessRunner({}, tmp_path)
    assert explicit._resolve_coord_feature_channels({"channels": ["y", "x"]}) == ["y", "x"]
    profile = "geom_v1_mainline"
    pre = PreprocessRunner({}, tmp_path, runtime_cfg={"structure": {"feature_profile": profile}})
    assert pre._resolve_coord_feature_channels({}) == list(resolve_spatial_channels_for_feature_profile(profile))
    with pytest.raises(ValueError, match="must match runtime.structure.feature_profile"):
        pre._resolve_coord_feature_channels({"channels_from_profile": "boundary_plus_v1"})
