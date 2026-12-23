from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.features.geometry_feature_store import GeometryFeatureStore, hash_array


def _geometry() -> GeometryContext:
    mask = np.ones((2, 2), dtype=np.float32)
    distance = np.asarray([[0, 2], [4, 5]], dtype=np.float32)
    bc_mask = np.asarray([[1, 0], [0, 0]], dtype=np.float32)
    coordinates = np.stack(np.meshgrid(np.arange(2), np.arange(2))).astype(np.float32)
    return GeometryContext(
        mask_plasma=mask,
        distance_any=distance,
        dist0=distance,
        eps=np.ones_like(mask),
        coord_grid=coordinates,
        bc_dir_mask=bc_mask,
        bc_dir_value=2.0 * bc_mask,
    )


def test_get_context_refreshes_features_if_the_boundary_changes(tmp_path: Path) -> None:
    geometry = _geometry()
    provider = Mock()
    provider.get.return_value = geometry
    store = GeometryFeatureStore(tmp_path)
    ref = {"geom_id": "default"}

    first = store.get_context(ref, 0.0, "steady", provider)
    first_meta = store.load_meta(ref)
    provider.get.assert_called_once_with(ref)
    assert geometry.regions == {}
    assert float(first.regions["phi_bc_ext"][0, 0]) == 2.0

    provider.get.reset_mock()
    provider.get.return_value = replace(geometry, bc_dir_value=3.0 * geometry.bc_dir_mask)
    second = store.get_context(ref, 0.0, "steady", provider)
    provider.get.assert_called_once_with(ref)
    assert float(second.regions["phi_bc_ext"][0, 0]) == 3.0
    assert float(first.regions["phi_bc_ext"][0, 0]) == 2.0
    assert store.load_meta(ref)["feature_hash"] != first_meta["feature_hash"]


@pytest.mark.parametrize("iterations", [1, 64])
def test_hard_boundary_ignores_undefined_values_off_mask(tmp_path: Path, iterations: int) -> None:
    from plasma_surrogate.models.heads.plasma_head import PlasmaHead

    geometry = _geometry()
    mask = np.array([[0.9, 0.1], [0, 0]], dtype=np.float32)
    geometry = replace(geometry, bc_dir_mask=mask, bc_dir_value=np.where(mask > 0.5, 3.0, np.nan))
    provider = Mock()
    provider.get.return_value = geometry
    cached = GeometryFeatureStore(tmp_path).get_context({"geom_id": "default"}, 0.0, "steady", provider)
    head = PlasmaHead(mode="hard_bc_embed", hard_bc_extension_iters=iterations)
    fields = {"phi": np.zeros((2, 1, 2, 2), dtype=np.float32)}
    direct, _ = head.apply(fields, geometry)
    restored, _ = head.apply(fields, cached)
    assert np.isfinite(restored["phi"]).all()
    np.testing.assert_array_equal(restored["phi"], direct["phi"])
    if iterations == 1:
        np.testing.assert_array_equal(restored["phi"][0, 0], [[3.0, 0.75], [0.75, 0.0]])


def test_existing_cache_updates_axis_and_delta_independently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Mock()
    provider.get.return_value = _geometry()
    store = GeometryFeatureStore(tmp_path, delta_bulk=1.0)
    ref = {"geom_id": "default"}
    old_meta = store.prepare(ref, 0.0, "steady", provider)

    forbidden_rebuild = Mock(side_effect=AssertionError("axis-only change must reuse the geometry"))
    monkeypatch.setattr(store, "_build_payload", forbidden_rebuild)
    changed = store.prepare(ref, 0.25, "phase_sincos", provider)
    assert changed["source_hash"] == old_meta["source_hash"]
    assert changed["axis_mode"] == "phase_sincos"
    assert changed["axis_value"] == 0.25
    assert changed["feature_hash"] != old_meta["feature_hash"]
    np.testing.assert_array_equal(store.load_feature(ref, "axis_value"), [0.25])
    np.testing.assert_array_equal(store.load_feature(ref, "axis_mode_code"), [1.0])

    second_store = GeometryFeatureStore(tmp_path, delta_bulk=3.0)
    updated = second_store.get_context(ref, 0.25, "phase_sincos", provider)
    np.testing.assert_array_equal(updated.regions["mask_bulk"], [[0, 0], [1, 1]])
    assert second_store.load_meta(ref)["delta_bulk"] == 3.0


def test_incomplete_cache_is_rebuilt_from_geometry(tmp_path: Path) -> None:
    provider = Mock()
    provider.get.return_value = _geometry()
    store = GeometryFeatureStore(tmp_path)
    ref = {"geom_id": "default"}
    original = store.prepare(ref, 0.0, "steady", provider)
    cache_dir = tmp_path / "geometry_cache" / "default"
    stale = dict(original)
    stale.pop("source_hash")
    (cache_dir / "meta.json").write_text(json.dumps(stale), encoding="utf-8")
    np.save(cache_dir / "channel_names.npy", np.asarray(["incomplete"]))

    rebuilt = store.prepare(ref, 0.0, "steady", provider)
    channels = store.load_feature(ref, "channel_names")
    assert not channels.dtype.hasobject
    assert "phi_bc_ext" in channels
    assert rebuilt["hashes"]["channel_names"] == hash_array(channels)
    assert rebuilt["feature_hash"] == original["feature_hash"]
