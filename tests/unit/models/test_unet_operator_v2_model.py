from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import json

from plasma_surrogate.models.factory import build_model_from_name
from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint
from plasma_surrogate.models.unet.operator_v2 import UNetOperatorV2
from tests._runtime_requirements import require_torch_runtime

pytestmark = pytest.mark.torch_runtime


def _cfg() -> dict[str, object]:
    return {
        "width": 12,
        "depth": 2,
        "blocks_per_level": 1,
        "max_width": 24,
        "dropout": 0.0,
        "kernel_size": 3,
        "downsample": "blur",
        "upsample": "bilinear",
        "use_film": True,
        "activation": "silu",
        "head_mode": "shared",
    }


def test_build_unet_operator_v2_smoke() -> None:
    require_torch_runtime()
    model = build_model_from_name(
        model_name="unet_operator_v2",
        input_dim=3,
        grid_shape=(9, 8),
        model_cfg={"backend": "torch", "unet_operator_v2_cfg": _cfg()},
        out_channels=4,
        output_keys=["ne", "ni", "Te", "phi"],
        unet_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
    )
    assert isinstance(model, UNetOperatorV2)
    assert model.output_keys == ["ne", "ni", "Te", "phi"]
    assert model.unet_operator_v2_cfg["head_mode"] == "shared"


def test_unet_operator_v2_forward_shape() -> None:
    require_torch_runtime()
    model = UNetOperatorV2(
        input_dim=3,
        grid_shape=(9, 8),
        out_channels=4,
        output_keys=["ne", "ni", "Te", "phi"],
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
        unet_operator_v2_cfg=_cfg(),
        backend="torch",
    )
    spatial = np.random.default_rng(21).normal(size=(9, 8, 5)).astype(np.float32)
    cond = np.random.default_rng(22).normal(size=(2, 3)).astype(np.float32)
    model.set_static_spatial_features(spatial)
    out = model.forward(cond)
    pred = model.predict_fields(cond)
    assert out.shape == (2, 4, 9, 8)
    assert set(pred.keys()) == {"ne", "ni", "Te", "phi"}
    assert np.isfinite(out).all()


def test_unet_operator_v2_checkpoint_roundtrip(tmp_path: Path) -> None:
    require_torch_runtime()
    model = UNetOperatorV2(
        input_dim=3,
        grid_shape=(9, 8),
        out_channels=4,
        output_keys=["ne", "ni", "Te", "phi"],
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
        unet_operator_v2_cfg=_cfg(),
        backend="torch",
    )
    spatial = np.random.default_rng(23).normal(size=(9, 8, 5)).astype(np.float32)
    cond = np.random.default_rng(24).normal(size=(2, 3)).astype(np.float32)
    model.set_static_spatial_features(spatial)
    pred_before = model.forward(cond)
    save_checkpoint(model, tmp_path / "ckpt_unet_operator_v2")
    loaded = load_checkpoint(tmp_path / "ckpt_unet_operator_v2")
    loaded.set_static_spatial_features(spatial)
    pred_after = loaded.forward(cond)
    assert isinstance(loaded, UNetOperatorV2)
    np.testing.assert_allclose(pred_before, pred_after, atol=1e-6, rtol=1e-6)


def test_unet_operator_v2_rejects_invalid_head_mode() -> None:
    require_torch_runtime()
    bad = dict(_cfg())
    bad["head_mode"] = "too_many_heads"
    with pytest.raises(ValueError, match="head_mode"):
        UNetOperatorV2(
            input_dim=3,
            grid_shape=(8, 8),
            out_channels=2,
            output_keys=["ne", "Te"],
            input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
            unet_operator_v2_cfg=bad,
            backend="torch",
        )


def test_film_toggle_preserves_shared_initial_weights_and_identity_prediction():
    require_torch_runtime()
    import torch
    kwargs = dict(input_dim=2, grid_shape=(9, 11), out_channels=3,
                  output_keys=["temperature", "pressure", "velocity"], seed=31,
                  input_feature_channels=["permittivity", "conductivity"])
    on = UNetOperatorV2(**kwargs, unet_operator_v2_cfg={**_cfg(), "use_film": True})
    off = UNetOperatorV2(**kwargs, unet_operator_v2_cfg={**_cfg(), "use_film": False})
    state_on, state_off = on.state_dict_numpy(), off.state_dict_numpy()
    for key, value in state_off.items():
        np.testing.assert_array_equal(state_on[key], value, err_msg=key)
    film_state = {key: value for key, value in state_on.items() if ".film." in key}
    assert film_state and all(np.count_nonzero(value) == 0 for value in film_state.values())
    spatial = np.random.default_rng(5).normal(size=(2, 9, 11, 2)).astype(np.float32)
    cond = np.asarray([[-0.5, 1.0], [0.25, -1.0]], dtype=np.float32)
    np.testing.assert_array_equal(on.forward(cond, spatial_features=spatial), off.forward(cond, spatial_features=spatial))
    prediction, _ = on.field_tensors(cond, spatial)
    prediction.mean().backward()
    gradients = [p.grad for name, p in on.net.named_parameters() if ".film." in name]
    assert gradients and all(g is not None and bool(torch.isfinite(g).all()) for g in gradients)
    assert sum(float(g.abs().sum()) for g in gradients) > 0.0


def test_operator_requires_declared_material_fields_after_restore(tmp_path):
    require_torch_runtime()
    model = UNetOperatorV2(input_dim=2, grid_shape=(9, 11), out_channels=1, output_keys=["heat_flux"],
                          input_feature_channels=["permittivity", "conductivity"], unet_operator_v2_cfg=_cfg())
    cond = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="permittivity.*conductivity"):
        model.predict_fields(cond)
    spatial = np.random.default_rng(7).normal(size=(9, 11, 2)).astype(np.float32)
    expected = model.forward(cond, spatial_features=spatial)
    model.set_static_spatial_features(spatial)
    np.testing.assert_array_equal(model.forward(cond), expected)
    path = save_checkpoint(model, tmp_path / "material_operator")
    loaded = load_checkpoint(path)
    with pytest.raises(ValueError, match="permittivity.*conductivity"):
        loaded.forward(cond)
    np.testing.assert_array_equal(loaded.forward(cond, spatial_features=spatial), expected)


@pytest.mark.parametrize("normalization,version", [("none", "unet_operator_v2_v2"), ("group", "unet_operator_v2_v1")])
def test_checkpoint_records_and_restores_actual_final_normalization(tmp_path, normalization, version):
    require_torch_runtime()
    model = UNetOperatorV2(2, (9, 11), 1, ["heat_flux"], input_feature_channels=["x", "y"],
                          unet_operator_v2_cfg={**_cfg(), "final_normalization": normalization})
    cond = np.asarray([[0.5, -0.25]], dtype=np.float32)
    spatial = np.random.default_rng(11).normal(size=(9, 11, 2)).astype(np.float32)
    expected = model.forward(cond, spatial_features=spatial)
    path = save_checkpoint(model, tmp_path / normalization)
    meta = json.loads((path / "meta.json").read_text())
    assert meta["impl_version"] == version
    assert meta["model_cfg"]["unet_operator_v2_cfg"]["final_normalization"] == normalization
    restored = load_checkpoint(path)
    assert restored.unet_operator_v2_cfg["final_normalization"] == normalization
    np.testing.assert_allclose(restored.forward(cond, spatial_features=spatial), expected, rtol=1e-6, atol=1e-6)
    meta["model_cfg"]["unet_operator_v2_cfg"]["final_normalization"] = "group" if normalization == "none" else "none"
    (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="impl_version.*conflicts"):
        load_checkpoint(path)


def test_operator_rejects_unimplemented_final_normalization():
    require_torch_runtime()
    with pytest.raises(ValueError, match="final_normalization must be one of"):
        UNetOperatorV2(2, (9, 11), unet_operator_v2_cfg={**_cfg(), "final_normalization": "layer"})
