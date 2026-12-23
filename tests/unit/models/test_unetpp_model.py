from __future__ import annotations

import pytest
from pathlib import Path

import numpy as np

from plasma_surrogate.models.factory import build_model_from_name
from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint
from tests._runtime_requirements import require_torch_runtime
from plasma_surrogate.models.unet.unetpp import UNetPPBaseline

pytestmark = pytest.mark.torch_runtime


def test_unetpp_static_spatial_features_shape_validation() -> None:
    require_torch_runtime()
    model = UNetPPBaseline(
        input_dim=3,
        grid_shape=(8, 8),
        backend="torch",
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
        conv_cfg={"base_channels": 8, "depth": 2, "upsample_mode": "bilinear", "nested_skip": True},
        output_heads={"mode": "shared"},
    )
    with pytest.raises(ValueError, match="channels mismatch"):
        model.set_static_spatial_features(np.zeros((8, 8, 4), dtype=np.float32))


@pytest.mark.parametrize("upsample_mode", ["deconv", "resize_conv"])
def test_unetpp_build_smoke_supports_upsample_variants(upsample_mode: str) -> None:
    require_torch_runtime()
    model = build_model_from_name(
        model_name="unetpp",
        input_dim=3,
        grid_shape=(8, 8),
        model_cfg={
            "backend": "torch",
            "conv_cfg": {"base_channels": 8, "depth": 2, "upsample_mode": upsample_mode, "nested_skip": True},
            "output_heads": {"mode": "shared"},
        },
        out_channels=2,
        output_keys=["density", "temperature"],
        unet_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
    )
    assert isinstance(model, UNetPPBaseline)


def test_unetpp_response_scale_density_contract_and_checkpoint(tmp_path: Path) -> None:
    require_torch_runtime()
    conv_cfg = {
        "architecture": "response_scale",
        "base_channels": 8,
        "depth": 2,
        "upsample_mode": "resize_conv",
        "nested_skip": True,
        "response_scale_cfg": {
            "radial_padding_mode": "axisymmetric_neumann",
            "density_imbalance_fraction": 0.05,
            "target_affine": {
                "ne": {"mean": 1.0e17, "scale": 2.0e16},
                "ni": {"mean": 1.1e17, "scale": 2.5e16},
            },
        },
    }
    model = UNetPPBaseline(
        input_dim=2,
        grid_shape=(12, 16),
        out_channels=4,
        output_keys=["ne", "ni", "Te", "phi"],
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
        conv_cfg=conv_cfg,
        output_heads={"mode": "shared"},
    )
    spatial = np.zeros((2, 12, 16, 5), dtype=np.float32)
    spatial[..., 2] = 1.0
    cond = np.ones((2, 2), dtype=np.float32)
    pred = model.forward(cond, spatial_features=spatial)
    assert pred.shape == (2, 4, 12, 16)
    assert np.isfinite(pred).all()
    assert model.conv_cfg["architecture"] == "response_scale"
    assert model.conv_cfg["response_scale_cfg"]["radial_padding_mode"] == "axisymmetric_neumann"
    save_checkpoint(model, tmp_path / "response_scale")
    loaded = load_checkpoint(tmp_path / "response_scale")
    pred_loaded = loaded.forward(cond, spatial_features=spatial)
    np.testing.assert_allclose(pred, pred_loaded, atol=1e-6, rtol=1e-6)


def test_unetpp_response_scale_learned_stride_stem_preserves_full_resolution_input() -> None:
    require_torch_runtime()
    model = UNetPPBaseline(
        input_dim=2,
        grid_shape=(12, 16),
        out_channels=4,
        output_keys=["ne", "ni", "Te", "phi"],
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
        conv_cfg={
            "architecture": "response_scale",
            "base_channels": 8,
            "depth": 2,
            "upsample_mode": "resize_conv",
            "nested_skip": True,
            "response_scale_cfg": {
                "downsampling_stem": "learned_stride2_v1",
                "radial_padding_mode": "axisymmetric_neumann",
                "density_imbalance_fraction": 0.05,
                "target_affine": {
                    "ne": {"mean": 1.0, "scale": 2.0},
                    "ni": {"mean": 1.0, "scale": 2.0},
                },
            },
        },
        output_heads={"mode": "shared"},
    )
    assert model.net.response_stem is not None
    first = model.net.response_stem[0]
    assert first.conv.in_channels == 7
    spatial = np.zeros((1, 12, 16, 5), dtype=np.float32)
    spatial[..., 2] = 1.0
    out = model.forward(np.ones((1, 2), dtype=np.float32), spatial_features=spatial)
    assert out.shape == (1, 4, 12, 16)


def test_unetpp_rejects_unknown_response_scale_stem() -> None:
    require_torch_runtime()
    with pytest.raises(ValueError, match="downsampling_stem"):
        UNetPPBaseline(
            input_dim=2,
            grid_shape=(8, 8),
            out_channels=4,
            output_keys=["ne", "ni", "Te", "phi"],
            input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
            conv_cfg={
                "architecture": "response_scale",
                "response_scale_cfg": {"downsampling_stem": "unknown"},
            },
            output_heads={"mode": "shared"},
        )


@pytest.mark.parametrize(
    ("attention_cfg", "message"),
    [
        ({"enabled": True, "reduction": 0, "gate_activation": "sigmoid"}, "reduction must be >= 1"),
        ({"enabled": True, "reduction": 2, "gate_activation": "tanh"}, "gate_activation must be sigmoid"),
        ({"enabled": True, "reduction": 2, "gate_activation": "sigmoid"}, "deep_supervision.enabled=true"),
    ],
)
def test_unetpp_attn_rejects_invalid_attention_cfg(attention_cfg: dict[str, object], message: str) -> None:
    require_torch_runtime()
    conv_cfg = {
        "base_channels": 8,
        "depth": 2,
        "upsample_mode": "bilinear",
        "nested_skip": True,
        "attention_cfg": attention_cfg,
    }
    if "deep_supervision.enabled=true" in message:
        conv_cfg["deep_supervision"] = {"enabled": True}
    with pytest.raises(ValueError, match=message):
        UNetPPBaseline(
            input_dim=3,
            grid_shape=(8, 8),
            backend="torch",
            input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
            conv_cfg=conv_cfg,
            output_heads={"mode": "shared"},
        )


def test_unetpp_attn_response_scale_preserves_attention_and_boundary_metadata() -> None:
    require_torch_runtime()
    model = UNetPPBaseline(
        input_dim=2,
        grid_shape=(8, 8),
        out_channels=4,
        output_keys=["ne", "ni", "Te", "phi"],
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
        conv_cfg={
            "architecture": "response_scale",
            "base_channels": 8,
            "depth": 2,
            "upsample_mode": "resize_conv",
            "nested_skip": True,
            "attention_cfg": {"enabled": True, "reduction": 4, "gate_activation": "sigmoid"},
            "response_scale_cfg": {
                "radial_padding_mode": "axisymmetric_neumann",
                "density_imbalance_fraction": 0.05,
                "target_affine": {
                    "ne": {"mean": 1.0, "scale": 2.0},
                    "ni": {"mean": 1.0, "scale": 2.0},
                },
            },
        },
        output_heads={"mode": "shared"},
    )
    assert model.model_type == "unetpp"
    assert model.conv_cfg["attention_cfg"]["reduction"] == 4
    assert model.conv_cfg["architecture"] == "response_scale"
    assert model.impl_version == "response_scale_unetpp_attn_v1"
