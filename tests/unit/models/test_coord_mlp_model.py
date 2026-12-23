from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plasma_surrogate.infer.predictor import predict_fields
from tests._runtime_requirements import require_torch_runtime
from plasma_surrogate.models.deeponet.pod_deeponet_torch import fit_pod_basis_from_targets
from plasma_surrogate.models.mlp.coord_mlp_pod_residual import CoordMLPPODResidual
from plasma_surrogate.models.mlp.coord_mlp_torch import CoordMLPTorch
from plasma_surrogate.models.factory import build_model_from_name
from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint



def _model_cfg() -> dict[str, object]:
    return {
        "cond_hidden": [16, 16],
        "latent_dim": 12,
        "decoder_hidden": [24, 24],
        "decoder_activation": "gelu",
        "embedding": {
            "type": "fourier",
            "n_frequencies": 4,
            "include_raw": True,
            "frequency_scale": 10.0,
        },
    }


def _siren_model_cfg() -> dict[str, object]:
    return {
        "cond_hidden": [16, 16],
        "latent_dim": 12,
        "decoder_hidden": [24, 24],
        "embedding": {"type": "none"},
        "siren": {
            "enabled": True,
            "fusion": "split_add",
            "w0_initial": 10.0,
            "w0_hidden": 1.0,
            "fusion_cfg": {"cond_gain_init": 0.7, "point_gain_init": 1.3, "branch_norm": True},
        },
    }


def _pod_residual_cfg() -> dict[str, object]:
    return {
        "basis": {"rank": 3, "fit_scope": "train_only", "per_var": True, "center": True},
        "cond_hidden": [12, 12],
        "latent_dim": 8,
        "residual_hidden": [16, 16],
        "residual_activation": "gelu",
        "point_encoder": {
            "xy_fourier_frequencies": 2,
            "xy_frequency_scale": 10.0,
            "include_xy_raw": True,
            "include_aux_raw": True,
        },
        "coeff_loss_weight": 0.1,
        "residual_scale_init": 0.05,
    }


def _spatial_features(h: int = 8, w: int = 8) -> np.ndarray:
    spatial = np.zeros((h, w, 5), dtype=np.float32)
    spatial[..., 0] = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    spatial[..., 1] = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    spatial[..., 2] = 1.0
    spatial[..., 3] = 0.5
    spatial[..., 4] = 0.25
    return spatial


def _pod_basis_bundle() -> object:
    rng = np.random.default_rng(123)
    y = rng.normal(size=(6, 4, 8, 8)).astype(np.float32)
    return fit_pod_basis_from_targets(
        y,
        output_keys=["ne", "ni", "Te", "phi"],
        requested_rank=3,
        center=True,
        per_var=True,
    )


CHANNELS = ["x", "y", "mask_plasma", "distance_signed", "distance_any"]


def _coordinate_model(config):
    return CoordMLPTorch(
        input_dim=3, grid_shape=(8, 8), out_channels=2,
        output_keys=["density", "temperature"], input_feature_channels=CHANNELS, model_cfg=config,
    )


@pytest.mark.parametrize("kind", ["coord_mlp_fourier", "coord_mlp_siren"])
def test_coordinate_model_dynamic_outputs_and_checkpoint(tmp_path, kind):
    require_torch_runtime()
    config = _siren_model_cfg() if kind == "coord_mlp_siren" else _model_cfg()
    keys = ["density", "temperature", "potential", "aux"]
    model = build_model_from_name(
        model_name=kind, model_cfg=config, input_dim=3, grid_shape=(8, 8),
        out_channels=len(keys), output_keys=keys, unet_feature_channels=CHANNELS,
    )
    assert model.device.type == ("cuda" if model.torch.cuda.is_available() else "cpu")
    spatial = _spatial_features()
    model.set_static_spatial_features(spatial)
    cond = np.random.default_rng(1).normal(size=(3, 3)).astype(np.float32)
    fields = model.forward(cond)
    assert fields.shape == (3, len(keys), 8, 8)
    restored = load_checkpoint(save_checkpoint(model, tmp_path))
    assert isinstance(restored, CoordMLPTorch) and restored.model_type == kind
    restored.set_static_spatial_features(spatial)
    named = restored.predict_fields(cond)
    assert list(named) == keys
    np.testing.assert_array_equal(fields, np.concatenate(list(named.values()), axis=1))
    if kind == "coord_mlp_siren":
        assert restored.model_cfg["embedding"] == {"type": "none"}
        assert restored.model_cfg["siren"]["fusion"] == "split_add"
        assert restored.model_cfg["siren"]["fusion_cfg"] == config["siren"]["fusion_cfg"]
        assert "decoder_activation" not in restored.model_cfg


def test_coordinate_features_required_and_case_aligned():
    require_torch_runtime()
    model = _coordinate_model(_model_cfg())
    cond = np.ones((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="requires explicit geom_feature_pack spatial features"):
        model.forward(cond)
    with pytest.raises(ValueError, match="channels mismatch"):
        model.set_static_spatial_features(np.zeros((8, 8, 4), dtype=np.float32))
    spatial = np.stack([_spatial_features(), _spatial_features() + 0.1])
    out = model.forward(cond, spatial_features=spatial)
    assert out.shape == (2, 2, 8, 8)
    assert not np.array_equal(out[0], out[1])
    # Moving cases between SIMD lanes can change float32 rounding in the Fourier features.
    expected = model.forward(cond, spatial_features=spatial[::-1].copy())
    np.testing.assert_allclose(out[::-1], expected, atol=np.finfo(np.float32).eps, rtol=np.finfo(np.float32).eps)


def _pod_residual_model():
    return build_model_from_name(
        model_name="coord_mlp_pod_residual", input_dim=3, grid_shape=(8, 8),
        model_cfg=_pod_residual_cfg(), out_channels=4, output_keys=["ne", "ni", "Te", "phi"],
        unet_feature_channels=CHANNELS, pod_basis_bundle=_pod_basis_bundle(),
    )


def test_coord_mlp_pod_residual_forward_backward_and_checkpoint_roundtrip(tmp_path):
    require_torch_runtime()
    model = _pod_residual_model()
    model.set_static_spatial_features(_spatial_features())
    cond = np.ones((2, 3), dtype=np.float32)
    pred, coefficients = model.field_tensors(cond)
    assert pred.shape == (2, 4, 8, 8)
    auxiliary, diag = model.coefficient_loss(
        coefficients, np.zeros(pred.shape, dtype=np.float32),
        loss_cfg={"coord_mlp_pod_residual": {"coeff_loss_weight": 0.1}},
    )
    assert diag["loss_aux_coeff_weighted"] == pytest.approx(0.1 * diag["loss_aux_coeff"])
    optimizer = model.torch.optim.SGD(model.net.parameters(), lr=1.0e-3)
    (pred.sum() * 0.01 + auxiliary).backward()
    optimizer.step()

    ckpt_dir = tmp_path / "coord_mlp_pod_residual_ckpt"
    save_checkpoint(model, ckpt_dir)
    loaded = load_checkpoint(ckpt_dir)
    assert isinstance(loaded, CoordMLPPODResidual)
    loaded.set_static_spatial_features(_spatial_features())
    np.testing.assert_array_equal(loaded.forward(cond), model.forward(cond))


def test_coord_mlp_pod_residual_capability_routes_product_inference(tmp_path: Path) -> None:
    require_torch_runtime()
    model = _pod_residual_model()

    class _FeatureBuilder:
        def __init__(self) -> None:
            self.scaling_required = False

        def require_coord_feature_scaling_enabled(self) -> None:
            self.scaling_required = True

        @staticmethod
        def resolve_coord_feature_channels(candidate) -> list[str]:
            return list(candidate.input_feature_channels)

        @staticmethod
        def build_grid_feature_rows(geom, channels, *, case_structure=None) -> np.ndarray:
            del geom
            assert case_structure is None
            assert channels == ["x", "y", "mask_plasma", "distance_signed", "distance_any"]
            return _spatial_features().reshape(-1, len(channels))

    checkpoint = save_checkpoint(model, tmp_path / "pod_residual_inference")
    loaded = load_checkpoint(checkpoint)
    feature_builder = _FeatureBuilder()
    geom = type("Geom", (), {"mask_plasma": np.ones((8, 8), dtype=np.float32)})()
    fields = predict_fields(loaded, np.ones((3,), dtype=np.float32), geom, feature_builder=feature_builder)

    assert loaded.requires_spatial_features is True
    assert loaded.requires_scaled_spatial_features is True
    assert feature_builder.scaling_required is True
    assert set(fields) == {"ne", "ni", "Te", "phi"}
    assert all(np.asarray(field).shape == (1, 8, 8) for field in fields.values())


def test_fourier_requires_fourier_embedding():
    require_torch_runtime()
    config = _model_cfg()
    config["embedding"]["type"] = "siren"
    with pytest.raises(ValueError, match="must be fourier"):
        _coordinate_model(config)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("embedding", {"type": "fourier"}, "embedding.type must be none"),
    ("decoder_activation", "gelu", "decoder_activation is not used for SIREN"),
    ("enabled", False, "siren.enabled must be true"),
    ("w0_initial", 0.0, "w0_initial must be > 0"),
    ("w0_hidden", 0.0, "w0_hidden must be > 0"),
    ("fusion", "concat", "siren.fusion must be one of"),
    ("cond_gain_init", 0.0, "fusion_cfg.cond_gain_init must be > 0"),
    ("point_gain_init", 0.0, "fusion_cfg.point_gain_init must be > 0"),
    ("branch_norm", "true", "fusion_cfg.branch_norm must be a boolean"),
])
def test_siren_rejects_incompatible_settings(field, value, error):
    require_torch_runtime()
    config = _siren_model_cfg()
    siren = config["siren"]
    if field in siren["fusion_cfg"]:
        siren["fusion_cfg"][field] = value
    elif field in siren:
        siren[field] = value
    else:
        config[field] = value
    with pytest.raises(ValueError, match=error):
        _coordinate_model(config)


def test_siren_fusion_changes_predictions_without_altering_conditions():
    require_torch_runtime()
    config = _siren_model_cfg()
    split_model = _coordinate_model(config)
    config["siren"]["fusion"] = "gated_affine"
    gated_model = _coordinate_model(config)
    cond = np.ones((2, 3), dtype=np.float32)
    spatial = _spatial_features()
    gated = gated_model.forward(cond, spatial_features=spatial)
    assert gated.shape == (2, 2, 8, 8) and np.isfinite(gated).all()
    assert not np.array_equal(gated, split_model.forward(cond, spatial_features=spatial))
