from __future__ import annotations

import pytest
import numpy as np
from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint

from plasma_surrogate.core.model_specs import (
    MODEL_SPECS,
    PRODUCT_STATUS_FIRST_CLASS,
    get_model_spec,
    model_names_by_product_status,
)
from plasma_surrogate.models.cno.operator_unet import CNOOperatorUNet
from plasma_surrogate.models.cno.simple_cno import CNOBaseline
from plasma_surrogate.models.deeponet.geom_deeponet_siren import GeomDeepONetSIREN
from plasma_surrogate.models.deeponet.plasma_operator_torch import DeepONetPlasmaOperatorTorch
from plasma_surrogate.models.factory import build_model_from_name
from plasma_surrogate.models.fno.factorized_fno import FFNOBaseline
from plasma_surrogate.models.fno.simple_fno import FNOBaseline
from plasma_surrogate.models.mlp.coord_mlp_torch import CoordMLPTorch
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.models.mlp.global_vector_mlp import GlobalVectorMLP
from plasma_surrogate.models.unet.simple_unet import UNetBaseline
from plasma_surrogate.models.unet.unetpp import UNetPPBaseline
from plasma_surrogate.models.uno.simple_uno import UNOBaseline
from tests._runtime_requirements import require_torch_runtime


def _cfg_for(model_name: str) -> dict[str, object]:
    if model_name == "global_mlp":
        return {"hidden": [16, 16], "dropout": 0.0}
    if model_name == "global_resmlp":
        return {"width": 8, "blocks": 2, "dropout": 0.0}
    if model_name == "global_densemlp":
        return {"width": 8, "blocks": 2, "growth_rate": 4, "dropout": 0.0}
    if model_name == "unet":
        return {
            "backend": "torch",
            "conv_cfg": {"base_channels": 4, "depth": 1},
            "output_heads": {"mode": "shared"},
        }
    if model_name == "unetpp":
        return {
            "backend": "torch",
            "conv_cfg": {"base_channels": 4, "depth": 2},
            "output_heads": {"mode": "shared"},
        }
    if model_name in {"fno", "ffno"}:
        return {
            "backend": "torch",
            "n_modes": 2,
            "spectral_cfg": {"width": 8, "n_layers": 1},
        }
    if model_name == "u_no":
        return {
            "backend": "torch",
            "n_modes": 4,
            "uno_cfg": {"width": 16, "n_layers": 2, "dropout": 0.0},
        }
    if model_name == "cno_operator_unet":
        return {"cno_operator_unet_cfg": {
            "width": 12, "depth": 2, "blocks_per_level": 1, "max_width": 24,
            "dropout": 0.0, "kernel_size": 3, "downsample": "blur",
            "upsample": "bilinear", "use_film": True,
        }}
    if model_name == "cno":
        return {
            "backend": "torch",
            "cno_cfg": {"width": 8, "n_layers": 1, "dropout": 0.0, "kernel_size": 3},
        }
    if model_name == "deeponet_plasma":
        return {
            "latent_dim": 8,
            "hidden_dim": 16,
            "trunk_input_mode": "geom_feature_pack",
            "missing_geom_feature_policy": "error",
        }
    if model_name == "coord_mlp_siren":
        return {
            "cond_hidden": [12],
            "latent_dim": 8,
            "decoder_hidden": [16],
            "embedding": {"type": "none"},
            "siren": {
                "enabled": True,
                "fusion": "split_add",
                "w0_initial": 10.0,
                "w0_hidden": 1.0,
            },
        }
    if model_name == "geom_deeponet_siren":
        return {
            "backend": "torch",
            "geom_deeponet_siren_cfg": {
                "latent_dim": 8,
                "trunk_hidden": 16,
                "trunk_layers": 1,
                "branch_hidden": 16,
                "branch_layers": 1,
                "dropout": 0.0,
                "trunk_w0": 10.0,
            },
        }
    raise AssertionError(f"missing test cfg for {model_name}")


@pytest.mark.torch_runtime
@pytest.mark.parametrize(
    ("model_name", "expected_type"),
    [
        ("global_mlp", GlobalMLP),
        ("global_resmlp", GlobalVectorMLP),
        ("global_densemlp", GlobalVectorMLP),
        ("unet", UNetBaseline),
        ("unetpp", UNetPPBaseline),
        ("fno", FNOBaseline),
        ("ffno", FFNOBaseline),
        ("u_no", UNOBaseline),
        ("cno", CNOBaseline),
        ("deeponet_plasma", DeepONetPlasmaOperatorTorch),
        ("coord_mlp_siren", CoordMLPTorch),
        ("geom_deeponet_siren", GeomDeepONetSIREN),
    ],
)
def test_build_first_class_model_from_name(model_name: str, expected_type: type[object]) -> None:
    require_torch_runtime()
    input_dim = 7 if model_name in {"deeponet_plasma", "geom_deeponet_siren"} else 3
    model = build_model_from_name(
        model_name=model_name,
        input_dim=input_dim,
        grid_shape=(8, 8),
        model_cfg=_cfg_for(model_name),
        out_channels=4,
        output_keys=["density", "ion_density", "temperature", "potential"],
    )
    assert isinstance(model, expected_type)
    assert model.backend == get_model_spec(model_name).backend
    assert model.model_type == model_name
    assert model.output_keys == ["density", "ion_density", "temperature", "potential"]
    if model_name == "u_no":
        assert model.n_modes == 4
    if model_name == "geom_deeponet_siren":
        assert model.input_feature_channels == ["x", "y"]


@pytest.mark.parametrize("model_name", sorted(MODEL_SPECS))
def test_factory_rejects_unsupported_backend_before_construction(model_name: str) -> None:
    requested = "torch" if model_name == "global_mlp" else "numpy"
    with pytest.raises(ValueError, match=rf"models\.{model_name}\.model_cfg\.backend must be"):
        build_model_from_name(
            model_name=model_name, input_dim=3, grid_shape=(8, 8), model_cfg={"backend": requested}
        )


def test_global_mlp_keeps_its_numpy_implementation() -> None:
    model = build_model_from_name(
        model_name="global_mlp", input_dim=2, grid_shape=(2, 2), model_cfg={"backend": "numpy", "hidden": [4]}
    )
    assert isinstance(model, GlobalMLP) and model.backend == "numpy"


@pytest.mark.parametrize(
    "model_name", ["unet", "unetpp", "unet_operator_v2", "fno", "ffno", "u_no", "cno", "cno_operator_unet"],
)
def test_grid_models_reject_unused_model_configuration(model_name: str) -> None:
    with pytest.raises(ValueError, match=rf"Unsupported models\.{model_name}\.model_cfg keys.*head_mlp"):
        build_model_from_name(
            model_name=model_name, input_dim=2, grid_shape=(4, 4),
            model_cfg={"head_mlp": {"enabled": True}},
        )


def test_factory_first_class_set_matches_model_specs() -> None:
    first_class = set(model_names_by_product_status(PRODUCT_STATUS_FIRST_CLASS))
    assert first_class == {
        name
        for name, spec in MODEL_SPECS.items()
        if spec.product_status == PRODUCT_STATUS_FIRST_CLASS
    }
    for model_name in first_class:
        assert get_model_spec(model_name).family


def test_unknown_model_fails_through_model_specs() -> None:
    with pytest.raises(ValueError, match="Unknown model spec"):
        build_model_from_name(
            model_name="not_a_model",
            input_dim=3,
            grid_shape=(8, 8),
            model_cfg={},
        )


@pytest.mark.torch_runtime
@pytest.mark.parametrize("model_name", ["unet", "unetpp", "fno", "ffno", "u_no", "cno", "cno_operator_unet"])
def test_grid_models_require_actual_declared_fields_and_restore_them(tmp_path, model_name):
    require_torch_runtime()
    model = build_model_from_name(
        model_name=model_name, input_dim=2, grid_shape=(9, 11), model_cfg=_cfg_for(model_name),
        out_channels=2, output_keys=["heat_flux", "temperature"],
        unet_feature_channels=["permittivity", "conductivity"],
    )
    if model_name == "cno_operator_unet":
        assert isinstance(model, CNOOperatorUNet)
    cond = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="permittivity.*conductivity"):
        model.predict_fields(cond)
    spatial = np.random.default_rng(9).normal(size=(9, 11, 2)).astype(np.float32)
    expected = model.forward(cond, spatial_features=spatial)
    assert expected.shape == (2, 2, 9, 11) and np.isfinite(expected).all()
    model.set_static_spatial_features(spatial)
    np.testing.assert_array_equal(model.forward(cond), expected)
    pred = model.predict_fields(cond)
    assert list(pred) == model.output_keys
    for i, name in enumerate(model.output_keys):
        np.testing.assert_array_equal(pred[name], expected[:, i:i + 1])
    # A case-specific batch overrides the shared map, preserving row order.
    batch = np.stack([spatial, -spatial])
    via_batch = model.forward(cond, spatial_features=batch)
    # Compare with the same batch size so convolution kernels have the same reduction order.
    negative = model.forward(cond, spatial_features=-spatial)
    assert not np.array_equal(expected, negative)
    np.testing.assert_array_equal(via_batch[0], expected[0])
    np.testing.assert_array_equal(via_batch[1], negative[1])
    model.set_static_spatial_features(None)
    with pytest.raises(ValueError, match="permittivity.*conductivity"):
        model.forward(cond)
    path = save_checkpoint(model, tmp_path / model_name)
    restored = load_checkpoint(path)
    assert type(restored) is type(model)
    assert restored.model_type == model.model_type
    with pytest.raises(ValueError, match="permittivity.*conductivity"):
        restored.forward(cond)
    np.testing.assert_array_equal(restored.forward(cond, spatial_features=spatial), expected)
