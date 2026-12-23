from __future__ import annotations

import json

import pytest
import numpy as np

from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint
from plasma_surrogate.models.unet.simple_unet import UNetBaseline
from tests._runtime_requirements import require_torch_runtime

pytestmark = pytest.mark.torch_runtime


def test_unet_torch_initialization_uses_model_seed() -> None:
    require_torch_runtime()
    import torch

    def initial_weights(model_seed: int, ambient_seed: int) -> dict[str, np.ndarray]:
        torch.manual_seed(ambient_seed)
        ambient_state = torch.random.get_rng_state()
        model = UNetBaseline(
            input_dim=2,
            grid_shape=(8, 8),
            output_keys=["ne", "ni", "Te", "phi"],
            out_channels=4,
            backend="torch",
            input_feature_channels=["x", "y", "mask_plasma"],
            conv_cfg={
                "architecture": "response_scale",
                "base_channels": 4,
                "response_scale_cfg": {
                    "target_affine": {
                        "ne": {"mean": 0.0, "scale": 1.0},
                        "ni": {"mean": 0.0, "scale": 1.0},
                    },
                },
            },
            seed=model_seed,
        )
        assert torch.equal(ambient_state, torch.random.get_rng_state())
        return {name: weight.detach().cpu().numpy().copy() for name, weight in model.net.named_parameters()}

    first = initial_weights(model_seed=411, ambient_seed=7)
    repeated = initial_weights(model_seed=411, ambient_seed=8)
    other_seed = initial_weights(model_seed=412, ambient_seed=7)
    for name, weight in first.items():
        np.testing.assert_array_equal(weight, repeated[name], err_msg=name)
    assert any(not np.array_equal(weight, other_seed[name]) for name, weight in first.items())


def test_unet_torch_forward_accepts_batched_spatial_features() -> None:
    require_torch_runtime()
    model = UNetBaseline(
        input_dim=3,
        grid_shape=(8, 8),
        out_channels=2,
        output_keys=["density", "temperature"],
        backend="torch",
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
        conv_cfg={"base_channels": 8, "depth": 1, "upsample_mode": "deconv"},
        output_heads={"mode": "shared"},
    )
    spatial = np.random.default_rng(7).normal(size=(2, 8, 8, 5)).astype(np.float32)
    cond = np.random.default_rng(8).normal(size=(2, 3)).astype(np.float32)
    out = model.forward(cond, spatial_features=spatial)
    pred = model.predict_fields(cond, spatial_features=spatial)
    assert out.shape == (2, 2, 8, 8)
    assert set(pred.keys()) == {"density", "temperature"}


def test_unet_causal_em_head_routes_driver_into_plasma_response() -> None:
    require_torch_runtime()
    output_keys = ["ne", "ni", "Te", "phi", "Aphi_real", "Aphi_imag"]
    model = UNetBaseline(
        input_dim=2,
        grid_shape=(8, 8),
        out_channels=len(output_keys),
        output_keys=output_keys,
        backend="torch",
        input_feature_channels=["x", "y", "mask_plasma"],
        conv_cfg={"base_channels": 8, "depth": 1, "upsample_mode": "deconv"},
        output_heads={
            "mode": "causal_em",
            "driver_targets": ["Aphi_real", "Aphi_imag"],
            "response_targets": ["ne", "ni", "Te", "phi"],
            "hidden_channels": 8,
            "detach_driver": False,
        },
    )
    torch = model.torch
    raw = torch.randn(2, model.feature_dim, 8, 8, device=model.device)
    out = model._torch_forward(raw)
    assert tuple(out.shape) == (2, len(output_keys), 8, 8)
    response = out[:, output_keys.index("ne")].sum()
    driver_grad = torch.autograd.grad(response, model.net.head.driver_head.weight)[0]
    assert bool(torch.any(torch.abs(driver_grad) > 0).detach().cpu().item())


def test_unet_causal_em_head_requires_exact_target_partition() -> None:
    require_torch_runtime()
    with pytest.raises(ValueError, match="cover output_keys exactly"):
        UNetBaseline(
            input_dim=2,
            grid_shape=(8, 8),
            out_channels=4,
            output_keys=["ne", "phi", "Aphi_real", "Aphi_imag"],
            backend="torch",
            input_feature_channels=["x", "y"],
            conv_cfg={"base_channels": 4, "depth": 1},
            output_heads={
                "mode": "causal_em",
                "driver_targets": ["Aphi_real", "Aphi_imag"],
                "response_targets": ["ne"],
            },
        )


def test_unet_causal_em_checkpoint_roundtrip(tmp_path) -> None:
    require_torch_runtime()
    output_keys = ["ne", "phi", "Aphi_real", "Aphi_imag"]
    model = UNetBaseline(
        input_dim=2,
        grid_shape=(8, 8),
        out_channels=len(output_keys),
        output_keys=output_keys,
        backend="torch",
        input_feature_channels=["x", "y", "mask_plasma"],
        conv_cfg={"base_channels": 4, "depth": 1},
        output_heads={
            "mode": "causal_em",
            "driver_targets": ["Aphi_real", "Aphi_imag"],
            "response_targets": ["ne", "phi"],
            "hidden_channels": 4,
            "detach_driver": False,
        },
    )
    checkpoint = save_checkpoint(model, tmp_path / "causal_em_unet")
    metadata = json.loads((checkpoint / "meta.json").read_text(encoding="utf-8"))
    assert metadata["model_cfg"]["output_heads"]["mode"] == "causal_em"
    assert metadata["model_cfg"]["output_heads"]["driver_targets"] == ["Aphi_real", "Aphi_imag"]

    loaded = load_checkpoint(checkpoint)
    assert loaded.output_heads_mode == "causal_em"
    assert loaded.output_heads_effective == model.output_heads_effective
    spatial = np.zeros((1, 8, 8, 3), dtype=np.float32)
    prediction = loaded.forward(np.zeros((1, 2), dtype=np.float32), spatial_features=spatial)
    assert prediction.shape == (1, len(output_keys), 8, 8)


def test_unet_response_scale_is_positive_quasineutral_and_skip_free(tmp_path) -> None:
    require_torch_runtime()
    output_keys = ["ne", "ni", "Te", "phi"]
    response_cfg = {
        "density_imbalance_fraction": 0.05,
        "target_affine": {
            "ne": {"mean": 0.0, "scale": 1.0},
            "ni": {"mean": 0.0, "scale": 1.0},
        },
    }
    model = UNetBaseline(
        input_dim=2,
        grid_shape=(32, 32),
        out_channels=4,
        output_keys=output_keys,
        backend="torch",
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "mask_coil"],
        conv_cfg={
            "base_channels": 4,
            "architecture": "response_scale",
            "response_scale_cfg": response_cfg,
        },
        output_heads={"mode": "shared"},
    )
    spatial = np.zeros((1, 32, 32, 5), dtype=np.float32)
    spatial[:, :, :, 2] = 1.0
    spatial[:, 4:8, 4:8, 4] = 1.0
    prediction = model.forward(np.zeros((1, 2), dtype=np.float32), spatial_features=spatial)
    ne = prediction[:, output_keys.index("ne")]
    ni = prediction[:, output_keys.index("ni")]
    assert np.all(ne > 0.0)
    assert np.all(ni > 0.0)
    relative_difference = np.abs(ni - ne) / np.maximum(0.5 * (ni + ne), 1.0e-8)
    assert float(np.max(relative_difference)) <= 0.101
    assert not any(isinstance(module, model.torch.nn.ConvTranspose2d) for module in model.net.modules())

    checkpoint = save_checkpoint(model, tmp_path / "response_scale_unet")
    loaded = load_checkpoint(checkpoint)
    loaded_prediction = loaded.forward(np.zeros((1, 2), dtype=np.float32), spatial_features=spatial)
    np.testing.assert_allclose(loaded_prediction, prediction, rtol=1.0e-5, atol=1.0e-6)


def test_unet_response_scale_axisymmetric_neumann_padding_roundtrip(tmp_path) -> None:
    require_torch_runtime()
    output_keys = ["ne", "ni", "Te", "phi"]
    response_cfg = {
        "density_imbalance_fraction": 0.05,
        "radial_padding_mode": "axisymmetric_neumann",
        "target_affine": {
            "ne": {"mean": 0.0, "scale": 1.0},
            "ni": {"mean": 0.0, "scale": 1.0},
        },
    }
    model = UNetBaseline(
        input_dim=2,
        grid_shape=(32, 32),
        out_channels=4,
        output_keys=output_keys,
        backend="torch",
        input_feature_channels=["x", "y", "mask_plasma"],
        conv_cfg={
            "base_channels": 4,
            "architecture": "response_scale",
            "response_scale_cfg": response_cfg,
        },
        output_heads={"mode": "shared"},
    )
    first_conv = model.net.encoder[0][0]
    assert first_conv.__class__.__name__ == "_AxisymmetricNeumannConv2d"
    assert first_conv.radial_pad == 1
    assert first_conv.conv.padding == (0, 0)

    spatial = np.zeros((1, 32, 32, 3), dtype=np.float32)
    spatial[:, :, :, 2] = 1.0
    prediction = model.forward(np.zeros((1, 2), dtype=np.float32), spatial_features=spatial)
    assert prediction.shape == (1, 4, 32, 32)

    checkpoint = save_checkpoint(model, tmp_path / "axisymmetric_response_scale_unet")
    loaded = load_checkpoint(checkpoint)
    loaded_prediction = loaded.forward(np.zeros((1, 2), dtype=np.float32), spatial_features=spatial)
    np.testing.assert_allclose(loaded_prediction, prediction, rtol=1.0e-5, atol=1.0e-6)
    assert loaded.net.encoder[0][0].__class__.__name__ == "_AxisymmetricNeumannConv2d"
