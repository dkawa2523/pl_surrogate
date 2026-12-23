from __future__ import annotations

import numpy as np
import pytest

from tests._runtime_requirements import require_torch_runtime
from plasma_surrogate.models.unet.simple_unet import UNetBaseline
from plasma_surrogate.models.factory import build_model_from_name
from plasma_surrogate.train.trainer import Trainer


pytestmark = pytest.mark.torch_runtime


@pytest.mark.parametrize("masked", [False, True])
def test_unet_learns_conditioned_fields_without_spatial_selection(tmp_path, masked):
    require_torch_runtime()
    cond = np.random.default_rng(0).uniform(size=(12, 3)).astype(np.float32)
    axis = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    targets = cond[:, :, None, None] + np.stack([0.2 * x, 0.3 * y, 0.1 * (x + y)])
    model = UNetBaseline(input_dim=3, grid_shape=x.shape, seed=1, conv_cfg={"base_channels": 8 if masked else 4})
    model.set_static_spatial_features(np.stack([x, y], axis=-1))
    supervision = {}
    if masked:
        supervision = {
            "loss_cfg": {"supervised": {"mask": "plasma_only", "normalization": "sample_mean"}},
            "supervised_mask": np.ones_like(x),
            "supervised_distance": np.ones_like(x),
        }
    out = Trainer(tmp_path).run_unet(
        model, cond[:8], targets[:8], cond[8:], targets[8:],
        epochs=6, lr=1e-2, physics_cfg={"enabled": False}, **supervision,
    )
    assert out.history[-1]["train_loss"] < out.history[0]["train_loss"]
    assert np.isfinite(out.history[-1]["val_loss"])
    assert np.isnan(out.history[-1]["val_balance_score"])
    assert all(row["selection_evaluated"] for row in out.history)


_CONV = {"base_channels": 8, "depth": 2, "upsample_mode": "bilinear", "nested_skip": True}
_ATTENTION = {"enabled": True, "reduction": 2, "gate_activation": "sigmoid"}
_MLP = {"cond_hidden": [16, 16], "latent_dim": 16, "decoder_hidden": [32, 32]}


@pytest.mark.parametrize(("kind", "config", "seed"), [
    ("unetpp", {"conv_cfg": _CONV}, 7),
    ("unetpp", {"conv_cfg": {**_CONV, "attention_cfg": _ATTENTION}}, 9),
    ("coord_mlp_fourier", {
        **_MLP, "decoder_activation": "gelu",
        "embedding": {"type": "fourier", "n_frequencies": 4, "include_raw": True, "frequency_scale": 10.0},
    }, 11),
    ("coord_mlp_siren", {
        **_MLP, "embedding": {"type": "none"},
        "siren": {
            "enabled": True, "fusion": "split_add", "w0_initial": 10.0, "w0_hidden": 1.0,
            "fusion_cfg": {"cond_gain_init": 0.7, "point_gain_init": 1.3, "branch_norm": True},
        },
    }, 11),
])
def test_train_four_fields_with_shared_and_batched_features(tmp_path, kind, config, seed):
    require_torch_runtime()
    cond = np.random.default_rng(seed).uniform(size=(12, 3)).astype(np.float32)
    axis = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    spatial = np.stack([x, y, np.ones_like(x), np.full_like(x, 0.5), np.full_like(x, 0.25)], axis=-1)
    a, b, c = cond.T[:, :, None, None]
    targets = np.stack([
        a + 0.15 * x, b + 0.10 * y, c + 0.08 * np.sin(np.pi * (x + y)), a - b + 0.05 * np.cos(np.pi * x),
    ], axis=1)
    model = build_model_from_name(
        model_name=kind, model_cfg=config, input_dim=3, grid_shape=x.shape, seed=seed, out_channels=4,
        output_keys=["density_e", "density_i", "temperature", "potential"],
        unet_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
    )
    model.set_static_spatial_features(spatial)
    out = Trainer(tmp_path).run_unet(
        model, cond[:8], targets[:8], cond[8:], targets[8:],
        epochs=4, lr=1e-2, physics_cfg={"enabled": False},
    )
    losses = [item["train_loss"] for item in out.history]
    assert len(losses) == 4 and np.isfinite(losses).all() and min(losses[1:]) < losses[0]
    pred = model.forward(cond[8:], spatial_features=np.repeat(spatial[None], 4, axis=0))
    assert pred.shape == targets[8:].shape and np.isfinite(pred).all()
    np.testing.assert_allclose(pred, model.forward(cond[8:]))
