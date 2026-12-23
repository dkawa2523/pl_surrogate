from __future__ import annotations

import pytest
import numpy as np

from tests._runtime_requirements import require_torch_runtime
from plasma_surrogate.models.fno.simple_fno import FNOBaseline
from plasma_surrogate.models.fno.factorized_fno import FFNOBaseline
from plasma_surrogate.train.trainer import Trainer
from plasma_surrogate.data.geometry_context import build_signed_distance_fields

pytestmark = pytest.mark.torch_runtime


CHANNELS = ["x", "y", "mask_plasma", "distance_signed", "distance_any"]


@pytest.mark.parametrize(("model_type", "seed", "options", "epochs"), [
    (FNOBaseline, 2, {}, 6),
    (FNOBaseline, 3, {"skip_filter": "match_spectral"}, 2),
    (FFNOBaseline, 4, {}, 2),
    (FFNOBaseline, 2, {"local_skip_cfg": {"enabled": False, "init_scale": 0.0}}, 6),
    (FFNOBaseline, 2, {"local_skip_cfg": {"enabled": True, "init_scale": 0.0}}, 6),
])
def test_spectral_training_reduces_error(tmp_path, model_type, seed, options, epochs):
    require_torch_runtime()
    cond = np.random.default_rng(1).uniform(size=(12, 3)).astype(np.float32)
    axis = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    x, y = np.meshgrid(axis, axis)
    mask = (y > 0).astype(np.float32)
    signed = build_signed_distance_fields(mask)
    targets = cond[:, :, None, None] + np.stack([
        0.2 * np.sin(np.pi * x), 0.2 * np.cos(np.pi * y), 0.1 * np.sin(np.pi * (x + y)),
    ])
    spectral = {"width": 16, "n_layers": 2, "dealias_ratio": 0.67, "taper_alpha": 4.0, **options}
    if model_type is FFNOBaseline:
        spectral["skip_filter"] = "match_spectral"
        spectral["factorized_cfg"] = {"enabled": True, "mode": "separable_1d", "share_weights": False}
    model = model_type(
        input_dim=3, grid_shape=x.shape, seed=seed, n_modes=2,
        input_feature_channels=CHANNELS, spectral_cfg=spectral,
    )
    model.set_static_spatial_features(np.stack([x, y, mask, signed, np.abs(signed)], axis=-1))
    out = Trainer(tmp_path).run_unet(
        model, cond[:8], targets[:8], cond[8:], targets[8:],
        epochs=epochs, lr=5e-3, physics_cfg={"enabled": False},
    )
    pred = model.forward(cond[8:])
    assert pred.shape == targets[8:].shape and np.isfinite(pred).all()
    assert out.history[-1]["train_loss"] < out.history[0]["train_loss"]


def test_fno_spectral_filter_is_effective_on_retained_modes():
    require_torch_runtime()
    model = FNOBaseline(
        input_dim=3,
        grid_shape=(16, 16),
        seed=3,
        n_modes=6,
        input_feature_channels=CHANNELS,
        spectral_cfg={"width": 16, "n_layers": 1, "dealias_ratio": 0.67, "taper_alpha": 4.0},
    )
    spec = model.net.blocks[0].spec
    mask = spec._spectral_filter(
        h=16,
        w_half=(16 // 2) + 1,
        m1=min(spec.modes, 16),
        m2=min(spec.modes, (16 // 2) + 1),
        device=spec.weight_pos.device,
    )
    mask_np = mask.detach().cpu().numpy()
    assert mask_np.shape == (16, 9)
    assert float(mask_np[0, 0]) > 0.999
    assert float(mask_np.min()) < 0.99


def test_fno_skip_filter_match_spectral_reduces_high_frequency():
    require_torch_runtime()
    model = FNOBaseline(
        input_dim=3,
        grid_shape=(16, 16),
        seed=4,
        n_modes=6,
        input_feature_channels=CHANNELS,
        spectral_cfg={
            "width": 16,
            "n_layers": 1,
            "dealias_ratio": 0.67,
            "taper_alpha": 4.0,
            "skip_filter": "match_spectral",
        },
    )
    torch = model.torch
    block = model.net.blocks[0]
    x = torch.randn(2, 16, 16, 16, device=model.device)
    skip_raw = block.skip(x)
    skip_filt = block.spec.apply_filter_map(skip_raw)
    ft_raw = torch.fft.rfft2(skip_raw, norm="ortho").abs().detach()
    ft_filt = torch.fft.rfft2(skip_filt, norm="ortho").abs().detach()
    assert float(ft_filt.mean()) < float(ft_raw.mean())
