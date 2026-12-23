from __future__ import annotations

import numpy as np
import pytest

from tests._runtime_requirements import torch_runtime_available


@pytest.mark.skipif(not torch_runtime_available(), reason="torch runtime unavailable")
@pytest.mark.parametrize("model_name", ["fno", "ffno", "u_no", "cno"])
def test_operator_response_contract_and_checkpoint(model_name: str, tmp_path) -> None:
    from plasma_surrogate.models.factory import build_model_from_name
    from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint

    family = {
        "fno": {"n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}},
        "ffno": {"n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}},
        "u_no": {"n_modes": 2, "uno_cfg": {"width": 4, "n_layers": 1}},
        "cno": {"cno_cfg": {"width": 4, "n_layers": 1, "kernel_size": 3}},
    }[model_name]
    cfg = {
        **family,
        "backend": "torch",
        "operator_response_cfg": {
            "enabled": True,
            "density_imbalance_fraction": 0.05,
            "radial_padding_mode": "axisymmetric_neumann",
            "native_scale": 4,
            "padding_cells": 1,
            "target_affine": {
                "ne": {"mean": 1.0e17, "scale": 2.0e16},
                "ni": {"mean": 1.0e17, "scale": 2.0e16},
            },
        },
    }
    model = build_model_from_name(
        model_name=model_name,
        model_cfg=cfg,
        input_dim=2,
        grid_shape=(16, 20),
        out_channels=4,
        output_keys=["ne", "ni", "Te", "phi"],
        unet_feature_channels=["x", "y", "mask_plasma"],
        seed=411,
    )
    backbone_shapes = []
    hook = model.net.backbone.register_forward_pre_hook(
        lambda _module, args: backbone_shapes.append(tuple(args[0].shape))
    )
    spatial = np.zeros((1, 16, 20, 3), dtype=np.float32)
    spatial[..., 2] = 1.0
    out = model.forward(np.ones((1, 2), dtype=np.float32), spatial_features=spatial)
    hook.remove()
    assert out.shape == (1, 4, 16, 20)
    assert backbone_shapes == [(1, 5, 6, 7)]
    assert np.isfinite(out).all()
    physical_ne = out[:, 0] * 2.0e16 + 1.0e17
    physical_ni = out[:, 1] * 2.0e16 + 1.0e17
    assert np.min(physical_ne) > 0.0
    assert np.min(physical_ni) > 0.0
    relative_imbalance = np.abs(physical_ni - physical_ne) / np.maximum(physical_ni + physical_ne, 1.0)
    assert np.max(relative_imbalance) <= 0.05 + 1.0e-6

    saved = save_checkpoint(model, tmp_path / model_name)
    restored = load_checkpoint(saved)
    restored_out = restored.forward(np.ones((1, 2), dtype=np.float32), spatial_features=spatial)
    np.testing.assert_allclose(restored_out, out, rtol=1.0e-5, atol=1.0e-5)
