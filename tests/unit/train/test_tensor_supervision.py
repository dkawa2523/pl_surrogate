"""Numerical/update parity of device-resident supervision and the NumPy lane."""
from __future__ import annotations

import numpy as np
import pytest

from plasma_surrogate.data.geometry_context import build_distance_fields
from plasma_surrogate.models.deeponet.pod_deeponet_torch import PODDeepONetTorch, fit_pod_basis_from_targets
from plasma_surrogate.models.unet.simple_unet import UNetBaseline
from plasma_surrogate.train import trainer as training
from tests._runtime_requirements import require_torch_runtime

pytestmark = pytest.mark.torch_runtime


def problem(kind):
    require_torch_runtime()
    import torch

    torch.set_num_threads(2)
    rng = np.random.default_rng(57)
    cond = rng.normal(size=(5, 2)).astype(np.float32)
    fields = rng.normal(size=(5, 2, 8, 8)).astype(np.float32)
    masks = np.zeros((5, 8, 8), dtype=np.float32)
    for i in range(5):
        masks[i, 1:7, 1:5+i%3] = 1
    distances = np.stack([build_distance_fields(m)[0] for m in masks])
    spatial = rng.normal(size=(5, 8, 8, 2)).astype(np.float32)
    keys = ["density", "temperature"]
    if kind == "pod":
        basis = fit_pod_basis_from_targets(fields, output_keys=keys, requested_rank=3,
                                          center=True, per_var=True, active_mask=masks)
        def construct():
            return PODDeepONetTorch(input_dim=2, grid_shape=(8, 8), out_channels=2,
                output_keys=keys, pod_basis_bundle=basis, seed=31,
                model_cfg={"hidden": [8, 8], "coeff_loss_weight": .05})
    else:
        def construct():
            return UNetBaseline(input_dim=2, grid_shape=(8, 8), out_channels=2,
                output_keys=keys, backend="torch", input_feature_channels=["x", "y"],
                conv_cfg={"base_channels": 4, "depth": 1}, seed=31)
    fast, legacy = construct(), construct()
    for model in (fast, legacy):
        model.device = torch.device("cpu")
        model.net.to(model.device)
    legacy.load_state_dict_numpy(fast.state_dict_numpy())
    loss = {"group_weighting": {"mode": "uniform_by_target"}, "supervised": {
        "type": "huber", "normalization": "sample_mean", "huber_delta": .7,
        "spatial": {"gradient_weight": .1, "gradient_normalization": "target_rms",
                    "gradient_spacing": [.2, .3], "gradient_epsilon": .05,
                    "multiscale_weight": .05, "multiscale_scales": [2, 4],
                    "boundary_weight": .25, "boundary_band_px": 2}}}
    return torch, fast, legacy, cond, fields, masks, distances, spatial, loss


@pytest.mark.parametrize("kind", ["pod", "unet"])
@pytest.mark.parametrize("clip", ["off", "global", "per_sample"])
@pytest.mark.parametrize("optimizer", [False, True])
def test_loss_raw_gradient_clipping_and_parameter_update_parity(monkeypatch, kind, clip, optimizer):
    torch, fast, legacy, cond, fields, masks, distance, spatial, loss = problem(kind)
    kwargs = dict(lr=.001, physics_cfg={"enabled": False}, loss_cfg=loss,
                  supervised_mask=masks, supervised_distance=distance,
                  spatial_features=spatial, batch_size_cases=2, shuffle_cases=False,
                  optimizer_contract={"grad_clip": {"mode": clip, "norm": .01}})
    fast_optimizer = torch.optim.AdamW(fast.net.parameters(), lr=.001) if optimizer else None
    legacy_optimizer = torch.optim.AdamW(legacy.net.parameters(), lr=.001) if optimizer else None
    a = training.train_one_epoch_unet(fast, cond, fields, torch_optimizer=fast_optimizer, **kwargs)
    monkeypatch.setattr(training, "_tensor_supervision_available", lambda *args: False)
    b = training.train_one_epoch_unet(legacy, cond, fields, torch_optimizer=legacy_optimizer, **kwargs)
    for key in ("total", "data", "aux", "grad_l2_total", "grad_norm_post_clip", "clip_ratio"):
        assert a[key] == pytest.approx(b[key], rel=3e-5, abs=2e-7), key
    if kind == "pod":
        assert a["aux"] > 0
        assert a["loss_aux_coeff_weighted"] == pytest.approx(b["loss_aux_coeff_weighted"], rel=3e-5)
    for key, value in fast.state_dict_numpy().items():
        np.testing.assert_allclose(value, legacy.state_dict_numpy()[key], rtol=3e-5, atol=4e-7, err_msg=key)


def test_case_batched_validation_matches_full_numpy_loss_with_variable_domains(tmp_path, monkeypatch):
    _, fast, legacy, cond, fields, masks, distance, spatial, loss = problem("pod")
    kwargs = dict(epochs=2, lr=.001, physics_cfg={"enabled": False}, loss_cfg=loss,
                  supervised_mask=masks, supervised_distance=distance,
                  spatial_train=spatial, spatial_val=spatial, batch_size_cases=2,
                  shuffle_cases=False, selection_cfg={"mode": "best_val_loss"})
    a = training.Trainer(tmp_path / "fast").run_unet(fast, cond, fields, cond, fields, **kwargs)
    monkeypatch.setattr(training, "_tensor_supervision_available", lambda *args: False)
    b = training.Trainer(tmp_path / "legacy").run_unet(legacy, cond, fields, cond, fields, **kwargs)
    for ar, br in zip(a.history, b.history):
        for key in ("train_data_loss", "val_data_loss", "val_aux_loss", "val_loss"):
            assert ar[key] == pytest.approx(br[key], rel=3e-5, abs=2e-7), key
