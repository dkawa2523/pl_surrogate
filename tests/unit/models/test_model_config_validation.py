from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from plasma_surrogate.core.model_specs import MODEL_SPECS
from plasma_surrogate.data.geometry_context import GeometryContext
from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint
from plasma_surrogate.models.deeponet.pod_deeponet_torch import fit_pod_basis_from_targets
from plasma_surrogate.models.factory import build_model_from_name
from tests._runtime_requirements import require_torch_runtime


def _small_cfg(name: str) -> dict:
    if name == "global_mlp":
        return {"hidden": [4], "dropout": 0.0}
    if name in {"global_resmlp", "global_densemlp"}:
        return {"width": 4, "blocks": 1}
    if name == "deeponet_pod":
        return {"hidden": [4, 4], "basis": {"rank": 2}}
    if name in {"unet", "unetpp"}:
        return {"conv_cfg": {"base_channels": 2}}
    if name in {"unet_operator_v2", "cno_operator_unet"}:
        return {f"{name}_cfg": {"width": 4, "depth": 2, "max_width": 8, "blocks_per_level": 1}}
    if name in {"fno", "ffno"}:
        return {"n_modes": 2, "spectral_cfg": {"width": 8, "n_layers": 1}}
    if name in {"coord_mlp_fourier", "coord_mlp_siren"}:
        cfg = {"cond_hidden": [4], "latent_dim": 4, "decoder_hidden": [4]}
        if name == "coord_mlp_siren":
            cfg.update(embedding={"type": "none"}, siren={"enabled": True})
        return cfg
    if name == "coord_mlp_pod_residual":
        return {"basis": {"rank": 2}, "cond_hidden": [4], "latent_dim": 4,
                "residual_hidden": [4], "point_encoder": {"xy_fourier_frequencies": 2}}
    if name == "u_no":
        return {"n_modes": 2, "uno_cfg": {"width": 4, "n_layers": 1}}
    if name == "cno":
        return {"cno_cfg": {"width": 4, "n_layers": 1}}
    if name == "geom_deeponet_siren":
        return {"geom_deeponet_siren_cfg": {"latent_dim": 4, "trunk_hidden": 4, "trunk_layers": 1,
                                           "branch_hidden": 4, "branch_layers": 1}}
    if name == "deeponet_plasma":
        return {"latent_dim": 4, "hidden_dim": 8}
    raise AssertionError(name)


def _build(name: str, cfg: dict):
    basis = fit_pod_basis_from_targets(np.arange(3 * 64, dtype=np.float32).reshape(3, 1, 8, 8),
        output_keys=["temperature"], requested_rank=2, center=True, per_var=True)
    return build_model_from_name(model_name=name, input_dim=2, grid_shape=(8, 8), out_channels=1,
        output_keys=["temperature"], unet_feature_channels=["x", "y", "mask_plasma"],
        model_cfg=cfg, pod_basis_bundle=basis, seed=4)


@pytest.mark.parametrize("name", list(MODEL_SPECS))
def test_every_registered_model_rejects_unknown_requested_setting(name):
    cfg = _small_cfg(name)
    cfg["droput"] = 0.2
    with pytest.raises(ValueError, match=r"model_cfg.*droput"):
        _build(name, cfg)


@pytest.mark.torch_runtime
@pytest.mark.parametrize("name", list(MODEL_SPECS))
def test_every_registered_model_retains_finite_prediction_after_checkpoint(tmp_path, monkeypatch, name):
    require_torch_runtime()
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    model = _build(name, _small_cfg(name))
    restored = load_checkpoint(save_checkpoint(model, tmp_path / name))
    cond = np.asarray([[0.3, 0.8], [0.7, 0.2]], dtype=np.float32)
    yy, xx = np.mgrid[:8, :8].astype(np.float32) / 7
    spatial = np.stack([xx, yy, np.ones_like(xx)], axis=-1)
    if MODEL_SPECS[name].prediction_inputs == "geometry":
        ones = np.ones((8, 8), dtype=np.float32)
        geom = GeometryContext(mask_plasma=ones, distance_any=ones, dist0=ones, eps=ones, coord_grid=spatial[..., :2])
        kwargs = {"geom_ctx": geom, "spatial_features": spatial}
    elif MODEL_SPECS[name].requires_spatial_features:
        kwargs = {"spatial_features": spatial}
    else:
        kwargs = {}
    before = model.predict_fields(cond, **kwargs)
    after = restored.predict_fields(cond, **kwargs)
    assert set(before) == {"temperature"}
    assert np.all(np.isfinite(after["temperature"]))
    np.testing.assert_array_equal(before["temperature"], after["temperature"])


@pytest.mark.torch_runtime
@pytest.mark.parametrize(("name", "bad"), [
    ("global_mlp", {"rho_eff_head": True}),
    ("global_mlp", {"output_heads": {"mode": "shared"}}),
    ("deeponet_pod", {"coeff_loss_weigth": 0.2}),
    ("deeponet_pod", {"basis": {"rnak": 2}}),
    ("deeponet_pod", {"branch": {"descriptor": {"normalizaton": "train_zscore"}}}),
    ("fno", {"spectral_cfg": {"dropuot": 0.2}}),
    ("fno", {"spectral_cfg": {"factorized_cfg": {"enabled": True}}}),
    ("ffno", {"spectral_cfg": {"axis_mix_cfg": {"init_hh": 2}}}),
    ("unet", {"conv_cfg": {"base_chanels": 8}}),
    ("unetpp", {"conv_cfg": {"attention_cfg": {"enabld": True}}}),
    ("unetpp", {"conv_cfg": {"attention_cfg": {"enabled": "false"}}}),
    ("cno", {"cno_cfg": {"multiresoluton": True}}),
    ("u_no", {"uno_cfg": {"padding_faction": 0.1}}),
    ("unet_operator_v2", {"unet_operator_v2_cfg": {"use_flm": True}}),
    ("cno_operator_unet", {"cno_operator_unet_cfg": {"blocks_per_levl": 1}}),
    ("geom_deeponet_siren", {"geom_deeponet_siren_cfg": {"trunk_layres": 1}}),
    ("coord_mlp_fourier", {"embedding": {"n_frequences": 4}}),
    ("coord_mlp_siren", {"siren": {"enabled": True, "fusion_cfg": {"branch_nrom": True}}}),
    ("coord_mlp_pod_residual", {"point_encoder": {"xy_frequency_sclae": 2}}),
    ("deeponet_plasma", {"residual_head": {"enabld": True}}),
    ("deeponet_plasma", {"output_path": {"global_local": {"enabld": True}}}),
    ("deeponet_plasma", {"poisson_head": {"latent_dim": 4}}),
    ("fno", {"operator_response_cfg": {"target_affine": {"ne": {"sclae": 2}}}}),
    ("fno", {"output_heads": {"mode": "shared", "hiddden": 2}}),
    ("fno", {"output_heads": {"mode": "causal_em"}}),
])
def test_family_owned_nested_and_unsupported_settings_fail(name, bad):
    require_torch_runtime()
    cfg = deepcopy(_small_cfg(name))
    cfg.update(bad)
    with pytest.raises(ValueError, match=r"model_cfg"):
        _build(name, cfg)


def test_fourier_does_not_accept_unused_siren_parameters():
    with pytest.raises(ValueError, match="siren.*w0_hidden"):
        _build("coord_mlp_fourier", {"siren": {"w0_hidden": 9}})


@pytest.mark.torch_runtime
@pytest.mark.parametrize(("name", "key"), [
    ("unet", "conv_cfg"), ("unetpp", "conv_cfg"),
    ("unet_operator_v2", "unet_operator_v2_cfg"), ("fno", "spectral_cfg"), ("ffno", "spectral_cfg"),
    ("u_no", "uno_cfg"), ("cno", "cno_cfg"), ("cno_operator_unet", "cno_operator_unet_cfg"),
    ("geom_deeponet_siren", "geom_deeponet_siren_cfg"), ("coord_mlp_fourier", "embedding"),
    ("coord_mlp_siren", "siren"), ("coord_mlp_pod_residual", "point_encoder"),
    ("deeponet_pod", "basis"), ("deeponet_plasma", "output_path"), ("fno", "output_heads"),
])
@pytest.mark.parametrize("raw", [[], [("dropout", 0.2)]])
def test_nested_model_config_requires_a_mapping_without_coercion(name, key, raw):
    require_torch_runtime()
    cfg = _small_cfg(name)
    cfg[key] = raw
    with pytest.raises(ValueError, match=rf"model_cfg\.{key} must be a mapping"):
        _build(name, cfg)
