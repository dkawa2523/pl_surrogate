from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plasma_surrogate.infer.predictor import predict_fields
from tests._runtime_requirements import require_torch_runtime
from plasma_surrogate.models.deeponet.pod_deeponet_torch import (
    PODDeepONetTorch,
    POD_DEEPONET_IMPL_VERSION,
    fit_pod_basis_from_targets,
    fit_pod_descriptor_train_zscore,
    normalize_pod_deeponet_model_cfg,
)
from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint



def _build_targets(n: int = 6, h: int = 4, w: int = 4) -> np.ndarray:
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)
    yv, xv = np.meshgrid(yy, xx, indexing="ij")
    out = np.zeros((n, 2, h, w), dtype=np.float32)
    for i in range(n):
        out[i, 0] = (i + 1) * xv + 0.1 * yv
        out[i, 1] = (i + 1) * yv - 0.05 * xv
    return out


def test_fit_pod_basis_helper_clamps_rank() -> None:
    y = _build_targets(n=3, h=4, w=4)
    bundle = fit_pod_basis_from_targets(
        y,
        output_keys=["density", "temperature"],
        requested_rank=32,
        center=True,
        per_var=True,
    )
    assert set(bundle.basis_by_var.keys()) == {"density", "temperature"}
    assert bundle.basis_by_var["density"].shape == (3, 4, 4)
    assert bundle.mean_by_var["temperature"].shape == (4, 4)
    assert bundle.rank_by_var == {"density": 3, "temperature": 3}
    assert bundle.coeff_std_by_var["density"].shape == (3,)
    assert np.all(bundle.coeff_std_by_var["density"] > 0.0)


def test_fit_pod_basis_ignores_inactive_fill_values_with_case_masks() -> None:
    y = _build_targets(n=3, h=3, w=3)[:, :1]
    mask = np.ones((3, 3, 3), dtype=np.float32)
    mask[0, 0, 0] = 0.0
    mask[1, 2, 2] = 0.0
    first = y.copy()
    second = y.copy()
    first[:, 0][mask == 0.0] = 1.0e20
    second[:, 0][mask == 0.0] = -1.0e20

    bundle_a = fit_pod_basis_from_targets(
        first,
        output_keys=["density"],
        requested_rank=3,
        center=True,
        per_var=True,
        active_mask=mask,
    )
    bundle_b = fit_pod_basis_from_targets(
        second,
        output_keys=["density"],
        requested_rank=3,
        center=True,
        per_var=True,
        active_mask=mask,
    )

    np.testing.assert_allclose(bundle_a.mean_by_var["density"], bundle_b.mean_by_var["density"])
    np.testing.assert_allclose(
        np.abs(bundle_a.basis_by_var["density"]),
        np.abs(bundle_b.basis_by_var["density"]),
        atol=1.0e-6,
    )


def test_fit_pod_basis_fails_closed_for_empty_or_invalid_active_support() -> None:
    y = _build_targets(n=2, h=3, w=3)[:, :1]
    empty = np.ones((2, 3, 3), dtype=np.float32)
    empty[1] = 0.0
    with pytest.raises(ValueError, match="empty active masks"):
        fit_pod_basis_from_targets(
            y,
            output_keys=["density"],
            requested_rank=2,
            center=True,
            per_var=True,
            active_mask=empty,
        )

    invalid = y.copy()
    invalid[0, 0, 1, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite active targets"):
        fit_pod_basis_from_targets(
            invalid,
            output_keys=["density"],
            requested_rank=2,
            center=True,
            per_var=True,
            active_mask=np.ones((2, 3, 3), dtype=np.float32),
        )


def test_normalize_pod_model_cfg_canonicalizes_hidden() -> None:
    cfg = normalize_pod_deeponet_model_cfg(
        {"hidden_dim": 16, "latent_dim": 12, "basis": {"rank": 4, "fit_scope": "train_only", "per_var": True}},
    )
    assert cfg["hidden"] == [16, 12]
    assert "hidden_dim" not in cfg
    assert cfg["basis"]["fit_scope"] == "train_only"
    assert cfg["branch"]["activate_last_hidden"] is True
    assert cfg["branch"]["descriptor"]["mode"] == "raw"


def test_normalize_pod_model_cfg_resolves_improved_branch() -> None:
    cfg = normalize_pod_deeponet_model_cfg(
        {
            "hidden": [16, 12],
            "branch": {
                "activation": "silu",
                "activate_last_hidden": True,
                "descriptor": {
                    "mode": "compact",
                    "dim": 6,
                    "condition_dim": 4,
                    "compact_dim": 3,
                },
            },
        }
    )
    assert cfg["branch"]["activation"] == "silu"
    assert cfg["branch"]["activate_last_hidden"] is True
    assert cfg["branch"]["descriptor"] == {
        "mode": "compact",
        "dim": 6,
        "condition_dim": 4,
        "normalization": "layer_norm",
        "compact_dim": 3,
        "compact_activation": "silu",
    }


def test_fit_pod_descriptor_train_zscore_uses_training_rows_and_zeros_constants() -> None:
    descriptor_train = np.asarray(
        [[1.0, 10.0, 2.0], [3.0, 10.0, 6.0], [5.0, 10.0, 10.0]],
        dtype=np.float32,
    )
    stats = fit_pod_descriptor_train_zscore(descriptor_train)

    np.testing.assert_allclose(stats["mean"], [3.0, 10.0, 6.0])
    assert stats["std"][1] == pytest.approx(1.0)
    normalized_train = (descriptor_train - stats["mean"]) / stats["std"]
    np.testing.assert_allclose(normalized_train[:, 1], 0.0, atol=0.0, rtol=0.0)

    # A held-out row would materially change the statistics if it leaked into
    # fitting; the helper has no validation/test input and retains train values.
    held_out = np.asarray([[1000.0, -500.0, 900.0]], dtype=np.float32)
    leaked = fit_pod_descriptor_train_zscore(np.concatenate([descriptor_train, held_out], axis=0))
    assert not np.allclose(stats["mean"], leaked["mean"])
    np.testing.assert_allclose(stats["mean"], [3.0, 10.0, 6.0])


@pytest.mark.parametrize(
    "branch,match",
    [
        ({"activation": "invalid"}, "activation"),
        ({"descriptor": {"mode": "drop", "dim": 0}}, "dim"),
        ({"descriptor": {"mode": "compact", "dim": 4}}, "compact_dim"),
        (
            {"descriptor": {"mode": "drop", "dim": 4, "normalization": "layer_norm"}},
            "normalization",
        ),
    ],
)
def test_normalize_pod_model_cfg_rejects_invalid_branch(
    branch: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        normalize_pod_deeponet_model_cfg({"branch": branch})


def test_fit_pod_basis_can_select_rank_by_retained_energy() -> None:
    x = np.linspace(-1.0, 1.0, 8, dtype=np.float32)
    spatial = np.arange(16, dtype=np.float32).reshape(4, 4)
    y = (x[:, None, None] * spatial[None, :, :])[:, None, :, :]
    bundle = fit_pod_basis_from_targets(
        y,
        output_keys=["density"],
        requested_rank=6,
        center=True,
        per_var=True,
        energy_threshold=0.999,
        min_rank=1,
    )
    assert bundle.rank_by_var == {"density": 1}


def test_fit_pod_basis_relative_coefficient_floor_limits_tail_weight() -> None:
    rng = np.random.default_rng(3)
    y = rng.normal(size=(8, 1, 4, 4)).astype(np.float32)
    bundle = fit_pod_basis_from_targets(
        y,
        output_keys=["density"],
        requested_rank=8,
        center=True,
        per_var=True,
        coeff_std_floor_rel=0.1,
    )
    coeff_std = bundle.coeff_std_by_var["density"]
    assert float(np.min(coeff_std)) >= 0.1 * float(np.max(coeff_std)) * (1.0 - 1.0e-5)


@pytest.mark.parametrize(
    "basis,match",
    [
        ({"rank": 4, "min_rank": 5}, "min_rank"),
        ({"rank": 4, "energy_threshold": 0.0}, "energy_threshold"),
        ({"rank": 4, "coeff_std_floor_rel": 1.1}, "coeff_std_floor_rel"),
    ],
)
def test_normalize_pod_model_cfg_rejects_invalid_basis_controls(
    basis: dict[str, float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        normalize_pod_deeponet_model_cfg({"basis": basis})


def test_pod_deeponet_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    require_torch_runtime()

    y = _build_targets(n=5, h=4, w=4)
    bundle = fit_pod_basis_from_targets(
        y,
        output_keys=["density", "temperature"],
        requested_rank=4,
        center=True,
        per_var=True,
    )
    model = PODDeepONetTorch(
        input_dim=3,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["density", "temperature"],
        pod_basis_bundle=bundle,
        model_cfg={"hidden_dim": 16, "latent_dim": 12, "basis": {"rank": 4, "fit_scope": "train_only", "per_var": True, "center": True}},
    )
    cond = np.random.default_rng(3).normal(size=(2, 3)).astype(np.float32)
    pred = model.forward(cond)
    assert pred.shape == (2, 2, 4, 4)
    assert np.all(np.isfinite(pred))

    ckpt = save_checkpoint(model, tmp_path / "ckpt")
    loaded = load_checkpoint(ckpt)
    pred_loaded = loaded.forward(cond)
    assert pred_loaded.shape == pred.shape
    assert loaded.basis_rank_by_var == {"density": bundle.rank_by_var["density"], "temperature": bundle.rank_by_var["temperature"]}
    assert np.allclose(loaded.basis_bundle_numpy().basis_by_var["density"], bundle.basis_by_var["density"])
    assert loaded.impl_version == POD_DEEPONET_IMPL_VERSION
    for name, values in bundle.coeff_std_by_var.items():
        np.testing.assert_array_equal(loaded.basis_bundle_numpy().coeff_std_by_var[name], values)


def test_pod_deeponet_can_activate_every_hidden_layer() -> None:
    require_torch_runtime()

    bundle = fit_pod_basis_from_targets(
        _build_targets(n=4, h=4, w=4),
        output_keys=["density", "temperature"],
        requested_rank=3,
        center=True,
        per_var=True,
    )
    default_branch = PODDeepONetTorch(
        input_dim=4,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["density", "temperature"],
        pod_basis_bundle=bundle,
        model_cfg={"hidden": [8, 6]},
    )
    improved = PODDeepONetTorch(
        input_dim=4,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["density", "temperature"],
        pod_basis_bundle=bundle,
        model_cfg={
            "hidden": [8, 6],
            "branch": {"activation": "silu", "activate_last_hidden": True},
        },
    )

    assert [type(module).__name__ for module in default_branch.net.trunk] == [
        "Linear",
        "GELU",
        "Linear",
        "GELU",
    ]
    assert [type(module).__name__ for module in improved.net.trunk] == [
        "Linear",
        "SiLU",
        "Linear",
        "SiLU",
    ]


def test_pod_deeponet_drop_descriptor_preserves_first_conditions() -> None:
    require_torch_runtime()

    bundle = fit_pod_basis_from_targets(
        _build_targets(n=4, h=4, w=4),
        output_keys=["density", "temperature"],
        requested_rank=3,
        center=True,
        per_var=True,
    )
    model = PODDeepONetTorch(
        input_dim=7,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["density", "temperature"],
        pod_basis_bundle=bundle,
        model_cfg={
            "hidden": [8, 6],
            "branch": {
                "activate_last_hidden": True,
                "descriptor": {
                    "mode": "drop",
                    "condition_dim": 4,
                    "dim": 3,
                },
            },
        },
    )
    first = np.asarray([[0.1, 0.2, 0.3, 0.4, 1.0, 2.0, 3.0]], dtype=np.float32)
    second = first.copy()
    second[:, 4:] = np.asarray([[100.0, -50.0, 9.0]], dtype=np.float32)

    np.testing.assert_allclose(model.forward(first), model.forward(second), atol=0.0, rtol=0.0)
    assert model.branch_input_dim == 4
    assert model.net.trunk[0].in_features == 4


def test_pod_deeponet_compact_descriptor_checkpoint_roundtrip(tmp_path: Path) -> None:
    require_torch_runtime()

    bundle = fit_pod_basis_from_targets(
        _build_targets(n=4, h=4, w=4),
        output_keys=["density", "temperature"],
        requested_rank=3,
        center=True,
        per_var=True,
    )
    model = PODDeepONetTorch(
        input_dim=7,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["density", "temperature"],
        pod_basis_bundle=bundle,
        model_cfg={
            "hidden": [8, 6],
            "branch": {
                "activation": "gelu",
                "activate_last_hidden": True,
                "descriptor": {
                    "mode": "compact",
                    "condition_dim": 4,
                    "dim": 3,
                    "normalization": "layer_norm",
                    "compact_dim": 2,
                },
            },
        },
    )
    cond = np.random.default_rng(13).normal(size=(3, 7)).astype(np.float32)
    cond_t = model.torch.as_tensor(cond, dtype=model.torch.float32, device=model.device)
    adapted = model._adapt_branch_input_torch(cond_t).detach().cpu().numpy()
    np.testing.assert_allclose(adapted[:, :4], cond[:, :4], atol=0.0, rtol=0.0)
    assert adapted.shape == (3, 6)
    assert model.net.trunk[0].in_features == 6

    expected = model.forward(cond)
    checkpoint = save_checkpoint(model, tmp_path / "compact_ckpt")
    loaded = load_checkpoint(checkpoint)
    np.testing.assert_allclose(loaded.forward(cond), expected, atol=1.0e-6, rtol=1.0e-6)
    assert loaded.model_cfg["branch"]["descriptor"]["mode"] == "compact"
    assert loaded.model_cfg["branch"]["descriptor"]["condition_dim"] == 4


def test_pod_deeponet_train_zscore_is_persisted_and_reused_at_inference(tmp_path: Path) -> None:
    require_torch_runtime()

    bundle = fit_pod_basis_from_targets(
        _build_targets(n=4, h=4, w=4),
        output_keys=["density", "temperature"],
        requested_rank=3,
        center=True,
        per_var=True,
    )
    descriptor_train = np.asarray(
        [[1.0, 5.0, 2.0], [3.0, 5.0, 6.0], [5.0, 5.0, 10.0]],
        dtype=np.float32,
    )
    stats = fit_pod_descriptor_train_zscore(descriptor_train)
    model = PODDeepONetTorch(
        input_dim=7,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["density", "temperature"],
        pod_basis_bundle=bundle,
        descriptor_normalization_stats=stats,
        model_cfg={
            "hidden": [8, 6],
            "branch": {
                "activate_last_hidden": True,
                "descriptor": {
                    "mode": "raw",
                    "condition_dim": 4,
                    "dim": 3,
                    "normalization": "train_zscore",
                },
            },
        },
    )
    held_out = np.asarray(
        [[0.1, 0.2, 0.3, 0.4, 9.0, 5.0, 14.0]],
        dtype=np.float32,
    )
    held_out_t = model.torch.as_tensor(
        held_out,
        dtype=model.torch.float32,
        device=model.device,
    )
    adapted = model._adapt_branch_input_torch(held_out_t).detach().cpu().numpy()
    np.testing.assert_allclose(adapted[:, :4], held_out[:, :4], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        adapted[:, 4:],
        (held_out[:, 4:] - stats["mean"]) / stats["std"],
        atol=1.0e-6,
        rtol=1.0e-6,
    )
    assert adapted[0, 5] == pytest.approx(0.0)

    expected = model.forward(held_out)
    checkpoint = save_checkpoint(model, tmp_path / "train_zscore_ckpt")
    with np.load(Path(checkpoint) / "weights.npz") as weights:
        assert "torch::_pod_descriptor_mean" in weights.files
        assert "torch::_pod_descriptor_std" in weights.files
    loaded = load_checkpoint(checkpoint)
    np.testing.assert_allclose(loaded.forward(held_out), expected, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        loaded.net._pod_descriptor_mean.detach().cpu().numpy(),
        stats["mean"],
    )
    np.testing.assert_allclose(
        loaded.net._pod_descriptor_std.detach().cpu().numpy(),
        stats["std"],
    )


def test_pod_deeponet_coefficient_loss_is_differentiable() -> None:
    require_torch_runtime()

    y = _build_targets(n=5, h=4, w=4)
    bundle = fit_pod_basis_from_targets(
        y,
        output_keys=["density", "temperature"],
        requested_rank=4,
        center=True,
        per_var=True,
    )
    model = PODDeepONetTorch(
        input_dim=3,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["density", "temperature"],
        pod_basis_bundle=bundle,
        model_cfg={
            "hidden": [16, 12],
            "coeff_loss_weight": 0.25,
            "basis": {"rank": 4, "fit_scope": "train_only", "per_var": True, "center": True},
        },
    )
    cond = np.random.default_rng(4).normal(size=(2, 3)).astype(np.float32)
    target = y[:2]
    _, coefficients = model.field_tensors(cond)
    loss, diagnostics = model.coefficient_loss(coefficients, target)
    expected = diagnostics["loss_aux_coeff"] * 0.25
    assert diagnostics["loss_aux_total"] == pytest.approx(expected)
    assert float(loss.detach()) == pytest.approx(expected)
    with model.torch.no_grad():
        _, other_coefficients = model.field_tensors(cond)
        _, repeated = model.coefficient_loss(other_coefficients, target)
    assert diagnostics == repeated
    loss.backward()
    for head in model.net.var_heads.values():
        assert head.weight.grad.norm().item() > 0.0


def test_pod_deeponet_declares_cond_only_inference_capability() -> None:
    assert PODDeepONetTorch.requires_spatial_features is False


def test_pod_deeponet_predicts_from_conditions_without_geometry() -> None:
    require_torch_runtime()

    bundle = fit_pod_basis_from_targets(
        _build_targets(n=4, h=4, w=4),
        output_keys=["density", "temperature"],
        requested_rank=3,
        center=True,
        per_var=True,
    )
    model = PODDeepONetTorch(
        input_dim=3,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["density", "temperature"],
        pod_basis_bundle=bundle,
        model_cfg={"hidden": [16, 12], "basis": {"rank": 3, "fit_scope": "train_only", "per_var": True, "center": True}},
    )
    cond = np.asarray([0.5, -1.0, 0.25], dtype=np.float32)
    out = predict_fields(model, cond, geom=None, feature_builder=None)
    assert set(out) == {"density", "temperature"}
    for name, values in model.predict_fields(cond[None, :]).items():
        np.testing.assert_array_equal(out[name], values[0])
