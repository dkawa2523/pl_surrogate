from __future__ import annotations

import json

import numpy as np
import pytest

from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint
from plasma_surrogate.models.mlp.global_vector_mlp import (
    GlobalVectorMLP,
    normalize_global_vector_mlp_cfg,
)
from tests._runtime_requirements import require_torch_runtime


pytestmark = pytest.mark.torch_runtime


def _build(model_type: str, *, seed: int = 7) -> GlobalVectorMLP:
    require_torch_runtime()
    model_cfg = {
        "width": 8,
        "blocks": 2,
        "dropout": 0.0,
        "weight_decay": 0.0,
    }
    if model_type == "global_densemlp":
        model_cfg["growth_rate"] = 4
    else:
        model_cfg["residual_scale"] = 1.0
    return GlobalVectorMLP(
        model_type=model_type,
        input_dim=3,
        grid_shape=(3, 2),
        out_channels=2,
        output_keys=["density", "potential"],
        model_cfg=model_cfg,
        seed=seed,
    )


@pytest.mark.parametrize("model_type", ["global_resmlp", "global_densemlp"])
def test_global_vector_mlp_forward_backward_and_field_shapes(model_type: str) -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(5, 3)).astype(np.float32)
    model = _build(model_type)

    before = model.state_dict_numpy()
    pred = model.forward(x, training=True)
    diag = model.backward(
        np.full_like(pred, 1.0e-3, dtype=np.float32),
        lr=1.0e-3,
        layer_lr_multipliers={"hidden": 1.0, "output": 2.0},
    )
    after = model.state_dict_numpy()

    assert pred.shape == (5, 12)
    assert model.extract_hidden(x).shape == (5, 8)
    assert set(model.predict_fields(x)) == {"density", "potential"}
    assert model.predict_fields(x)["density"].shape == (5, 1, 3, 2)
    assert np.isfinite(float(diag["step_rel_hidden_mean"]))
    assert np.isfinite(float(diag["step_rel_output"]))
    assert any(not np.array_equal(before[key], after[key]) for key in before)


def test_dense_mlp_compresses_features_before_the_field_head() -> None:
    model = _build("global_densemlp")
    assert int(model.net.output.in_features) == model.width
    assert int(model.net.output.out_features) == model.output_dim


@pytest.mark.parametrize("model_type", ["global_resmlp", "global_densemlp"])
def test_global_vector_mlp_ridge_refresh_reduces_training_loss(model_type: str) -> None:
    rng = np.random.default_rng(21)
    x = rng.normal(size=(18, 3)).astype(np.float32)
    target_scalar = 0.4 * x[:, :1] - 0.2 * x[:, 1:2] + 0.1 * x[:, 2:3]
    target = np.repeat(target_scalar, 12, axis=1).astype(np.float32)
    model = _build(model_type)

    loss_before = float(np.mean((model.forward(x) - target) ** 2))
    condition = model.fit_output_layer_ridge(
        model.extract_hidden(x),
        target,
        ridge=1.0e-4,
    )
    loss_after = float(np.mean((model.forward(x) - target) ** 2))

    assert np.isfinite(condition)
    assert loss_after < loss_before


@pytest.mark.parametrize("model_type", ["global_resmlp", "global_densemlp"])
def test_global_vector_mlp_checkpoint_roundtrip(tmp_path, model_type: str) -> None:
    x = np.arange(12, dtype=np.float32).reshape(4, 3) / 10.0
    model = _build(model_type, seed=13)
    expected = model.forward(x)
    ckpt_dir = save_checkpoint(model, tmp_path / model_type)

    meta = json.loads((ckpt_dir / "meta.json").read_text(encoding="utf-8"))
    restored = load_checkpoint(ckpt_dir)

    assert meta["model_type"] == model_type
    assert isinstance(restored, GlobalVectorMLP)
    assert restored.model_type == model_type
    assert restored.model_cfg == model.model_cfg
    np.testing.assert_allclose(restored.forward(x), expected, rtol=1.0e-6, atol=1.0e-6)


def test_global_vector_mlp_checkpoint_rejects_unknown_impl_version(tmp_path) -> None:
    model = _build("global_resmlp")
    ckpt_dir = save_checkpoint(model, tmp_path / "bad_version")
    meta_path = ckpt_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["impl_version"] = "future_layout"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="impl_version"):
        load_checkpoint(ckpt_dir)


@pytest.mark.parametrize(
    ("model_type", "cfg", "match"),
    [
        ("global_resmlp", {"width": 0}, "width"),
        ("global_densemlp", {"growth_rate": 0}, "growth_rate"),
        ("global_resmlp", {"activation": "relu"}, "activation"),
        ("global_densemlp", {"backend": "numpy"}, "backend"),
        ("global_resmlp", {"hidden": [8, 8]}, "unsupported keys"),
        ("global_resmlp", {"growth_rate": 4}, "unsupported keys"),
        ("global_densemlp", {"residual_scale": 1.0}, "unsupported keys"),
    ],
)
def test_global_vector_mlp_rejects_invalid_config(
    model_type: str,
    cfg: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        normalize_global_vector_mlp_cfg(cfg, model_type=model_type)
