from __future__ import annotations

import numpy as np
import pytest

from plasma_surrogate.models.deeponet.pod_deeponet_torch import fit_pod_basis_from_targets
from plasma_surrogate.models.mlp.coord_mlp_pod_residual import CoordMLPPODResidual
from tests._runtime_requirements import require_torch_runtime


def _build_model() -> tuple[CoordMLPPODResidual, np.ndarray]:
    rng = np.random.default_rng(123)
    basis_targets = rng.normal(size=(6, 2, 4, 4)).astype(np.float32)
    basis_bundle = fit_pod_basis_from_targets(
        basis_targets,
        output_keys=["ne", "Te"],
        requested_rank=2,
        center=True,
        per_var=True,
    )
    model = CoordMLPPODResidual(
        input_dim=3,
        grid_shape=(4, 4),
        out_channels=2,
        output_keys=["ne", "Te"],
        input_feature_channels=["x", "y", "mask_plasma"],
        pod_basis_bundle=basis_bundle,
        model_cfg={
            "basis": {"rank": 2},
            "cond_hidden": [8],
            "latent_dim": 6,
            "residual_hidden": [8],
            "point_encoder": {"xy_fourier_frequencies": 2},
            "coeff_loss_weight": 0.1,
        },
        seed=7,
    )
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, 4, dtype=np.float32),
        np.linspace(0.0, 1.0, 4, dtype=np.float32),
        indexing="ij",
    )
    spatial = np.stack([xx, yy, np.ones_like(xx)], axis=-1).astype(np.float32)
    model.set_static_spatial_features(spatial)
    return model, spatial


def test_coefficient_loss_preserves_graph_and_existing_gradients():
    require_torch_runtime()
    model, spatial = _build_model()
    model.net.train()
    model.net.point_encoder.eval()
    cond = np.asarray([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    target = np.random.default_rng(456).normal(size=(2, 2, 4, 4)).astype(np.float32)
    fields, coefficients = model.field_tensors(cond, spatial)
    options = {"coord_mlp_pod_residual": {"coeff_loss_weight": 0.25}}
    loss, diagnostics = model.coefficient_loss(coefficients, target, loss_cfg=options)
    assert float(loss.detach()) == pytest.approx(0.25 * diagnostics["loss_aux_coeff"])
    param = next(model.net.parameters())
    param.grad = model.torch.full_like(param, 0.125)
    with model.torch.no_grad():
        _, repeated = model.coefficient_loss(coefficients, target, loss_cfg=options)
    assert repeated == diagnostics
    assert model.net.training and not model.net.point_encoder.training
    assert (param.grad == 0.125).all()
    (fields.sum() + loss).backward()
    assert model.torch.isfinite(param.grad).all()


def test_model_inputs_and_coefficient_loss_validate_shapes_support_and_weight():
    require_torch_runtime()
    model, spatial = _build_model()
    cond = np.ones((2, 3), dtype=np.float32)
    for shape in [(1, 2, 3), (2, 4)]:
        with pytest.raises(ValueError, match="cond must"):
            model.field_tensors(np.zeros(shape))
    with pytest.raises(ValueError, match="finite"):
        model.field_tensors(cond * np.nan)
    with pytest.raises(ValueError, match="spatial features batch mismatch"):
        model.field_tensors(cond, np.repeat(spatial[None], 3, axis=0))
    _, coefficients = model.field_tensors(cond)
    for shape in [(2, 2, 4), (1, 2, 4, 4), (2, 3, 4, 4), (2, 2, 3, 4)]:
        with pytest.raises(ValueError, match="target_raw must"):
            model.coefficient_loss(coefficients, np.ones(shape))
    target = np.zeros((2, 2, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="coeff_loss_weight must be finite"):
        model.coefficient_loss(coefficients, target, loss_cfg={"coord_mlp_pod_residual": {"coeff_loss_weight": -0.1}})
    target[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="target_raw must contain only finite values"):
        model.coefficient_loss(coefficients, target)
    mask = np.ones((2, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="inside supervised_mask"):
        model.coefficient_loss(coefficients, target, supervised_mask=mask)
    mask[0, 0, 0] = 0
    _, diagnostics = model.coefficient_loss(coefficients, target, supervised_mask=mask)
    assert np.isfinite(list(diagnostics.values())).all()
