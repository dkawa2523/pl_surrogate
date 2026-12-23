from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from plasma_surrogate.core.physics_contract import build_physics_cfg
from plasma_surrogate.core.torch_backend import require_torch
from tests._runtime_requirements import require_torch_runtime
from plasma_surrogate.models.deeponet.boundary_operator_torch import BoundaryOperatorTorch
from plasma_surrogate.train.loss_composer import compose_numpy, compose_torch
from plasma_surrogate.train.torch_losses import (
    masked_huber_loss_torch,
    masked_region_huber_loss_torch,
    physics_terms_torch,
    poisson_residual_fd_torch,
    sdf_continuous_weight_map_torch,
)

pytestmark = pytest.mark.torch_runtime


def test_poisson_residual_fd_torch_shape():
    require_torch_runtime()
    torch = require_torch()
    phi = torch.zeros((2, 1, 8, 8), dtype=torch.float32)
    res = poisson_residual_fd_torch(phi)
    assert tuple(res.shape) == (2, 1, 8, 8)


def test_poisson_residual_fd_torch_accepts_2d_eps_mask():
    require_torch_runtime()
    torch = require_torch()
    phi = torch.zeros((2, 1, 8, 8), dtype=torch.float32)
    eps = torch.ones((8, 8), dtype=torch.float32)
    mask = torch.ones((8, 8), dtype=torch.float32)
    res = poisson_residual_fd_torch(phi, eps=eps, mask=mask)
    assert tuple(res.shape) == (2, 1, 8, 8)


def test_model_grid_poisson_uses_the_same_plasma_reduction_and_gradient_in_both_backends():
    require_torch_runtime()
    torch = require_torch()
    y, x = np.indices((5, 6), dtype=np.float32)
    phi = x**2 + 2.0 * y**2
    fields = np.stack((phi, 2.0 * phi))
    mask = np.zeros_like(phi)
    mask[1, 2] = mask[3, 1] = 1.0
    geometry = SimpleNamespace(mask_plasma=mask, eps=np.full_like(phi, 3.0))
    cfg = build_physics_cfg({"terms": {"poisson": {"weight": 0.5}}, "symbols": {"potential": "voltage"}}, geometry)
    numpy_loss, gradient, _ = compose_numpy({"voltage": fields}, cfg)
    tensor = torch.tensor(fields, requires_grad=True)
    torch_loss, _ = compose_torch({"voltage": tensor}, None, geometry, cfg)
    torch_loss.backward()

    # The two active interior stencils have Laplacians 6 and 12 in each case respectively.
    assert numpy_loss == pytest.approx(0.5 * (6.0**2 + 12.0**2) / 2)
    assert torch_loss.item() == pytest.approx(numpy_loss)
    np.testing.assert_allclose(tensor.grad.numpy(), gradient, rtol=1e-6)
    assert gradient[0, 1, 2] == pytest.approx(-6.0)
    assert gradient[0, 1, 1] == pytest.approx(1.5)
    assert gradient[0, 0, 0] == 0.0


def test_physics_terms_torch_with_boundary_operator():
    require_torch_runtime()
    torch = require_torch()
    pred = {
        "density": torch.ones((2, 1, 8, 8), dtype=torch.float32),
        "temperature": torch.ones((2, 1, 8, 8), dtype=torch.float32),
        "potential": torch.zeros((2, 1, 8, 8), dtype=torch.float32),
    }
    bo = BoundaryOperatorTorch(primary_qoi_key="Gamma_i", freeze=False)
    total, terms = physics_terms_torch(
        pred_fields=pred,
        cond_vec=torch.zeros((2, 4), dtype=torch.float32),
        geom_ctx=None,
        cfg={
            "enabled": True,
            "poisson_weight": 0.1,
            "boundary_operator": {
                "enabled": True,
                "weight": 0.2,
                "mode": "operator_prior",
                "primary_qoi_key": "Gamma_i",
                "target_coeffs": {"density": 2.0},
            },
        },
        boundary_operator_model=bo,
    )
    assert float(total.detach().cpu().item()) >= 0.0
    assert "poisson" in terms
    assert terms["boundary_operator"] > 0.2


def test_enabled_torch_boundary_operator_requires_an_implementation():
    require_torch_runtime()
    torch = require_torch()
    phi = torch.ones((1, 1, 2, 2))
    with pytest.raises(ValueError, match="requires an attached Torch boundary operator"):
        physics_terms_torch(
            pred_fields={"potential": phi},
            cond_vec=torch.zeros((1, 2)),
            geom_ctx=None,
            cfg={"enabled": True, "boundary_operator": {"enabled": True, "weight": 1.0}},
        )


def test_physics_terms_torch_uses_pred_rho_eff_when_present():
    require_torch_runtime()
    torch = require_torch()
    potential = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
    pred_zero = {
        "density": torch.zeros((1, 1, 8, 8), dtype=torch.float32),
        "temperature": torch.zeros((1, 1, 8, 8), dtype=torch.float32),
        "potential": potential,
        "rho_eff": torch.zeros((1, 1, 8, 8), dtype=torch.float32),
    }
    pred_nonzero = {
        "density": torch.zeros((1, 1, 8, 8), dtype=torch.float32),
        "temperature": torch.zeros((1, 1, 8, 8), dtype=torch.float32),
        "potential": potential,
        "rho_eff": torch.ones((1, 1, 8, 8), dtype=torch.float32),
    }
    cfg = {"enabled": True, "poisson_weight": 1.0, "scale_rho": 1.0}
    total0, terms0 = physics_terms_torch(
        pred_fields=pred_zero,
        cond_vec=torch.zeros((1, 2), dtype=torch.float32),
        geom_ctx=None,
        cfg=cfg,
        boundary_operator_model=None,
    )
    total1, terms1 = physics_terms_torch(
        pred_fields=pred_nonzero,
        cond_vec=torch.zeros((1, 2), dtype=torch.float32),
        geom_ctx=None,
        cfg=cfg,
        boundary_operator_model=None,
    )
    assert float(total1.detach().cpu().item()) > float(total0.detach().cpu().item())
    assert float(terms1["poisson"]) > float(terms0["poisson"])


def test_compose_torch_returns_common_component_keys():
    require_torch_runtime()
    torch = require_torch()
    field = torch.arange(16, dtype=torch.float32).reshape((1, 1, 4, 4)).requires_grad_()
    total, components = compose_torch(
        pred_fields={"voltage": field},
        cond_vec=torch.zeros((1, 2), dtype=torch.float32),
        geom_ctx=None,
        physics_cfg={
            "enabled": True,
            "terms": {"poisson": {"weight": 0.1}},
            "symbols": {"potential": "voltage"},
        },
    )
    total.backward()
    assert float(total.detach().cpu().item()) > 0.0
    assert bool(torch.any(field.grad != 0.0))
    assert set(components.keys()) == {"data", "physics", "poisson", "boundary", "boundary_operator", "rho"}


def test_compose_torch_disabled_accepts_noncanonical_field_set():
    require_torch_runtime()
    torch = require_torch()
    pred = {
        "custom_target": torch.zeros((1, 1, 8, 8), dtype=torch.float32),
    }
    total, components = compose_torch(
        pred_fields=pred,
        cond_vec=torch.zeros((1, 2), dtype=torch.float32),
        geom_ctx=None,
        physics_cfg={"enabled": False},
    )
    assert float(total.detach().cpu().item()) == 0.0
    assert set(components.keys()) == {"data", "physics", "poisson", "boundary", "boundary_operator", "rho"}


def test_masked_huber_loss_torch_respects_mask():
    require_torch_runtime()
    torch = require_torch()
    pred = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32)
    tgt = torch.zeros_like(pred)
    full = masked_huber_loss_torch(pred, tgt, mask=None, delta=1.0)
    mask = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float32)
    part = masked_huber_loss_torch(pred, tgt, mask=mask, delta=1.0)
    assert float(full.detach().cpu().item()) > 0.0
    assert float(part.detach().cpu().item()) > 0.0
    assert float(part.detach().cpu().item()) < float(full.detach().cpu().item())


def test_masked_region_huber_loss_torch_boundary_weighting():
    require_torch_runtime()
    torch = require_torch()
    pred = torch.tensor([[[[4.0, 4.0], [1.0, 1.0]]]], dtype=torch.float32)
    tgt = torch.zeros_like(pred)
    mask = torch.ones((2, 2), dtype=torch.float32)
    dist = torch.tensor([[0.5, 0.5], [5.0, 5.0]], dtype=torch.float32)
    l_bulk = masked_region_huber_loss_torch(
        pred, tgt, mask, dist, delta=1.0, boundary_delta=2.0, w_bulk=1.0, w_boundary=1.0
    )
    l_edge = masked_region_huber_loss_torch(
        pred, tgt, mask, dist, delta=1.0, boundary_delta=2.0, w_bulk=1.0, w_boundary=4.0
    )
    assert float(l_edge.detach().cpu().item()) > float(l_bulk.detach().cpu().item())


def test_sdf_continuous_weight_map_torch_orders_weights():
    require_torch_runtime()
    torch = require_torch()
    mask = torch.tensor([[1.0, 1.0], [0.0, 0.0]], dtype=torch.float32)
    signed = torch.tensor([[0.0, 4.0], [-0.2, -5.0]], dtype=torch.float32)
    w = sdf_continuous_weight_map_torch(
        mask,
        signed,
        {
            "tau_in": 2.0,
            "tau_out": 1.5,
            "w_boundary": 3.0,
            "w_inner": 1.0,
            "w_chamber_floor": 0.08,
        },
    )
    assert float(w[0, 0, 0, 0].item()) > float(w[0, 0, 0, 1].item())
    assert float(w[0, 0, 0, 0].item()) > float(w[0, 0, 1, 0].item())
