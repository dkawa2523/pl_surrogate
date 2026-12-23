from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plasma_surrogate.data.geometry_provider import FixedGeometryProvider
from plasma_surrogate.infer import Predictor
from plasma_surrogate.models.heads.plasma_head import PlasmaHead
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


class _DummyDeepONetHead:
    def __init__(self, value: float = 0.0):
        self.used_predict_phi = False
        self.value = value
        self.last_rho = None

    def predict_phi(self, rho_eff, cond_vec, geom_ctx, refine_iters=0):
        del cond_vec, refine_iters
        self.used_predict_phi = True
        self.last_rho = np.asarray(rho_eff)
        h, w = geom_ctx.mask_plasma.shape
        return np.full((1, 1, h, w), self.value, dtype=np.float32)

    def predict_fields(self, cond_vec):
        raise AssertionError("predict_fields should not be used when predict_phi is available")


def test_plasma_head_prefers_predict_phi_for_deeponet_mode(tmp_path: Path, geometry_root: Path):
    head = _DummyDeepONetHead()
    target_role_schema = {
        "targets": [
            {"id": "electron_density", "role": "density_electron", "field_family": "density"},
            {"id": "electron_temperature", "role": "temperature_electron", "field_family": "temperature"},
            {"id": "plasma_potential", "role": "potential", "field_family": "electrostatic"},
        ],
    }
    engine = Predictor(
        model=GlobalMLP(
            input_dim=3,
            grid_shape=(8, 8),
            output_keys=["electron_density", "electron_temperature", "plasma_potential"],
            seed=0,
        ),
        cond_schema=CondSchema(order=["c0", "c1", "c2"]),
        axis_schema=AxisSchema(mode="steady"),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "infer",
        phi_mode="deeponet_poisson",
        deeponet_head=head,
        ood_cfg={"qoi": {"uniformity": {"target": "electron_density"}}},
        target_role_schema=target_role_schema,
    )
    res = engine.predict(
        cond={"c0": 0.1, "c1": 0.2, "c2": 0.3},
        geom={"geom_id": "default"},
        axis={"mode": "steady", "value": 0.0},
    )
    assert head.used_predict_phi is True
    assert res.fields_phys["plasma_potential"].shape == (1, 8, 8)


def test_learned_potential_uses_inverse_transform_before_grid_relaxation(geometry_root: Path):
    head = _DummyDeepONetHead(value=2.0)
    fields = {"phi": np.zeros((1, 1, 8, 8), dtype=np.float32)}
    rho_model = np.full_like(fields["phi"], 7.0)
    prediction, aux = PlasmaHead(mode="deeponet_poisson", jacobi_iters=1).apply(
        fields,
        geom_ctx=FixedGeometryProvider(geometry_root).get(),
        deeponet_head=head,
        cond_vec=np.array([0.0], dtype=np.float32),
        rho_eff_model=rho_model,
        inverse_potential=lambda values: 3 * values + 10,
    )
    np.testing.assert_array_equal(head.last_rho, rho_model)
    np.testing.assert_allclose(prediction["phi"][0, 0, 4, 4], 16.0)
    assert np.all(aux["rho_grid_proxy"] == 0.0)


def test_hard_boundary_requires_and_applies_dirichlet_data(geometry_root: Path):
    geometry = FixedGeometryProvider(geometry_root).get()
    head = PlasmaHead(mode="hard_bc_embed")
    fields = {"phi": np.zeros((1, 1, 8, 8), dtype=np.float32)}
    with pytest.raises(ValueError, match="requires geometry bc_dir_mask and bc_dir_value"):
        head.apply(fields, geometry)
    geometry.bc_dir_mask = np.zeros((8, 8), dtype=np.float32)
    geometry.bc_dir_mask[1, 1] = 1.0
    geometry.bc_dir_value = np.full((8, 8), 3.5, dtype=np.float32)
    prediction, _ = head.apply(fields, geometry)
    np.testing.assert_allclose(prediction["phi"][0, 0, 1, 1], 3.5)
