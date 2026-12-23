from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plasma_surrogate.data.geometry_provider import FixedGeometryProvider
from plasma_surrogate.infer import Predictor
from plasma_surrogate.infer.qoi import compute_inference_qoi
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


def test_zero_mean_uniformity_and_bohm_proxy_are_unavailable_without_hiding_zero_mean(geometry_root):
    geom = FixedGeometryProvider(geometry_root).get()
    geom.coord_grid[0] = 1.0
    fields = {"ions": np.zeros((1, 8, 8)), "electron_energy": np.ones((1, 8, 8))}
    qoi, *_ = compute_inference_qoi(
        fields_phys=fields, geom_ctx=geom, ood_cfg={"qoi": {"uniformity": {"target": "ions"}}},
        target_role_schema={"targets": [
            {"id": "ions", "role": "density_ion"},
            {"id": "electron_energy", "role": "temperature_electron"},
        ]}, resolve_boundary_operator_inputs=lambda _: None,
    )
    assert qoi["uniformity_mean_density"] == qoi["bohm_flux_proxy_mean"] == qoi["bohm_flux_proxy_area_mean"] == 0.0
    assert np.isnan(qoi["uniformity"]) and np.isnan(qoi["bohm_flux_proxy_uniformity"]) and np.isnan(qoi["bohm_flux_proxy_area_cv"])
    assert qoi["uniformity_unavailable_reason"] == qoi["bohm_flux_proxy_uniformity_unavailable_reason"] == qoi["bohm_flux_proxy_area_unavailable_reason"] == "zero_mean"
    assert qoi["uniformity_sample_count"] > 0 and qoi["bohm_flux_proxy_sample_count"] > 0


def test_bohm_proxy_uses_declared_roles_and_reports_its_definition(geometry_root):
    geom = FixedGeometryProvider(geometry_root).get()
    fields = {"ions": np.full((1, 8, 8), 3.0), "electron_energy": np.full((1, 8, 8), 4.0)}
    qoi, *_ = compute_inference_qoi(
        fields_phys=fields, geom_ctx=geom,
        ood_cfg={"qoi": {"uniformity": {"target": "ions"}}},
        target_role_schema={"targets": [
            {"id": "ions", "role": "density_ion", "units": "m^-3"},
            {"id": "electron_energy", "role": "temperature_electron", "units": "eV"},
        ]}, resolve_boundary_operator_inputs=lambda _: None,
    )
    assert qoi["bohm_flux_proxy_mean"] == pytest.approx(3.0 * np.sqrt(4.0 + 1e-6))
    assert qoi["bohm_flux_proxy_density_target"] == "ions"
    assert qoi["bohm_flux_proxy_temperature_target"] == "electron_energy"
    assert qoi["bohm_flux_proxy_is_physical_flux"] is False
    assert "charge/mass coefficient omitted" in qoi["bohm_flux_proxy_definition"]
    assert qoi["bohm_flux_proxy_units"] == "m^-3 * sqrt(eV)"
    assert "bohm_flux_mean" not in qoi


@pytest.mark.parametrize("ambiguous", [False, True])
def test_bohm_proxy_missing_or_ambiguous_roles_are_unavailable_and_explicit_targets_win(geometry_root, ambiguous):
    geom = FixedGeometryProvider(geometry_root).get()
    fields = {key: np.ones((1, 8, 8)) for key in ("ions", "other_ions", "electron_energy")}
    targets = [{"id": "electron_energy", "role": "temperature_electron"}]
    if ambiguous:
        targets.extend({"id": key, "role": "density_ion"} for key in ("ions", "other_ions"))
    cfg = {"qoi": {"uniformity": {"target": "ions"}}}
    kwargs = dict(fields_phys=fields, geom_ctx=geom, ood_cfg=cfg,
                  target_role_schema={"targets": targets}, resolve_boundary_operator_inputs=lambda _: None)
    qoi, *_ = compute_inference_qoi(**kwargs)
    assert qoi["bohm_flux_proxy_unavailable_reason"] == (
        "ambiguous_ion_density_role" if ambiguous else "missing_ion_density_role"
    )
    assert "bohm_flux_proxy_mean" not in qoi
    cfg["qoi"]["bohm_flux_proxy"] = {"density_target": "ions", "temperature_target": "electron_energy"}
    qoi, *_ = compute_inference_qoi(**kwargs)
    assert qoi["bohm_flux_proxy_mean"] == pytest.approx(np.sqrt(1.0 + 1e-6))
    assert qoi["bohm_flux_proxy_units_unavailable_reason"] == "missing_input_units"
    cfg["qoi"]["bohm_flux_proxy"]["density_target"] = "missing"
    with pytest.raises(ValueError, match=r"qoi.bohm_flux_proxy.density_target.*missing"):
        compute_inference_qoi(**kwargs)


@pytest.mark.parametrize("boundary_enabled", [False, True])
def test_explicit_physics_diagnostic_toggle_preserves_independent_boundary_request(tmp_path, geometry_root, boundary_enabled):
    model = GlobalMLP(input_dim=3, grid_shape=(8, 8), output_keys=["ne", "Te", "phi"], seed=0)
    engine = Predictor(
        model=model, cond_schema=CondSchema(order=["c0", "c1", "c2"]),
        axis_schema=AxisSchema(mode="steady"), geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "disabled_physics",
        ood_cfg={
            "physics": {"enabled": False, "symbols": {"density": "ne", "temperature": "Te", "potential": "phi"}},
            "boundary_operator": {"enabled": boundary_enabled},
            "qoi": {"enabled": False}, "diagnostics": {"maps": {"enabled": True}},
        },
    )
    result = engine.predict({"c0": 0.2, "c1": 0.4, "c2": 0.6})
    assert np.all(np.isfinite(result.fields_phys["phi"]))
    assert "potential_grid_laplacian_mae" not in result.diagnostics
    assert "bc_potential_mae" not in result.diagnostics
    assert result.diagnostics["diagnostic_unavailable_reasons"]["potential_grid_laplacian_mae"] == "physics_diagnostics_disabled"
    assert ("boundary_operator_proxy_loss" in result.diagnostics) == boundary_enabled
    assert result.diagnostics["physics_diagnostics_available"] == boundary_enabled


def test_infer_boundary_qoi_and_diagnostics_smoke(tmp_path: Path, geometry_root: Path):
    model = GlobalMLP(
        input_dim=3, grid_shape=(8, 8), out_channels=4, output_keys=["ne", "ni", "Te", "phi"], seed=0
    )
    engine = Predictor(
        model=model,
        cond_schema=CondSchema(order=["c0", "c1", "c2"]),
        axis_schema=AxisSchema(mode="steady"),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "infer",
        target_role_schema={"targets": [
            {"id": "ni", "role": "density_ion", "units": "m^-3"},
            {"id": "Te", "role": "temperature_electron", "units": "eV"},
        ]},
        ood_cfg={
            "physics": {"symbols": {"density": "ne", "temperature": "Te", "potential": "phi"}},
            "qoi": {
                "uniformity": {
                    "target": "Te",
                    "region": "plasma_mid_height",
                    "mid_height_band_px": 1,
                }
            },
            "postprocess": {"positive_vars": ["Te"], "positive_floor": 0.0},
            "boundary_operator": {
                "enabled": True,
                "delta_edge": 1.5,
                "wafer_only": False,
                "mode": "operator_prior",
                "prior_coeffs": {"density": 0.08, "temperature": 0.06, "E_n": 0.04, "bias": 0.0},
                "loss_limit": 1e9,
            },
        },
    )

    cond = {"c0": 0.2, "c1": 0.4, "c2": 0.6}
    res = engine.predict(cond, save_outputs=True)
    assert "boundary_gamma_uniformity" in res.qoi
    assert "bohm_flux_proxy_uniformity" in res.qoi
    assert res.qoi["bohm_flux_proxy_density_target"] == "ni"
    assert res.qoi["bohm_flux_proxy_uniformity"] >= 0.0
    assert res.qoi["bohm_flux_proxy_mean"] >= 0.0
    assert res.qoi["uniformity_target"] == "Te"
    assert res.qoi["uniformity_region"] == "plasma_mid_height"
    assert "uniformity_max_density" in res.qoi
    assert res.qoi["uniformity_max_density"] >= res.qoi["uniformity_mean_density"]
    assert float(res.fields_phys["Te"].min()) >= 0.0
    engine.ood_cfg["postprocess"]["floor"] = 2.0
    with pytest.raises(ValueError, match="positive_floor"):
        engine.predict(cond)
    assert "boundary_operator_proxy_loss" in res.diagnostics
    assert res.diagnostics["boundary_band_n"] > 0


def test_infer_uniformity_preferred_targets_and_positive_string_smoke(tmp_path: Path, geometry_root: Path):
    model = GlobalMLP(input_dim=3, grid_shape=(8, 8), output_keys=["ne", "Te", "phi"], seed=0)
    engine = Predictor(
        model=model,
        cond_schema=CondSchema(order=["c0", "c1", "c2"]),
        axis_schema=AxisSchema(mode="steady"),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "infer_preferred",
        ood_cfg={
            "uniformity_region": "plasma_mid_height",
            "mid_height_band_px": 1,
            "qoi": {
                "uniformity": {
                    "target": None,
                    "preferred_targets": ["missing", "Te"],
                    "region": None,
                    "mid_height_band_px": None,
                }
            },
            "postprocess": {"positive_vars": "Te", "positive_floor": 0.0},
        },
    )

    cond = {"c0": 0.2, "c1": 0.4, "c2": 0.6}
    res = engine.predict(cond, save_outputs=True)

    assert res.qoi["uniformity_target"] == "Te"
    assert res.qoi["uniformity_region"] == "plasma_mid_height"
    assert float(res.fields_phys["Te"].min()) >= 0.0
    engine.ood_cfg["postprocess"]["floor"] = 2.0
    with pytest.raises(ValueError, match="positive_floor"):
        engine.predict(cond)


def test_infer_null_qoi_and_postprocess_configs_use_defaults(tmp_path: Path, geometry_root: Path):
    model = GlobalMLP(input_dim=3, grid_shape=(8, 8), output_keys=["ne", "Te", "phi"], seed=0)
    engine = Predictor(
        model=model,
        cond_schema=CondSchema(order=["c0", "c1", "c2"]),
        axis_schema=AxisSchema(mode="steady"),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "infer_null_cfg",
        ood_cfg={"qoi": None, "postprocess": None},
        target_role_schema={"positive_targets": ["ne"]},
    )

    cond = {"c0": 0.2, "c1": 0.4, "c2": 0.6}
    res = engine.predict(cond, save_outputs=True)

    assert "uniformity" in res.qoi
    assert "uniformity_target" in res.qoi


def test_infer_null_nested_ood_configs_use_defaults(tmp_path: Path, geometry_root: Path):
    model = GlobalMLP(input_dim=3, grid_shape=(8, 8), output_keys=["ne", "Te", "phi"], seed=0)
    engine = Predictor(
        model=model,
        cond_schema=CondSchema(order=["c0", "c1", "c2"]),
        axis_schema=AxisSchema(mode="steady"),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "infer_nested_null_cfg",
        ood_cfg={
            "qoi": {"uniformity": {"score_mode": None}},
            "uniformity_score_mode": None,
            "postprocess": None,
            "physics": None,
            "boundary_operator": None,
        },
        target_role_schema={"positive_targets": ["ne"]},
    )

    cond = {"c0": 0.2, "c1": 0.4, "c2": 0.6}
    res = engine.predict(cond, save_outputs=True)

    assert res.qoi["uniformity_score_mode"] == "relative"
    assert "boundary_gamma_uniformity" not in res.qoi


def test_infer_fields_without_default_qoi_and_unsampled_boundary(tmp_path: Path, geometry_root: Path):
    model = GlobalMLP(input_dim=3, grid_shape=(8, 8), output_keys=["ne", "ni", "phi"], seed=0)
    engine = Predictor(
        model=model,
        cond_schema=CondSchema(order=["c0", "c1", "c2"]),
        axis_schema=AxisSchema(mode="steady"),
        geometry_provider=FixedGeometryProvider(geometry_root),
        output_dir=tmp_path / "field_only",
        ood_cfg={
            "physics": {"symbols": {"potential": "phi"}},
            "diagnostics": {"maps": {"enabled": True}},
        },
        target_role_schema={"positive_targets": ["ne", "ni"]},
    )

    result = engine.predict(
        cond={"c0": 0.2, "c1": 0.4, "c2": 0.6},
        save_outputs=True,
    )

    assert result.fields_phys["phi"].shape == (1, 8, 8)
    assert "uniformity" not in result.qoi
    assert result.qoi["uniformity_unavailable_reason"] == "no_unique_default_target"
    assert "bc_potential_mae" not in result.diagnostics
    assert result.diagnostics["diagnostic_unavailable_reasons"]["bc_potential_mae"] == "missing_dirichlet_data"
    maps_path = tmp_path / "field_only" / "single" / result.case_key / "diagnostics_maps.npz"
    with np.load(maps_path) as maps:
        assert "boundary_operator_target" not in maps.files
        proxy_mean = float(np.mean(np.abs(maps["potential_grid_laplacian_map"]), dtype=np.float64))
        assert result.diagnostics["potential_grid_laplacian_mae"] == proxy_mean

    engine.ood_cfg["diagnostics"] = {"maps": {"enabled": False}}
    engine.ood_cfg["qoi"] = {"enabled": False}
    repeated = engine.predict(
        cond={"c0": 0.2, "c1": 0.4, "c2": 0.6},
        save_outputs=True,
    )
    assert repeated.qoi == {}
    assert not maps_path.exists()
