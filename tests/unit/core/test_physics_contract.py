from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from plasma_surrogate.core.deeponet_contract import load_supervised_boundary_targets
from plasma_surrogate.core.physics_contract import build_physics_cfg, normalize_physics_terms, resolve_epoch_scaled_physics
from plasma_surrogate.data.geometry_context import GeometryContext


def _geom_ctx(*, dirichlet: bool = False) -> GeometryContext:
    h, w = 6, 6
    mask = np.ones((h, w), dtype=np.float32)
    mask[0, :] = 0.0
    dist = np.ones((h, w), dtype=np.float32)
    eps = np.ones((h, w), dtype=np.float32)
    coord = np.zeros((2, h, w), dtype=np.float32)
    return GeometryContext(
        mask_plasma=mask,
        distance_any=dist,
        dist0=dist.copy(),
        eps=eps,
        coord_grid=coord,
        regions={},
        bc_dir_mask=1.0 - mask if dirichlet else None,
        bc_dir_value=np.full((h, w), 2.0, dtype=np.float32) if dirichlet else None,
    )


def _term_weight(cfg: dict, name: str) -> float:
    for row in cfg.get("resolved_terms", []):
        if row.get("name") == name:
            return float(row.get("weight", 0.0))
    raise AssertionError(f"missing term: {name}")


def test_build_physics_cfg_disabled_default():
    cfg = build_physics_cfg({}, _geom_ctx(), default_enabled=False)
    assert cfg["enabled"] is False
    assert cfg["resolved_terms"] == []


@pytest.mark.parametrize("invalid", [0.0, np.nan])
def test_poisson_configuration_rejects_an_unusable_plasma_mask(invalid):
    geometry = _geom_ctx()
    geometry = replace(geometry, mask_plasma=np.full_like(geometry.mask_plasma, invalid))
    with pytest.raises(ValueError, match="poisson requires a finite, nonempty 2D plasma mask"):
        build_physics_cfg({"terms": {"poisson": {"weight": 1.0}}}, geometry)


def test_build_physics_cfg_enabled_with_boundary_operator():
    raw = {
        "enabled": True,
        "terms": {
            "poisson": {"weight": 0.12},
            "boundary": {"weight": 0.34},
            "boundary_operator": {"weight": 0.5},
        },
        "boundary_operator": {
            "enabled": True,
            "mode": "operator_prior",
            "primary_qoi_key": "Gamma_i",
        },
    }
    out = build_physics_cfg(raw, _geom_ctx(dirichlet=True), default_primary_qoi_key="Gamma_i")
    assert out["enabled"] is True
    assert np.isclose(_term_weight(out, "poisson"), 0.12)
    assert np.isclose(_term_weight(out, "boundary"), 0.34)
    assert out["boundary_operator"]["enabled"] is True
    assert out["boundary_operator"]["mode"] == "operator_prior"
    assert out["boundary_operator"]["primary_qoi_key"] == "Gamma_i"
    np.testing.assert_array_equal(out["bc_mask"][0], np.ones(6))
    np.testing.assert_array_equal(out["bc_value"][0], np.full(6, 2.0))


def test_normalize_physics_terms_uses_terms_weight():
    raw = {
        "enabled": True,
        "terms": {
            "poisson": {"weight": 0.9},
            "boundary": {"weight": 0.8},
            "boundary_operator": {"weight": 0.7},
        },
    }
    terms = normalize_physics_terms(raw)
    assert np.isclose(float(terms["poisson"]["weight"]), 0.9)
    assert np.isclose(float(terms["boundary"]["weight"]), 0.8)
    assert np.isclose(float(terms["boundary_operator"]["weight"]), 0.7)


def test_build_physics_cfg_uses_normalized_weights():
    raw = {
        "enabled": True,
        "terms": {
            "poisson": {"weight": 0.4},
            "boundary": {"weight": 0.3},
            "boundary_operator": {"weight": 0.5},
        },
        "boundary_operator": {"enabled": True},
    }
    out = build_physics_cfg(raw, _geom_ctx(dirichlet=True), default_primary_qoi_key="Gamma_i")
    assert np.isclose(_term_weight(out, "poisson"), 0.4)
    assert np.isclose(_term_weight(out, "boundary"), 0.3)
    assert np.isclose(float(out["boundary_operator"]["weight"]), 0.5)
    assert "resolved_terms" in out
    assert any(row["name"] == "poisson" for row in out["resolved_terms"])


def test_active_boundary_requires_explicit_dirichlet_arrays():
    with pytest.raises(ValueError, match="requires geometry bc_dir_mask and bc_dir_value"):
        build_physics_cfg({"terms": {"boundary": {"weight": 1.0}}}, _geom_ctx())


@pytest.mark.parametrize(
    ("operator_cfg", "error"),
    [
        ({"mode": "typo"}, "boundary_operator.mode"),
        ({"wafer_only": True}, "requires a wafer mask"),
        ({"mode": "supervised"}, "requires supervised_targets_npz"),
    ],
)
def test_active_boundary_operator_rejects_unavailable_inputs(operator_cfg, error):
    with pytest.raises(ValueError, match=error):
        build_physics_cfg(
            {"terms": {"boundary_operator": {"weight": 1.0}}, "boundary_operator": operator_cfg}, _geom_ctx()
        )


def test_active_poisson_carries_explicit_symbol_without_boundary_data():
    cfg = build_physics_cfg(
        {"terms": {"poisson": {"weight": 1.0}}, "symbols": {"potential": "voltage"}},
        _geom_ctx(),
    )
    assert cfg["enabled"]
    assert cfg["symbols"] == {"potential": "voltage"}
    assert "bc_value" not in cfg


def test_boundary_supervision_npz_requires_the_configured_array(tmp_path):
    path = tmp_path / "boundary.npz"
    np.savez(path, wrong=np.ones((2, 2)), flux=np.full((2, 2), 3.0))
    with pytest.raises(ValueError, match="missing 'Gamma_i'"):
        load_supervised_boundary_targets(path, primary_qoi_key="Gamma_i", expected_grid_shape=(2, 2))
    targets = load_supervised_boundary_targets(path, primary_qoi_key="flux", expected_grid_shape=(2, 2))
    np.testing.assert_array_equal(targets["flux"], np.full((1, 1, 2, 2), 3.0))


def test_normalize_physics_terms_supports_list_form_and_priority():
    raw = {
        "enabled": True,
        "terms": [
            {"name": "poisson", "weight": 0.51, "enabled": True},
            {"name": "boundary", "weight": 0.52, "enabled": True},
            {"name": "boundary_operator", "weight": 0.53, "enabled": True},
        ],
    }
    terms = normalize_physics_terms(raw)
    assert np.isclose(float(terms["poisson"]["weight"]), 0.51)
    assert np.isclose(float(terms["boundary"]["weight"]), 0.52)
    assert np.isclose(float(terms["boundary_operator"]["weight"]), 0.53)
    assert terms["poisson"]["source_key"] == "terms"


def test_resolve_epoch_scaled_physics_monotonic_ramp():
    base = {
        "enabled": True,
        "boundary_operator": {"enabled": True},
        "resolved_terms": [
            {"name": "poisson", "weight": 0.2, "enabled": True, "source_key": "x"},
            {"name": "boundary", "weight": 0.1, "enabled": True, "source_key": "x"},
            {"name": "boundary_operator", "weight": 0.3, "enabled": True, "source_key": "x"},
            {"name": "rho", "weight": 0.0, "enabled": False, "source_key": "x"},
        ],
    }
    cur = {"physics_lambda_ramp": {"start_epoch": 2, "end_epoch": 6, "scale_from": 0.0, "scale_to": 1.0}}
    s0 = resolve_epoch_scaled_physics(base, epoch=0, curriculum_cfg=cur)
    s4 = resolve_epoch_scaled_physics(base, epoch=4, curriculum_cfg=cur)
    s8 = resolve_epoch_scaled_physics(base, epoch=8, curriculum_cfg=cur)
    assert np.isclose(_term_weight(s0, "poisson"), 0.0)
    assert _term_weight(s0, "poisson") <= _term_weight(s4, "poisson") <= _term_weight(s8, "poisson")
    assert np.isclose(_term_weight(s8, "poisson"), 0.2)


def test_unknown_physics_setting_fails_at_configuration_boundary():
    raw = {"enabled": True, "unknown_option": 0.1}
    with pytest.raises(ValueError, match="train.physics has unsupported settings.*unknown_option"):
        build_physics_cfg(raw, _geom_ctx())


@pytest.mark.parametrize("bad_weight", [-1.0, float("inf"), float("nan")])
def test_normalize_physics_terms_rejects_invalid_weight(bad_weight):
    with pytest.raises(ValueError, match="weight"):
        normalize_physics_terms({"terms": {"poisson": {"enabled": True, "weight": bad_weight}}})


def test_normalize_physics_terms_rejects_unknown_term():
    with pytest.raises(ValueError, match="unsupported physics term"):
        normalize_physics_terms({"terms": {"continuity": {"enabled": True, "weight": 0.1}}})


def test_physics_term_setting_typo_does_not_silently_disable_the_term():
    with pytest.raises(ValueError, match="physics.terms.poisson has unsupported settings.*weigth"):
        build_physics_cfg({"terms": {"poisson": {"weigth": 0.2}}}, _geom_ctx())


def test_normalize_physics_terms_rejects_list_item_missing_required_keys():
    with pytest.raises(ValueError, match="missing required keys"):
        normalize_physics_terms({"terms": [{"name": "poisson", "weight": 0.1}]})


def test_normalize_physics_terms_rejects_term_local_symbols():
    with pytest.raises(ValueError, match="top-level physics.symbols"):
        normalize_physics_terms(
            {
                "terms": {
                    "poisson": {
                        "enabled": True,
                        "weight": 0.1,
                        "symbols": {"potential": "plasma_potential"},
                    }
                }
            }
        )
