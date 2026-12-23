from __future__ import annotations

from pathlib import Path
import hashlib
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from plasma_surrogate.core.input_modes import (
    GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
)
from plasma_surrogate.core.model_specs import MODEL_SPECS
from plasma_surrogate.train import model_dispatch
from plasma_surrogate.train.grid_contracts import resolve_geom_deeponet_siren_descriptor_contract
from plasma_surrogate.models.deeponet.plasma_operator_torch import DeepONetPlasmaOperatorTorch
from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
from plasma_surrogate.models._torch_spatial_base import TorchField
from plasma_surrogate.models.factory import build_model_from_name
from plasma_surrogate.train.model_dispatch import TrainDispatchContext, run_model_train_predict
from tests._runtime_requirements import require_torch_runtime
from plasma_surrogate.train.trainer import TrainOutput, Trainer
from plasma_surrogate.train.deeponet_runtime import resolve_deeponet_runtime


def test_registered_training_lanes_are_all_implemented():
    assert {spec.training_lane for spec in MODEL_SPECS.values()} == set(model_dispatch._TRAINERS)


class _IdentityTransforms:
    def __init__(self) -> None:
        self.target_transforms: dict[str, dict[str, Any]] = {}
        self.y_scalers: dict[str, Any] = {}

    def inverse_field_dict(self, fields: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: np.asarray(v, dtype=np.float32) for k, v in fields.items()}

    transform_field_dict = inverse_field_dict

    def inverse_fields(self, arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, dtype=np.float32)


def _ctx(tmp_path: Path, model_name: str, y_vars: list[str] | None = None) -> TrainDispatchContext:
    n, d, h, w = 8, 3, 4, 4
    rng = np.random.default_rng(42)
    cond = rng.normal(size=(n, d)).astype(np.float32)
    vars_eff = list(y_vars or ["density", "temperature", "potential", "flux"])
    y = np.abs(rng.normal(size=(n, len(vars_eff), h, w))).astype(np.float32)
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )

    coord_feature_pack = {
        "channels": ["x", "y", "distance_signed", "distance_any", "mask_plasma"],
        "data": np.stack(
            [
                xx,
                yy,
                np.zeros((h, w), dtype=np.float32),
                np.ones((h, w), dtype=np.float32),
                np.ones((h, w), dtype=np.float32),
            ],
            axis=0,
        ).astype(np.float32),
    }
    return TrainDispatchContext(
        run_cfg={"train": {}},
        prediction_config={"phi_mode": "direct", "primary_qoi_key": "Gamma_i"},
        model_name=model_name,
        model_dir=tmp_path / "dispatch_model",
        seed=0,
        cases=[{"case_id": f"case_{i}", "y": dict(zip(vars_eff, fields))} for i, fields in enumerate(y)],
        h=h,
        w=w,
        y_vars=vars_eff,
        cond_scaled=cond,
        tr=np.arange(0, 5, dtype=np.int64),
        va=np.arange(5, 7, dtype=np.int64),
        te=np.arange(7, 8, dtype=np.int64),
        transforms=_IdentityTransforms(),
        physics_cfg={"enabled": False, "boundary_operator": {"enabled": False}},
        geom_ctx=None,
        deeponet_index={},
        deeponet_index_meta={},
        deeponet_poisson_index={},
        deeponet_poisson_meta={},
        deeponet_boundary_index={},
        deeponet_boundary_meta={},
        input_mode_effective="table_plus_structure",
        structure_adapter_mode_effective="auto",
        coord_feature_pack=coord_feature_pack,
        config_base_dir=tmp_path,
    )


@pytest.mark.parametrize("model_name", [
    "global_mlp", pytest.param("ffno", marks=pytest.mark.torch_runtime),
    pytest.param("deeponet_pod", marks=pytest.mark.torch_runtime),
    pytest.param("deeponet_plasma", marks=pytest.mark.torch_runtime),
])
def test_all_training_lanes_can_defer_test_without_prediction_or_metrics(tmp_path, monkeypatch, model_name):
    if model_name != "global_mlp":
        require_torch_runtime()
    ctx = _ctx(tmp_path, model_name)
    ctx.evaluate_test = False
    del ctx.cases[ctx.te[0]]["y"]  # Deferred training must not even read test targets.
    if model_name in {"global_mlp", "deeponet_pod"}:
        ctx.input_mode_effective = "table_only"
        ctx.structure_adapter_mode_effective = "none"
        options = {"basis": {"rank": 2}} if model_name == "deeponet_pod" else {"hidden": [4]}
        ctx.options = {"epochs": 1, "model_cfg": options, "selection": {"mode": "best_val_loss"}}
    elif model_name == "ffno":
        _grid_config(ctx, _FFNO)
    else:
        _deeponet_config(ctx)

    def forbidden(*args, **kwargs):
        pytest.fail("deferred test must not run prediction")

    for cls in (GlobalMLP, TorchField, DeepONetPlasmaOperatorTorch):
        monkeypatch.setattr(cls, "predict_fields", forbidden)
    result = run_model_train_predict(ctx)
    assert len(result.history) == 1 and np.isfinite(result.history[0]["val_loss"])
    assert result.pred_eval == result.true_eval == result.metrics == result.r2_scores == {}
    assert result.extra_artifacts["test_evaluation"]["status"] == "not_requested"
    assert result.extra_artifacts["test_evaluation"]["evaluated_case_count"] == 0
    assert result.extra_artifacts["test_evaluation"]["reason"]


def _attach_case_supervision_packs(
    ctx: TrainDispatchContext,
    *,
    include_distance: bool = True,
) -> None:
    ctx.case_ids = [f"case_{idx}" for idx in range(ctx.n_cases)]
    ctx.static_spatial_feature_pack = {
        "channels": ["x", "y", "distance_signed"],
        "data": ctx.coord_feature_pack["data"][:3],
    }
    channels = ["mask_plasma", "distance_any"] if include_distance else ["mask_plasma"]
    values = np.arange(1, ctx.n_cases + 1, dtype=np.float32)[:, None] * np.array([1, 0.125])[:len(channels)]
    ctx.case_structure_feature_pack = {
        "channels": channels,
        "case_ids": ctx.case_ids,
        "data": np.broadcast_to(values[:, :, None, None], (ctx.n_cases, len(channels), ctx.h, ctx.w)),
    }


def test_pod_rejects_active_unsupported_physics_before_training(tmp_path: Path):
    ctx = _ctx(tmp_path, "deeponet_pod")
    ctx.input_mode_effective = "table_only"
    ctx.physics_cfg = {"enabled": True, "terms": {"poisson": {"weight": 0.1}}}

    with pytest.raises(ValueError, match="train.physics.terms.*poisson.*unsupported for deeponet_pod"):
        run_model_train_predict(ctx)


@pytest.mark.parametrize("model_name", ["global_mlp", "fno"])
def test_array_loss_path_rejects_phi_dependent_boundary_prior_before_training(tmp_path, model_name):
    ctx = _ctx(tmp_path, model_name)
    ctx.physics_cfg = {
        "enabled": True, "terms": {"boundary_operator": {"weight": 1.0}},
        "boundary_operator": {"enabled": True, "mode": "operator_prior", "prior_coeffs": {"E_n": 0.8}},
    }
    with pytest.raises(ValueError, match="NumPy loss-gradient path.*phi-dependent"):
        run_model_train_predict(ctx)


def test_deeponet_runtime_rejects_an_unsupported_backend_before_construction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="models.deeponet_plasma.model_cfg.backend must be torch"):
        resolve_deeponet_runtime(_ctx(tmp_path, "deeponet_plasma"), {"model_cfg": {"backend": "numpy"}}, operator_mode="plain")


@pytest.mark.torch_runtime
def test_grid_warm_start_uses_config_location_and_records_loaded_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_torch_runtime()
    config_dir = tmp_path / "configuration"
    config_dir.mkdir()
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    ctx = _ctx(tmp_path, "ffno")
    ctx.config_base_dir = config_dir
    model_cfg = {"n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}}
    donor = build_model_from_name(
        model_name="ffno", input_dim=ctx.cond_scaled.shape[1], grid_shape=(ctx.h, ctx.w),
        model_cfg=model_cfg, output_keys=ctx.y_vars, out_channels=len(ctx.y_vars),
        unet_feature_channels=ctx.coord_feature_pack["channels"], seed=17,
    )
    state = donor.state_dict_numpy()
    initial = config_dir / "initial.npz"
    np.savez_compressed(initial, **state)
    ctx.options = {
        "epochs": 1, "model_cfg": model_cfg, "initial_weights_path": initial.name,
    }

    def keep_loaded_model(self, model, *args, **kwargs):
        for key, expected in state.items():
            np.testing.assert_array_equal(model.state_dict_numpy()[key], expected)
        return TrainOutput(history=[{"epoch": 0.0}], model=model)

    monkeypatch.setattr(Trainer, "run_unet", keep_loaded_model)
    monkeypatch.chdir(other_dir)
    result = run_model_train_predict(ctx)
    spatial = np.moveaxis(ctx.coord_feature_pack["data"], 0, -1)
    donor.set_static_spatial_features(spatial)
    expected = donor.predict_fields(ctx.cond_scaled[ctx.te])
    for key, values in expected.items():
        np.testing.assert_array_equal(result.pred_eval[key], values)
    assert result.extra_artifacts["initial_weights_path"] == str(initial.resolve())
    assert result.extra_artifacts["initial_weights_sha256"] == hashlib.sha256(initial.read_bytes()).hexdigest()


@pytest.mark.parametrize("term", ["poisson", "rho", "boundary", "boundary_operator"])
def test_case_varying_domain_rejects_fixed_domain_physics(tmp_path: Path, term: str) -> None:
    ctx = _ctx(tmp_path, "global_mlp")
    _attach_case_supervision_packs(ctx)
    ctx.case_structure_feature_pack["case_varying_domain"] = True
    ctx.physics_cfg = {"enabled": True, "terms": {term: {"weight": 0.1}}}

    with pytest.raises(ValueError, match=rf"train.physics.terms.*{term}.*case_varying_domain"):
        run_model_train_predict(ctx)


def test_case_varying_domain_rejects_hard_boundary_mode(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "global_mlp")
    _attach_case_supervision_packs(ctx)
    ctx.case_structure_feature_pack["case_varying_domain"] = True
    ctx.prediction_config["phi_mode"] = "hard_bc_embed"

    with pytest.raises(ValueError, match="hard_bc_embed.*case_varying_domain"):
        run_model_train_predict(ctx)


@pytest.mark.parametrize("use_boundary_loss", [False, True], ids=["hard-boundary-head", "boundary-loss"])
def test_fixed_compact_mask_requires_matching_reference_for_boundary_use(
    tmp_path: Path, use_boundary_loss: bool
) -> None:
    ctx = _ctx(tmp_path, "global_mlp")
    mask = np.ones((ctx.h, ctx.w), dtype=np.float32)
    mask[0, :] = 0
    ctx.geom_ctx = SimpleNamespace(mask_plasma=np.ones_like(mask))
    ctx.static_spatial_feature_pack = {"channels": ["mask_plasma"], "data": mask[None, ...]}
    if use_boundary_loss:
        ctx.physics_cfg = {"enabled": True, "terms": {"boundary": {"weight": 0.1}}}
        expected = r"train\.physics\.terms.*boundary"
    else:
        ctx.prediction_config["phi_mode"] = "hard_bc_embed"
        expected = "hard_bc_embed"

    with pytest.raises(ValueError, match=f"{expected}.*compact plasma mask differs"):
        run_model_train_predict(ctx)


def test_case_varying_domain_rejects_coupled_deeponet_even_without_physics_loss(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "deeponet_plasma")
    _attach_case_supervision_packs(ctx)
    ctx.case_structure_feature_pack["case_varying_domain"] = True

    with pytest.raises(ValueError, match="operator_mode=pde_coupled.*case_varying_domain"):
        run_model_train_predict(ctx)


def test_unet_rejects_non_allvars_family(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "unet")
    ctx.options = {"target_family": "field", "target_vars": ["temperature", "potential"]}
    with pytest.raises(ValueError, match="must be allvars"):
        run_model_train_predict(ctx)


def _grid_config(ctx, model_cfg):
    config = {
        "epochs": 1,
        "lr": 1e-3,
        "target_family": "allvars",
        "target_vars": list(ctx.y_vars),
        "selection": {"mode": "best_val_loss"},
        "input_features": {
            "mode": "geom_feature_pack",
            "features": ["x", "y", "mask_plasma", "distance_signed", "distance_any"],
            "distance_transform": {"mode": "raw"},
        },
        "model_cfg": model_cfg,
    }
    ctx.options = config
    return config


@pytest.mark.torch_runtime
@pytest.mark.parametrize(("name", "channels"), [
    ("unet", ["x", "y", "mask_plasma", "distance_signed", "distance_any", "normal_x", "normal_y", "boundary_band", "curvature_proxy"]),
    ("ffno", ["x", "y", "distance_signed", "part_sdf_union", "part_source_sum"]),
])
def test_dispatch_preserves_declared_part_features_and_order(tmp_path, name, channels):
    require_torch_runtime()
    ctx = _ctx(tmp_path, name)
    cfg = _grid_config(ctx, {})
    cfg["input_features"]["features"] = channels
    values = np.random.default_rng(23).normal(size=(len(channels), ctx.h, ctx.w)).astype(np.float32)
    if "part_source_sum" in channels:
        ctx.static_spatial_feature_pack = {"data": values[:3], "channels": channels[:3]}
        ctx.case_structure_feature_pack = {
            "data": np.repeat(values[None, 3:], ctx.n_cases, axis=0), "channels": channels[3:],
        }
    else:
        ctx.coord_feature_pack = {"data": values[::-1], "channels": channels[::-1]}
    out = run_model_train_predict(ctx)
    assert out.model.input_feature_channels == channels
    assert np.isfinite(out.history[0]["val_loss"])


@pytest.mark.torch_runtime
@pytest.mark.parametrize(("name", "options"), [
    ("unet", {"conv_cfg": {"base_channels": 4}, "output_heads": {"mode": "shared"}}),
    ("cno", {"cno_cfg": {"width": 16, "n_layers": 2, "dropout": 0.0, "kernel_size": 3}}),
    ("u_no", {"n_modes": 3, "uno_cfg": {"width": 16, "n_layers": 2, "dropout": 0.0}}),
])
def test_grid_dispatch_all_targets_and_explicit_weights(tmp_path, name, options):
    require_torch_runtime()
    ctx = _ctx(tmp_path, name)
    cfg = _grid_config(ctx, options)
    cfg["selection"]["weights"] = {key: 0.25 for key in ctx.y_vars}
    if name == "unet":
        del cfg["input_features"]  # Check the default feature pack.
    out = run_model_train_predict(ctx)
    assert out.model.model_type == name and out.model.backend == "torch"
    assert set(out.true_eval) == set(ctx.y_vars)
    assert np.isfinite(out.history[0]["val_loss"])
    if name == "unet":
        assert "mask_plasma" in out.model.input_feature_channels


_FFNO = {
    "n_modes": 3,
    "spectral_cfg": {
        "width": 8, "n_layers": 2, "dealias_ratio": 0.67, "taper_alpha": 4.0,
        "skip_filter": "match_spectral",
        "factorized_cfg": {"enabled": True, "mode": "separable_1d", "share_weights": False},
    },
}
_ATTENTION = {
    "base_channels": 8, "depth": 2, "upsample_mode": "bilinear", "nested_skip": True,
    "attention_cfg": {"enabled": True, "reduction": 2, "gate_activation": "sigmoid"},
}


@pytest.mark.torch_runtime
def test_grid_dispatch_assigns_uniform_weights_for_declared_targets(tmp_path):
    require_torch_runtime()
    ctx = _ctx(tmp_path, "unetpp", ["density", "temperature"])
    options = {"conv_cfg": _ATTENTION, "output_heads": {"mode": "shared"}}
    ctx.supervised_distance = ctx.coord_feature_pack["data"][3]
    _grid_config(ctx, options)["selection"] = {"mode": "best_val_spatial_objective", "warmup_epochs": 0}
    out = run_model_train_predict(ctx)
    assert set(out.true_eval) == set(ctx.y_vars)
    assert list(out.pred_eval) == ctx.y_vars
    for key in ctx.y_vars:
        assert out.history[0][f"selection_effective_weight_{key}"] == pytest.approx(0.5)


@pytest.mark.torch_runtime
def test_ffno_dispatch_preserves_target_subset_and_case_order(monkeypatch, tmp_path):
    require_torch_runtime()
    ctx = _ctx(tmp_path, "ffno", ["density", "temperature", "potential"])
    ctx.tr = ctx.tr[::-1]
    _grid_config(ctx, _FFNO)["target_vars"] = ["temperature", "density"]

    train = Trainer.run_unet

    def check_selected_targets(self, model, cond_train, y_train, cond_val, y_val, **kwargs):
        assert kwargs["selection_cfg"]["weights"] == {"density": 0.5, "temperature": 0.5}
        np.testing.assert_array_equal(cond_train, ctx.cond_scaled[ctx.tr])
        for indices, actual in [(ctx.tr, y_train), (ctx.va, y_val)]:
            expected = [[ctx.cases[i]["y"][key] for key in ("temperature", "density")] for i in indices]
            np.testing.assert_array_equal(actual, expected)
        return train(self, model, cond_train, y_train, cond_val, y_val, **kwargs)

    monkeypatch.setattr(Trainer, "run_unet", check_selected_targets)
    out = run_model_train_predict(ctx)
    assert set(out.true_eval) == {"density", "temperature"}
    assert list(out.pred_eval) == ["temperature", "density"]


@pytest.mark.torch_runtime
def test_unetpp_attn_dispatch_uses_target_groups(tmp_path):
    require_torch_runtime()
    ctx = _ctx(tmp_path, "unetpp", ["density", "temperature"])
    ctx.physics_cfg["target_role_schema"] = {
        "targets": [{"id": key, "field_family": key} for key in ctx.y_vars],
    }
    _grid_config(ctx, {"conv_cfg": _ATTENTION, "output_heads": {"mode": "role_grouped"}})
    out = run_model_train_predict(ctx)
    assert set(out.true_eval) == set(ctx.y_vars)
    assert out.model.output_heads_mode == "role_grouped"
    assert list(out.model.target_groups) == ctx.y_vars


@pytest.mark.torch_runtime
def test_coord_mlp_siren_dispatch_with_fitted_scaler(tmp_path):
    require_torch_runtime()
    ctx = _ctx(tmp_path, "coord_mlp_siren", ["density", "temperature"])
    ctx.coord_feature_scaler = {
        "contract_version": 3, "enabled": True, "mode": "zscore",
        "input_space": "post_distance_transform", "distance_transform_effective": {"mode": "raw"},
        "channels": {name: {"type": "none"} for name in ctx.coord_feature_pack["channels"]},
    }
    cfg = _grid_config(ctx, {
        "cond_hidden": [16, 16], "latent_dim": 12, "decoder_hidden": [24, 24],
        "embedding": {"type": "none"},
        "siren": {
            "enabled": True, "fusion": "split_add", "w0_initial": 10.0, "w0_hidden": 1.0,
            "fusion_cfg": {"cond_gain_init": 0.7, "point_gain_init": 1.3, "branch_norm": True},
        },
    })
    from plasma_surrogate.train.execution import _family_defaults
    del cfg["selection"]
    ctx.options = _family_defaults(cfg, ctx.model_name)
    out = run_model_train_predict(ctx)
    assert set(out.true_eval) == set(ctx.y_vars)
    assert out.model.model_type == "coord_mlp_siren"
    assert out.history[0]["selection_mode_effective"] == "best_val_loss"


@pytest.mark.torch_runtime
def test_geom_deeponet_siren_dispatch_with_descriptor(tmp_path):
    require_torch_runtime()
    ctx = _ctx(tmp_path, "geom_deeponet_siren")
    ctx.structure_descriptor_profile_effective = "struct_desc_v1"
    ctx.structure_descriptor_pack = {
        "vector": np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        "feature_names": np.asarray(["d0", "d1", "d2", "d3"]),
    }
    _grid_config(ctx, {"geom_deeponet_siren_cfg": {
        "latent_dim": 12, "trunk_hidden": 16, "trunk_layers": 2,
        "branch_hidden": 24, "branch_layers": 2, "dropout": 0.0, "trunk_w0": 20.0,
    }})
    out = run_model_train_predict(ctx)
    assert set(out.true_eval) == set(ctx.y_vars)
    assert out.extra_artifacts[GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY] == 4
    assert out.extra_artifacts[GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY] == "struct_desc_v1"


def test_geom_deeponet_siren_contract_preserves_case_descriptor_rows() -> None:
    vectors = np.arange(24, dtype=np.float32).reshape(6, 4)
    case_ids = np.asarray([f"case_{idx}" for idx in range(6)])
    resolved, meta = resolve_geom_deeponet_siren_descriptor_contract(
        input_mode="table_plus_structure",
        adapter_mode="hybrid_pack_descriptor",
        descriptor_profile="struct_desc_v2",
        descriptor_pack={
            "vectors": vectors,
            "case_ids": case_ids,
            "feature_names": np.asarray(["d0", "d1", "d2", "d3"]),
        },
    )

    np.testing.assert_array_equal(resolved, vectors)
    assert meta["descriptor_scope_effective"] == "case_specific"
    assert meta[GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY] == 4



def _deeponet_config(ctx, branch_mode="cond_only"):
    config = _grid_config(ctx, {"branch_mode": branch_mode, "trunk_input_mode": "geom_feature_pack"})
    config["operator_mode"] = "plain"
    config["strict_mainline"] = True


def test_deeponet_requires_cond_only_branch_mode(tmp_path):
    ctx = _ctx(tmp_path, "deeponet_plasma")
    _deeponet_config(ctx, "moments")
    with pytest.raises(ValueError, match="branch_mode must be one of"):
        run_model_train_predict(ctx)


@pytest.mark.torch_runtime
@pytest.mark.parametrize("targets", [None, ["temperature", "density"]])
def test_deeponet_dispatch_passes_matching_case_features_to_train_val_and_test(monkeypatch, tmp_path, targets):
    require_torch_runtime()
    ctx = _ctx(tmp_path, "deeponet_plasma")
    _attach_case_supervision_packs(ctx)
    _deeponet_config(ctx)
    if targets:
        ctx.options.update(strict_mainline=False, target_vars=targets)
        for case in ctx.cases:
            del case["y"]["potential"]  # Targets outside this head are not used.
    seen = []
    predict = DeepONetPlasmaOperatorTorch.predict_fields_torch

    def predict_aligned(self, cond, *, spatial_features, **kwargs):
        # The mask channel is deliberately encoded with the original row number.
        rows = spatial_features[:, 0, 0, 2].astype(int) - 1
        np.testing.assert_array_equal(cond.detach().cpu().numpy(), ctx.cond_scaled[rows])
        seen.extend(rows)
        return predict(self, cond, spatial_features=spatial_features, **kwargs)

    monkeypatch.setattr(DeepONetPlasmaOperatorTorch, "predict_fields_torch", predict_aligned)
    out = run_model_train_predict(ctx)
    assert set(seen) == set(range(ctx.n_cases))
    assert list(out.true_eval) == list(out.pred_eval) == (targets or ctx.y_vars)
    for name, truth in out.true_eval.items():
        np.testing.assert_array_equal(truth[0, 0], ctx.cases[ctx.te[0]]["y"][name])
    assert out.extra_artifacts["case_spatial_pack_storage"] == "compact_case_spatial_pack"


@pytest.mark.parametrize(("name", "options"), [
    ("global_mlp", {"hidden": [4]}),
    pytest.param("global_resmlp", {"width": 8, "blocks": 2, "residual_scale": 0.5}, marks=pytest.mark.torch_runtime),
    pytest.param("global_densemlp", {"width": 8, "blocks": 2, "growth_rate": 4}, marks=pytest.mark.torch_runtime),
])
def test_global_model_and_loss_protocol_are_used_for_one_epoch(tmp_path, name, options):
    if name != "global_mlp":
        require_torch_runtime()
    ctx = _ctx(tmp_path, name, ["electron_density", "plasma_potential"])
    ctx.input_mode_effective = "table_only"
    ctx.structure_adapter_mode_effective = "none"
    ctx.options = {"epochs": 1, "model_cfg": options, "selection": {"mode": "best_val_loss"}}
    ctx.physics_cfg["target_role_schema"] = {"targets": [
        {"id": "electron_density", "role": "density_electron", "positive": True, "field_family": "density"},
        {"id": "plasma_potential", "role": "potential", "positive": False, "field_family": "electrostatic"},
    ]}
    ctx.run_cfg["train"]["loss"] = {"protocol": "plasma_surrogate_v3"}
    ctx.supervised_mask = np.ones((ctx.h, ctx.w), dtype=np.float32)
    ctx.supervised_distance = ctx.coord_feature_pack["data"][3]
    out = run_model_train_predict(ctx)
    assert out.model.model_type == name
    if "width" in options:
        assert out.model.width == options["width"]
    assert np.isfinite(out.history[0]["val_loss"])
    artifacts = out.extra_artifacts
    assert artifacts["input_mode_effective"] == "table_only"
    assert artifacts["structure_adapter_mode_effective"] == "none"
    assert artifacts["loss_protocol_effective"] == "plasma_surrogate_v3"
    supervised = json.loads(artifacts["loss_protocol_effective_config"])["supervised"]
    assert supervised["type"] == "huber" and supervised["mask"] == "plasma_only"
    assert supervised["spatial"]["boundary_weight"] == 0.25


def _table_supervision(ctx, *, include_distance=True):
    ctx.input_mode_effective = "table_only"
    ctx.structure_adapter_mode_effective = "none"
    _attach_case_supervision_packs(ctx, include_distance=include_distance)
    ctx.run_cfg["train"]["loss"] = {"supervised": {"type": "mse", "mask": "plasma_only"}}
    ctx.options = {
        "epochs": 1,
        "selection": {"mode": "best_val_spatial_objective", "warmup_epochs": 0, "spatial": {"boundary_weight": 0.25}},
    }


@pytest.mark.parametrize("name", ["global_mlp", pytest.param("deeponet_pod", marks=pytest.mark.torch_runtime)])
def test_table_model_receives_case_supervision_but_no_spatial_input(tmp_path, monkeypatch, name):
    ctx = _ctx(tmp_path, name, ["density", "phi"])
    _table_supervision(ctx)
    if name == "deeponet_pod":
        require_torch_runtime()
        ctx.options["model_cfg"] = {"basis": {"rank": 2}}
        method = "run_unet"
    else:
        ctx.case_structure_feature_pack["case_varying_domain"] = True
        ctx.options["model_cfg"] = {"hidden": [4]}
        method = "run_global"
    ctx.tr = ctx.tr[::-1]
    train = getattr(Trainer, method)

    def train_aligned(self, *args, **kwargs):
        for split, rows in (("train", ctx.tr), ("val", ctx.va)):
            assert kwargs.get(f"spatial_{split}") is None
            source = kwargs[f"supervision_{split}"]
            raw = source.raw_batch(np.arange(len(rows)), ["mask_plasma", "distance_any"])
            np.testing.assert_array_equal(raw[:, 0, 0], (rows[:, None] + 1) * [1, 0.125])
        return train(self, *args, **kwargs)

    monkeypatch.setattr(Trainer, method, train_aligned)
    out = run_model_train_predict(ctx)
    assert out.extra_artifacts["case_supervision_pack_used"] is True
    assert out.extra_artifacts["case_supervision_channels"] == ["mask_plasma", "distance_any"]
    assert np.isfinite(out.history[0]["val_loss"])


def test_dispatch_fails_closed_when_case_geometry_misses_required_raw_channel(monkeypatch, tmp_path):
    ctx = _ctx(tmp_path, "global_mlp", ["phi"])
    _table_supervision(ctx, include_distance=False)
    monkeypatch.setattr(Trainer, "run_global", lambda *a, **kw: pytest.fail("incomplete geometry must fail before training"))
    with pytest.raises(ValueError, match="missing raw supervision channels"):
        run_model_train_predict(ctx)
