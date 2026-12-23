from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from plasma_surrogate.pipeline.runtime_context import read_data, prepare_data
from plasma_surrogate.benchmark.tuning_selection import (
    assert_validation_comparison_conditions,
    build_validation_comparison_conditions,
    require_validation_objective,
    validation_selection_from_history,
)
from plasma_surrogate.train.execution import train_split
from tests._config_presets import default_target_transforms_four_field_example, runtime_table_only


@pytest.fixture(scope="module")
def fitted_lanes(tmp_path_factory):
    root = tmp_path_factory.mktemp("validation_comparison")
    cfg = {
        "dataset": {"type": "synthetic", "n_cases": 12, "height": 8, "width": 8, "cond_dim": 3, "seed": 4},
        "runtime": runtime_table_only(),
        "split": {"seed": 2, "ratios": [0.6, 0.2, 0.2]},
        "eval_protocol": {"mode": "single", "primary_split": "interp"},
        "preprocessing": {"scalers": {"target_transforms": default_target_transforms_four_field_example()}},
        "train": {
            "loss": {"supervised": {"type": "mse", "mask": "none"}},
            "global_mlp": {"epochs": 3, "lr": 0.001, "model_cfg": {"hidden": [8], "dropout": 0.0},
                           "selection": {"mode": "best_val_loss"}},
        },
    }
    cfg["run_dir"] = str(root / "pre")
    cfg["preprocessing"]["split"] = cfg.pop("split")
    cfg["models"] = {"global_mlp": cfg["train"].pop("global_mlp")}
    context = read_data(cfg)
    prepare_data(context)
    outputs = {}
    for name, selection in {
        "loss": {"mode": "best_val_loss"},
        "spatial": {"mode": "best_val_spatial_objective", "warmup_epochs": 0, "eval_every_n_epochs": 1,
                    "spatial": {"boundary_weight": 0.0}},
    }.items():
        run_cfg = copy.deepcopy(cfg)
        run_cfg["models"]["global_mlp"]["selection"] = selection
        outputs[name] = train_split(
            bundle=context.bundle, dataset=context.dataset, run_cfg=run_cfg, model_name="global_mlp",
            model_dir=root / name, split_name="random", geom_ctx=context.geom_provider.get(), seed=7,
            evaluate_test=False,
        )
    return context, outputs


def conditions(context, output, *, meta=None, history=None, model=None):
    return build_validation_comparison_conditions(
        context=context, checkpoint_meta=meta or output.checkpoint_meta, history=history or output.history,
        split_name="random", model=output.model if model is None else model,
    )


def test_real_fits_with_different_validation_scales_are_rejected(fitted_lanes):
    context, outputs = fitted_lanes
    # Both actual fits pass the former finite-value/direction check. They are
    # nevertheless different numerical objectives and cannot share a ranking.
    for output in outputs.values():
        assert require_validation_objective(validation_selection_from_history(output.history))[1] == "min"
    with pytest.raises(ValueError, match="conditions differ at metric"):
        assert_validation_comparison_conditions(conditions(context, outputs["loss"]), conditions(context, outputs["spatial"]))


@pytest.mark.parametrize("setting,value", [
    ("spatial", {"gradient_weight": 0.7, "boundary_weight": 0.0}),
    ("case_aggregation", {"p90_weight": 0.9}),
])
def test_spatial_or_case_aggregation_changes_are_rejected(fitted_lanes, setting, value):
    context, outputs = fitted_lanes
    output = outputs["spatial"]
    meta = copy.deepcopy(output.checkpoint_meta)
    meta["resolved_train_config"]["selection"][setting] = value
    with pytest.raises(ValueError, match="spatial_selection"):
        assert_validation_comparison_conditions(conditions(context, output), conditions(context, output, meta=meta))


def test_actual_effective_weights_and_version_are_compared(fitted_lanes):
    context, outputs = fitted_lanes
    output = outputs["spatial"]
    for key, value in (("selection_effective_weight_ne", 0.99), ("selection_objective_version", "other_version")):
        history = copy.deepcopy(output.history)
        for row in history:
            row[key] = value
        with pytest.raises(ValueError, match="effective_target_weights|objective_version"):
            assert_validation_comparison_conditions(conditions(context, output), conditions(context, output, history=history))


def test_model_features_optimizer_and_unused_loss_settings_can_differ(fitted_lanes):
    context, outputs = fitted_lanes
    output = outputs["spatial"]
    meta = copy.deepcopy(output.checkpoint_meta)
    meta.update(model_type="another_model", preprocessing_hash="different_feature_preprocessing")
    meta["resolved_train_config"].update(lr=1e-5, model_cfg={"width": 123}, input_features={"features": ["conductivity"]})
    # Raw target-weight scaling is irrelevant when the measured effective
    # weights are unchanged. The loss is not this spatial selection objective.
    meta["resolved_train_config"]["selection"]["weights"] = {name: 10.0 for name in meta["output_keys"]}
    meta["loss_protocol_effective_config"] = json.dumps({"supervised": {"type": "huber", "mask": "none", "huber_delta": 9.0}})
    other = copy.deepcopy(context)
    other.bundle.cfg["train"]["physics"] = {"enabled": False, "symbols": {"potential": "phi"}}
    other.bundle.transforms["random"]["cond_scaler"]["mean"] = [100.0, 200.0, 300.0]
    assert_validation_comparison_conditions(conditions(context, output), conditions(other, output, meta=meta))


def test_auxiliary_model_outputs_are_not_supervised_comparison_targets(fitted_lanes):
    context, outputs = fitted_lanes
    output = outputs["spatial"]
    meta = copy.deepcopy(output.checkpoint_meta)
    meta["output_keys"].append("rho_eff")
    assert_validation_comparison_conditions(conditions(context, output), conditions(context, output, meta=meta))


@pytest.mark.parametrize("change", ["truth", "units", "scaler", "transform", "grid"])
def test_target_space_and_validation_data_changes_are_rejected(fitted_lanes, change):
    context, outputs = fitted_lanes
    output = outputs["spatial"]
    other = copy.deepcopy(context)
    if change == "truth":
        for case in other.dataset.cases:
            if case["case_id"] in other.bundle.split("random")["val"]:
                case["y"]["ne"] += 1.0
    elif change == "units":
        next(t for t in other.bundle.task_spec.targets if t["id"] == "ne")["units"] = "different_unit"
    elif change == "grid":
        other.bundle.task_spec.grid_spec.coord_grid_hash = "different_coordinates"
    elif change == "transform":
        other.bundle.transforms["random"]["cond_scaler"]["target_transforms"]["ne"]["value_transform"] = "log10"
    else:
        scaler = other.bundle.transforms["random"]["y_scalers"]["ne"]
        scaler["std"] = (2.0 * np.asarray(scaler["std"])).tolist()
    with pytest.raises(ValueError, match="conditions differ"):
        assert_validation_comparison_conditions(conditions(context, output), conditions(other, output))


def test_masked_outside_values_do_not_change_comparison_but_domain_does(fitted_lanes):
    context, outputs = fitted_lanes
    output = outputs["spatial"]
    meta = copy.deepcopy(output.checkpoint_meta)
    meta["loss_protocol_effective_config"] = json.dumps({"supervised": {"mask": "plasma_only"}})
    baseline = conditions(context, output, meta=meta)
    other = copy.deepcopy(context)
    mask = context.geom_provider.get().mask_plasma > 0.5
    for case in other.dataset.cases:
        for field in case["y"].values():
            field[~mask] = np.nan
    assert_validation_comparison_conditions(baseline, conditions(other, output, meta=meta))
    other.geom_provider.get().mask_plasma[~mask] = 1.0
    # Static raw packs own the same domain on this route.
    pack = other.bundle.schemas["static_spatial_feature_pack"]
    if pack and "mask_plasma" in pack["channels"]:
        pack["data"][..., list(pack["channels"]).index("mask_plasma")] = 1.0
    with pytest.raises(ValueError, match="active_region|validation_truth"):
        assert_validation_comparison_conditions(baseline, conditions(other, output, meta=meta))


def test_val_loss_compares_supervised_loss_and_ignores_unused_selection_spatial_settings(fitted_lanes):
    context, outputs = fitted_lanes
    output = outputs["loss"]
    meta = copy.deepcopy(output.checkpoint_meta)
    meta["resolved_train_config"]["selection"].update(weights={"ne": 10.0}, spatial={"boundary_weight": 0.0})
    assert_validation_comparison_conditions(conditions(context, output), conditions(context, output, meta=meta))
    meta["loss_protocol_effective_config"] = json.dumps({"supervised": {"type": "huber", "mask": "none"}})
    with pytest.raises(ValueError, match="loss_protocol"):
        assert_validation_comparison_conditions(conditions(context, output), conditions(context, output, meta=meta))


def test_val_loss_compares_effective_physics_scale_at_selected_epoch(fitted_lanes):
    context, outputs = fitted_lanes
    output = outputs["loss"]
    left = copy.deepcopy(context)
    left.bundle.cfg["train"]["physics"] = {"enabled": True, "terms": {"poisson": {"weight": 0.1}}}
    right = copy.deepcopy(left)
    right.bundle.cfg["train"]["curriculum"] = {"physics_lambda_ramp": {"scale_from": 0.5, "scale_to": 0.5}}
    with pytest.raises(ValueError, match="physics.weights.poisson"):
        assert_validation_comparison_conditions(conditions(left, output), conditions(right, output))


class CoefficientModel:
    def __init__(self, weight=0.1, basis=1.0):
        self.weight = weight
        self.basis = basis

    def _resolve_coeff_loss_weight(self, loss_cfg):
        return self.weight

    def basis_bundle_numpy(self):
        return SimpleNamespace(basis_by_var={"ne": np.full((1, 8, 8), self.basis)},
                               mean_by_var={"ne": np.zeros((8, 8))}, coeff_std_by_var={"ne": np.ones(1)})


@pytest.mark.parametrize("other_model", [CoefficientModel(weight=0.2), CoefficientModel(basis=2.0)])
def test_val_loss_compares_active_coefficient_loss_but_spatial_selection_does_not(fitted_lanes, other_model):
    context, outputs = fitted_lanes
    with pytest.raises(ValueError, match="auxiliary"):
        assert_validation_comparison_conditions(conditions(context, outputs["loss"], model=CoefficientModel()),
                                                conditions(context, outputs["loss"], model=other_model))
    assert_validation_comparison_conditions(conditions(context, outputs["spatial"], model=CoefficientModel()),
                                            conditions(context, outputs["spatial"], model=other_model))


def test_zero_coefficient_loss_does_not_restrict_architecture_or_basis(fitted_lanes):
    context, outputs = fitted_lanes
    output = outputs["loss"]
    assert_validation_comparison_conditions(conditions(context, output), conditions(context, output, model=CoefficientModel(weight=0.0)))


@pytest.mark.torch_runtime
@pytest.mark.parametrize("model_kind", ["pod", "coord_pod"])
def test_actual_pod_owners_supply_the_compared_coefficient_space(fitted_lanes, monkeypatch, model_kind):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from plasma_surrogate.models.deeponet.pod_deeponet_torch import PODDeepONetTorch, fit_pod_basis_from_targets
    from plasma_surrogate.models.mlp.coord_mlp_pod_residual import CoordMLPPODResidual

    context, outputs = fitted_lanes
    output = outputs["loss"]
    targets = output.checkpoint_meta["output_keys"]
    indexed = {case["case_id"]: case for case in context.dataset.cases}
    fields = [[indexed[cid]["y"][name] for name in targets] for cid in context.bundle.split("random")["train"]]
    scaled = context.bundle.transform_bundle("random").transform_fields(np.asarray(fields))
    basis = fit_pod_basis_from_targets(scaled, output_keys=targets, requested_rank=2, center=True, per_var=True)
    common = dict(input_dim=3, grid_shape=(8, 8), out_channels=len(targets), output_keys=targets, pod_basis_bundle=basis, seed=7)
    if model_kind == "pod":
        model = PODDeepONetTorch(**common, model_cfg={"hidden": [4], "coeff_loss_weight": 0.1})
    else:
        model = CoordMLPPODResidual(**common, model_cfg={"cond_hidden": [4], "latent_dim": 4,
                                                       "residual_hidden": [4], "coeff_loss_weight": 0.1})
    baseline = conditions(context, output, model=model)
    assert baseline["auxiliary"]["coefficient_loss_weight"] == 0.1
    assert set(baseline["auxiliary"]["basis"]) == set(targets)
    with torch.no_grad():
        model._coeff_std_tensor(targets[0]).mul_(2.0)
    with pytest.raises(ValueError, match="auxiliary.coefficient_std"):
        assert_validation_comparison_conditions(baseline, conditions(context, output, model=model))


def test_coupled_validation_sum_requires_the_same_effective_batching(fitted_lanes):
    from plasma_surrogate.train.loss_composer import compose_supervised_numpy

    context, outputs = fitted_lanes
    output = outputs["loss"]
    meta = copy.deepcopy(output.checkpoint_meta)
    meta["model_type"] = "deeponet_plasma"
    meta["loss_protocol_effective_config"] = json.dumps({"supervised": {"normalization": "none"}})
    reference = conditions(context, output, meta=meta)
    meta["resolved_train_config"]["batch_size_cases"] = 1
    with pytest.raises(ValueError, match="validation_batches"):
        assert_validation_comparison_conditions(reference, conditions(context, output, meta=meta))
    # This is a real difference in the composed objective, even with identical
    # predictions: the coupled lane case-averages its batch-wise sums.
    pred = np.zeros((2, 2, 2), dtype=np.float32)
    truth = np.ones_like(pred)
    loss_cfg = {"supervised": {"normalization": "none"}}
    whole = compose_supervised_numpy({"f": pred}, {"f": truth}, y_order=["f"], loss_cfg=loss_cfg)[0]
    singles = [compose_supervised_numpy({"f": pred[i:i + 1]}, {"f": truth[i:i + 1]}, y_order=["f"], loss_cfg=loss_cfg)[0]
               for i in range(2)]
    assert whole == 4.0 and np.mean(singles) == 2.0
    meta["loss_protocol_effective_config"] = json.dumps({"supervised": {"normalization": "sample_mean"}})
    same = copy.deepcopy(meta)
    same["resolved_train_config"]["batch_size_cases"] = 0
    assert_validation_comparison_conditions(conditions(context, output, meta=meta), conditions(context, output, meta=same))


@pytest.mark.parametrize("key", ["target_scaler_scale", "physics_weight", "effective_target_weight"])
def test_small_numeric_definition_changes_are_not_hidden_by_absolute_tolerance(key):
    with pytest.raises(ValueError, match=key):
        assert_validation_comparison_conditions({key: 1e-20}, {key: 2e-20})
    assert_validation_comparison_conditions({key: 1}, {key: 1.0})
