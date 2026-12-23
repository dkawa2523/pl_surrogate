from __future__ import annotations

import hashlib

import numpy as np
import pytest

from plasma_surrogate.pipeline.runtime_context import read_data, prepare_data
from plasma_surrogate.benchmark.saved_evaluation import evaluate_fitted_checkpoint
from plasma_surrogate.benchmark.tuning_selection import build_validation_comparison_conditions
from plasma_surrogate.eval.held_out import evaluate_test_predictions
from plasma_surrogate.infer.engine import Predictor
from plasma_surrogate.train.execution import train_split
from tests._config_presets import (
    default_target_transforms_four_field_example,
    runtime_table_only,
    runtime_table_plus_structure,
)
from tests._runtime_requirements import require_torch_runtime


pytestmark = pytest.mark.torch_runtime


@pytest.mark.parametrize("coupled", [False, True], ids=["pod", "poisson_coupled"])
def test_saved_final_evaluation_restores_pod_and_coupled_lanes_without_refitting(tmp_path, monkeypatch, coupled):
    require_torch_runtime()
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    model_name = "deeponet_plasma" if coupled else "deeponet_pod"
    channels = ["x", "y", "mask_plasma", "distance_signed", "distance_any"]
    selected = {
        "epochs": 2, "lr": 0.001, "selection": {"mode": "best_val_loss"},
        "model_cfg": {"hidden_dim": 8, "latent_dim": 4},
    }
    if coupled:
        selected.update(
            operator_mode="pde_coupled",
            input_features={"mode": "geom_feature_pack", "features": channels, "distance_transform": {"mode": "raw"}},
        )
        selected["model_cfg"].update(sensor_embed_dim=4, poisson_head={"hidden_dim": 8, "latent_dim": 4, "sensor_embed_dim": 4})
    else:
        selected["model_cfg"] = {"hidden": [8], "basis": {"rank": 2}, "coeff_loss_weight": 0.1}
    cfg = {
        "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "cond_dim": 3, "seed": 9},
        "runtime": runtime_table_plus_structure(adapter_mode="auto") if coupled else runtime_table_only(),
        "split": {"seed": 1, "ratios": [0.6, 0.2, 0.2]},
        "eval_protocol": {"mode": "single"},
        "preprocessing": {
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
            "coord_features": {"enabled": coupled, **({"channels_from_profile": "geom_v1_mainline"} if coupled else {})},
        },
        "models": {model_name: {**selected, "phi_mode": "deeponet_poisson" if coupled else "direct"}},
        "train": {"loss": {"supervised": {"type": "mse", "mask": "plasma_only"}}},
        "run_dir": str(tmp_path / "run"),
    }
    cfg["preprocessing"]["split"] = cfg.pop("split")
    context = read_data(cfg)
    prepare_data(context)
    directory = context.bundle.run_dir / "models" / model_name
    fitted = train_split(
        bundle=context.bundle, dataset=context.dataset, run_cfg=cfg, model_name=model_name,
        model_dir=directory, split_name="random", geom_ctx=context.geom_provider.get(), seed=7,
        evaluate_test=False,
    )
    assert fitted.pred_eval == fitted.true_eval == {}
    assert not (directory / "eval" / "test_predictions.npz").exists()
    descriptor = build_validation_comparison_conditions(
        context=context, checkpoint_meta=fitted.checkpoint_meta, history=fitted.history,
        split_name="random", model=fitted.model,
    )
    assert descriptor["targets"] == context.bundle.schemas["output_layout"]["vars"]
    assert "rho_eff" not in descriptor["targets"]
    checkpoint = directory / "checkpoints"
    original_bytes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in checkpoint.iterdir() if path.is_file()}
    original_state = fitted.model.state_dict_numpy()
    if coupled:
        assert fitted.model.poisson_head is not None
    else:
        assert descriptor["auxiliary"]["coefficient_loss_weight"] == 0.1
    result = evaluate_fitted_checkpoint(
        context=context, model_dir=directory, split_name="random", checkpoint_meta=fitted.checkpoint_meta,
        history=fitted.history, extra_artifacts=fitted.extra_artifacts,
        run_cfg=cfg, metric_region="plasma_only", potential_key="phi",
    )
    assert {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in checkpoint.iterdir() if path.is_file()} == original_bytes
    assert result.checkpoint_meta["test_evaluation"]["status"] == "not_requested"
    assert result.extra_artifacts["test_evaluation"]["status"] == "completed"
    assert result.extra_artifacts["test_evaluation"]["retrained"] is False
    restored_state = result.model.state_dict_numpy()
    assert set(restored_state) == set(original_state)
    for name in original_state:
        np.testing.assert_array_equal(restored_state[name], original_state[name])
    if coupled:
        assert result.model.poisson_head is not None
        assert any(name.startswith("torch::poisson_head.net.") for name in restored_state)
    # Use the supported standalone prediction entry separately from the final
    # evaluation adapter. Its target values, order and physical inverse must agree.
    engine = Predictor.load(
        context.bundle.run_dir, checkpoint_dir=checkpoint,
        output_dir=tmp_path / "separate_inference", inference={"qoi": {"enabled": False}, "derived_fields": []},
    )
    split = context.bundle.split("random")
    indexed = {case["case_id"]: case for case in context.dataset.cases}
    assert list(result.test_case_ids) == split["test"]
    with np.load(result.held_out_path) as archive:
        assert archive["targets"].tolist() == descriptor["targets"]
        assert archive["case_ids"].tolist() == split["test"]
        for case_index, case_id in enumerate(split["test"]):
            case = indexed[case_id]
            single = engine.predict(cond=case["cond"], geom={"geom_id": "default"},
                                       axis={"mode": "steady", "value": float(case["axis"])}, save_outputs=False)
            for target_index, name in enumerate(descriptor["targets"]):
                np.testing.assert_allclose(archive[f"pred_{target_index}"][case_index], single.fields_phys[name], rtol=1e-6)
                np.testing.assert_array_equal(archive[f"true_{target_index}"][case_index, 0], case["y"][name])
                assert np.all(np.isfinite(archive[f"pred_{target_index}"]))
    metrics = evaluate_test_predictions(
        result.held_out_path, checkpoint_meta=result.checkpoint_meta, case_ids=split["test"],
        targets=descriptor["targets"], spatial_shape=context.dataset.shape,
    )
    assert metrics["n_cases"] == len(split["test"])
    assert metrics["metric_region"] == "plasma_only"
    assert metrics["targets"] == descriptor["targets"]
