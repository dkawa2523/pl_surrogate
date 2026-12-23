from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.cli.main import main
from tests._config_presets import (
    default_target_transforms_four_field_example,
    runtime_table_only,
    runtime_table_plus_structure,
)


@pytest.mark.parametrize("model_name", ["global_mlp", pytest.param("ffno", marks=pytest.mark.torch_runtime)])
def test_standalone_and_benchmark_share_fitted_inputs_and_physical_predictions(tmp_path: Path, model_name: str) -> None:
    from tests._runtime_requirements import require_torch_runtime

    if model_name == "ffno":
        require_torch_runtime()
    structure = model_name == "ffno"
    channels = ["x", "y", "mask_plasma", "distance_signed", "distance_any"]
    preprocessing = {"scalers": {"target_transforms": default_target_transforms_four_field_example()}}
    if structure:
        preprocessing["coord_features"] = {"enabled": True, "channels_from_profile": "geom_v1_mainline"}
    split = {"seed": 11, "ratios": [0.6, 0.2, 0.2]}
    selected = {
        "epochs": 2, "lr": 0.01,
        "model_cfg": {"backend": "torch", "n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}},
        "input_features": {"mode": "geom_feature_pack", "features": channels},
        "selection": {"mode": "best_val_loss"},
    } if structure else {"epochs": 2, "lr": 0.01}
    common = {
        "runtime": runtime_table_plus_structure() if structure else runtime_table_only(),
        "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "cond_dim": 3, "seed": 9},
        "preprocessing": {**preprocessing, "split": split},
        "models": {model_name: selected}, "seed": 7, "train": {"unet_like": {"batch_size_cases": 2}},
    }
    standalone, benchmark = tmp_path / "standalone", tmp_path / "benchmark"
    for directory, options in [
        (standalone, {}),
        (benchmark, {"eval_protocol": {"mode": "single"}, "eval": {
            "mask_metrics": "plasma_only", "save_test_predictions": True, "primary_metric": "test_rmse_ne_plasma",
        }}),
    ]:
        path = directory.with_suffix(".yaml")
        path.write_text(yaml.safe_dump({**common, **options, "run_dir": str(directory)}), encoding="utf-8")
        assert main(["fit", "--config", str(path)]) == 0
    with np.load(standalone / "eval/test_predictions.npz") as single, np.load(
        benchmark / "models" / model_name / "eval/test_predictions.npz"
    ) as compared:
        for key in ("case_ids", "targets", "mask_plasma", *(f"{kind}_{i}" for kind in ("true", "pred") for i in range(4))):
            np.testing.assert_array_equal(single[key], compared[key])
    for relative in (Path("checkpoints/meta.json"), Path("models") / model_name / "checkpoints/meta.json"):
        root = standalone if relative.parts[0] == "checkpoints" else benchmark
        metadata = json.loads((root / relative).read_text(encoding="utf-8"))
        assert metadata["effective_seed"] == 7
        assert metadata["scaler_fit_split"] == "random"


@pytest.mark.parametrize("model_name", ["global_mlp", pytest.param("ffno", marks=pytest.mark.torch_runtime)])
def test_validation_only_training_saves_same_selected_weights_without_test_work(tmp_path, monkeypatch, model_name):
    from plasma_surrogate.pipeline.runtime_context import read_data, prepare_data
    from plasma_surrogate.train.execution import train_split
    from plasma_surrogate.train import execution
    from plasma_surrogate.models.mlp.global_mlp import GlobalMLP
    from plasma_surrogate.models.fno.factorized_fno import FFNOBaseline
    from tests._runtime_requirements import require_torch_runtime

    if model_name == "ffno":
        require_torch_runtime()
        import torch

        # Compare learning/save-restore behavior at float32 precision. cuDNN
        # TF32 may choose different convolution kernels for batch sizes 1/2;
        # that approximation is independent of deferred target assembly.
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    structure = model_name == "ffno"
    prep = {"scalers": {"target_transforms": default_target_transforms_four_field_example()}}
    if structure:
        prep["coord_features"] = {"enabled": True, "channels_from_profile": "geom_v1_mainline"}
    settings = {"epochs": 2, "lr": 0.001, "selection": {"mode": "best_val_loss"},
                "model_cfg": {"n_modes": 2, "spectral_cfg": {"width": 4, "n_layers": 1}}} if structure else {
                    "epochs": 2, "lr": 0.001, "selection": {"mode": "best_val_loss"}, "model_cfg": {"hidden": [4]}}
    cfg = {"runtime": runtime_table_plus_structure() if structure else runtime_table_only(),
           "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "cond_dim": 3, "seed": 9},
           "models": {model_name: settings}, "seed": 7, "run_dir": str(tmp_path / "prepared"),
           "preprocessing": {**prep, "split": {"seed": 11, "ratios": [0.6, 0.2, 0.2]}},
           "train": {"unet_like": {"batch_size_cases": 2}}}
    context = read_data(cfg)
    prepare_data(context)
    split = context.bundle.split("random")
    indexed = {case["case_id"]: case for case in context.dataset.cases}
    schema = context.bundle.cond_schema_obj()
    held_out = np.stack([schema.encode(indexed[name]["cond"]) for name in split["test"]])
    cond = context.bundle.transform_bundle("random").transform_cond(held_out)
    test_inputs = {tuple(row.tolist()) for row in cond}
    cls = FFNOBaseline if structure else GlobalMLP
    predict = cls.predict_fields

    def guarded_predict(self, values, *args, **kwargs):
        assert all(tuple(row.tolist()) not in test_inputs for row in values), "test prediction must be deferred"
        return predict(self, values, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("test metrics/archive must not be computed in validation-only training")

    common = dict(bundle=context.bundle, dataset=context.dataset, run_cfg=cfg, model_name=model_name,
                  split_name="random", geom_ctx=context.geom_provider.get(), seed=7)
    with monkeypatch.context() as patch:
        patch.setattr(cls, "predict_fields", guarded_predict)
        patch.setattr(execution, "rmse_by_var", forbidden)
        patch.setattr(execution, "r2_by_var", forbidden)
        patch.setattr(execution, "save_test_predictions", forbidden)
        deferred = train_split(**common, model_dir=tmp_path / "deferred", evaluate_test=False)
    assert deferred.pred_eval == deferred.true_eval == deferred.metrics == deferred.r2_scores == {}
    assert deferred.evaluation_geometry is None and deferred.held_out_path is None
    assert not (tmp_path / "deferred/eval").exists()
    assert deferred.checkpoint_meta["test_evaluation"]["status"] == "not_requested"
    assert deferred.checkpoint_meta["test_evaluation"]["reason"]
    regular = train_split(**common, model_dir=tmp_path / "regular")
    assert regular.checkpoint_meta["test_evaluation"]["status"] == "completed"
    assert regular.held_out_path.is_file() and set(regular.metrics) == set(context.bundle.schemas["output_layout"]["vars"])
    for left, right in zip(deferred.history, regular.history, strict=True):
        for key in ("train_loss", "val_loss", "val_balance_score", "selected_epoch_score", "selected_epoch_flag"):
            np.testing.assert_equal(left.get(key, np.nan), right.get(key, np.nan))
    with np.load(tmp_path / "deferred/checkpoints/weights.npz") as left, np.load(tmp_path / "regular/checkpoints/weights.npz") as right:
        assert left.files == right.files
        for key in left.files:
            np.testing.assert_array_equal(left[key], right[key])
    # The deferred artifact must remain independently reusable through the
    # public saved-model entry, with the same physical predictions and order.
    from plasma_surrogate.infer.engine import Predictor

    engine = Predictor.load(
        context.bundle.run_dir, checkpoint_dir=tmp_path / "deferred/checkpoints",
        output_dir=tmp_path / "inference", inference={"qoi": {"enabled": False}, "derived_fields": []},
    )
    with np.load(regular.held_out_path) as archive:
        assert archive["targets"].tolist() == context.bundle.schemas["output_layout"]["vars"]
        for case_index, case_id in enumerate(split["test"]):
            case = indexed[case_id]
            single = engine.predict(
                cond=case["cond"], geom={"geom_id": "default"},
                axis={"mode": "steady", "value": float(case["axis"])}, save_outputs=False,
            )
            for target_index, name in enumerate(archive["targets"].tolist()):
                np.testing.assert_allclose(archive[f"pred_{target_index}"][case_index],
                                           single.fields_phys[name], rtol=1e-6)
                np.testing.assert_array_equal(archive[f"true_{target_index}"][case_index, 0], case["y"][name])
