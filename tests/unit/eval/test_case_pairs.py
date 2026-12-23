from __future__ import annotations

import numpy as np
import pytest

from plasma_surrogate.eval.case_pairs import evaluate_case_pairs, validate_case_pairs
from plasma_surrogate.eval.held_out import evaluate_test_predictions, save_test_predictions


def test_pair_validation_rejects_training_cases_and_reversed_duplicates():
    pair = {"reference": "a", "variant": "b"}
    with pytest.raises(ValueError, match="test partition"):
        validate_case_pairs([pair], ["a"], config_key="case_pairs")
    with pytest.raises(ValueError, match="repeats"):
        validate_case_pairs([pair, {"reference": "b", "variant": "a"}], ["a", "b"], config_key="case_pairs")


def test_pair_scores_handle_zero_change_and_empty_intersection():
    truth = np.array([[[1, 2]], [[1, 2]]], dtype=np.float32)
    prediction = np.array([[[1, 2]], [[4, 0]]], dtype=np.float32)
    kwargs = dict(case_pairs=[("a", "b")], case_ids=["a", "b"], target_vars=["density"], spatial_shape=(1, 2),
                  true_eval={"density": truth}, pred_eval={"density": prediction})
    full = evaluate_case_pairs(**kwargs, mask_plasma=None)["pairs"][0]["targets"]["density"]
    assert full["rmse"] == pytest.approx(np.sqrt(6.5))
    assert full["relative_l2"] is None
    assert full["undefined_reason"] == "zero_truth_difference"
    masked = evaluate_case_pairs(**kwargs, mask_plasma=np.array([[[1, 0]], [[0, 1]]]))["pairs"][0]
    assert masked["active_cells"] == 0
    assert masked["targets"]["density"] == {
        "rmse": None, "relative_l2": None, "undefined_reason": "empty_intersection",
    }


@pytest.fixture
def replay_artifact(tmp_path):
    checkpoint = {"model_type": "model", "scaler_fit_split": "interp"}
    ids = ["a", "b"]
    truth = np.array([[[[1, 2]]], [[[2, 3]]]], dtype=np.float32)
    prediction = np.array([[[[1, 2]]], [[[2, 5]]]], dtype=np.float32)
    path = save_test_predictions(
        tmp_path, checkpoint_meta=checkpoint, case_ids=ids, targets=["density"],
        true_eval={"density": truth}, pred_eval={"density": prediction},
        mask_plasma=np.array([[1, 0]]), potential_key=None, metric_region="all_domain",
    )
    kwargs = dict(checkpoint_meta=checkpoint, case_ids=ids, targets=["density"],
                  spatial_shape=(1, 2), case_pairs=[("a", "b")])
    return path, kwargs


def test_replay_keeps_the_original_metric_region(replay_artifact):
    path, kwargs = replay_artifact
    summary = evaluate_test_predictions(path, **kwargs)
    with np.load(path) as arrays:
        assert summary["prediction_payload_hash"] == arrays["payload_hash"].item()
    assert summary["validity_flags"]["evaluation_region"] == "all_domain"
    assert summary["case_pairs"]["region"] == "all_domain"
    assert summary["case_pairs"]["pairs"][0]["targets"]["density"]["relative_l2"] == pytest.approx(np.sqrt(2))
    assert summary["rmse_plasma"]["density"] == 0.0


@pytest.mark.parametrize("key", ["pred_0", "mask_plasma", "metric_region"])
def test_replay_rejects_changed_payload_with_unchanged_checkpoint_and_case_labels(replay_artifact, key):
    path, kwargs = replay_artifact
    with np.load(path) as arrays:
        payload = {name: arrays[name] for name in arrays.files}
    modified = {
        "pred_0": payload["pred_0"][::-1],
        "mask_plasma": np.array([[0, 1]]),
        "metric_region": np.asarray("plasma_only"),
    }
    payload[key] = modified[key]
    np.savez_compressed(path, **payload)

    with pytest.raises(ValueError, match="payload hash"):
        evaluate_test_predictions(path, **kwargs)


def test_replay_rejects_nonfinite_mask_without_pair_metric(replay_artifact, tmp_path):
    path, kwargs = replay_artifact
    with np.load(path) as archive:
        truth = archive["true_0"]
        prediction = archive["pred_0"]
    path = save_test_predictions(
        tmp_path, checkpoint_meta=kwargs["checkpoint_meta"],
        case_ids=kwargs["case_ids"], targets=kwargs["targets"],
        true_eval={"density": truth}, pred_eval={"density": prediction},
        mask_plasma=np.array([[1.0, np.nan]]), potential_key=None,
        metric_region="all_domain",
    )

    with pytest.raises(ValueError, match="finite evaluation mask"):
        evaluate_test_predictions(path, **{**kwargs, "case_pairs": None})
