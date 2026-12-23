#!/usr/bin/env python3
"""Internal-selection probe for a fixed-moment ridge v38 alternative."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.conference.scripts import run_icp_shared_coil_lowrank_v38 as v38  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


def aggregate(features: np.ndarray, active: np.ndarray) -> np.ndarray:
    rows = []
    for values, mask in zip(features, active, strict=True):
        selected = values[mask]
        rows.append(
            np.concatenate(
                [
                    selected.mean(axis=0),
                    selected.std(axis=0),
                    selected.max(axis=0),
                    selected.min(axis=0),
                    np.asarray([len(selected) / 6.0]),
                ]
            )
        )
    return np.asarray(rows, dtype=np.float64)


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    design = np.column_stack([np.ones(len(x)), x])
    regularizer = float(alpha) * np.eye(design.shape[1])
    regularizer[0, 0] = 0.0
    return np.linalg.solve(design.T @ design + regularizer, design.T @ y)


def ridge_predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x]) @ weights


def fit_selected(x: np.ndarray, target: np.ndarray, splits: np.ndarray) -> tuple[np.ndarray, dict[str, float], np.ndarray, np.ndarray]:
    train = splits == "train"
    val = splits == "val"
    mean = x[train].mean(axis=0)
    std = x[train].std(axis=0)
    std[std < 1.0e-8] = 1.0
    normalized = (x - mean) / std
    candidates = np.logspace(-3, 7, 41)
    scores = []
    weights_all = []
    for alpha in candidates:
        weights = ridge_fit(normalized[train], target[train], float(alpha))
        prediction = ridge_predict(normalized[val], weights)
        scores.append(float(np.mean(np.square(prediction - target[val]))))
        weights_all.append(weights)
    best = int(np.argmin(scores))
    return weights_all[best], {"alpha": float(candidates[best]), "val_mse": scores[best]}, mean, std


def kernel_group_features(
    features: np.ndarray,
    active: np.ndarray,
    landmarks: np.ndarray,
    sigma: float,
) -> np.ndarray:
    rows = []
    denominator = 2.0 * float(sigma) ** 2
    for values, mask in zip(features, active, strict=True):
        selected = np.asarray(values[mask], dtype=np.float64)
        distance2 = np.sum(np.square(selected[:, None] - landmarks[None]), axis=2)
        embedding = np.exp(-distance2 / max(denominator, 1.0e-12)).sum(axis=0) / np.sqrt(len(selected))
        rows.append(np.concatenate([embedding, np.asarray([len(selected) / 6.0])]))
    return np.asarray(rows)


def dual_ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_mean = x.mean(axis=0)
    y_mean = y.mean(axis=0)
    centered = x - x_mean
    dual = np.linalg.solve(centered @ centered.T + float(alpha) * np.eye(len(centered)), y - y_mean)
    return centered.T @ dual, x_mean, y_mean


def kernel_selected(
    features: np.ndarray,
    active: np.ndarray,
    external_features: np.ndarray,
    external_active: np.ndarray,
    target: np.ndarray,
    splits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    train = splits == "train"
    val = splits == "val"
    landmarks = features[train][active[train]]
    distance_sample = landmarks[: min(160, len(landmarks))]
    distance2 = np.sum(np.square(distance_sample[:, None] - distance_sample[None]), axis=2)
    median_distance = float(np.sqrt(np.median(distance2[distance2 > 0.0])))
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None
    for multiplier in (0.25, 0.5, 1.0, 2.0, 4.0):
        sigma = median_distance * multiplier
        x = kernel_group_features(features, active, landmarks, sigma)
        x_external = kernel_group_features(external_features, external_active, landmarks, sigma)
        for alpha in np.logspace(-5, 4, 28):
            weights, x_mean, y_mean = dual_ridge_fit(x[train], target[train], float(alpha))
            val_prediction = (x[val] - x_mean) @ weights + y_mean
            score = float(np.mean(np.square(val_prediction - target[val])))
            if best is None or score < best[0]:
                best = (score, weights, x_mean, y_mean, x_external, float(sigma), float(alpha))
    if best is None:
        raise RuntimeError("kernel selection failed")
    score, weights, x_mean, y_mean, x_external, sigma, alpha = best
    x = kernel_group_features(features, active, landmarks, sigma)
    return (x - x_mean) @ weights + y_mean, (x_external - x_mean) @ weights + y_mean, {
        "sigma": sigma,
        "alpha": alpha,
        "val_mse": score,
        "landmarks": int(len(landmarks)),
    }


def response_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, dict[str, float]]:
    result = {}
    for index, case in enumerate(v38.CASES[1:], start=1):
        pred_delta = prediction[index] - prediction[0]
        truth_delta = truth[index] - truth[0]
        pred_norm = float(np.linalg.norm(pred_delta))
        truth_norm = float(np.linalg.norm(truth_delta))
        result[case] = {
            "gain": pred_norm / max(truth_norm, 1.0e-30),
            "cosine": float(np.dot(pred_delta, truth_delta) / max(pred_norm * truth_norm, 1.0e-30)),
            "error_pct": v38._relative_l2(prediction[index], truth[index]),
        }
    result["anchor"] = {"error_pct": v38._relative_l2(prediction[0], truth[0])}
    return result


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = v38._load_cache()
    frozen = v38._frozen_v37_predictions(cache, device)
    correction_state = v38._prepare_state(cache, frozen, 96, 24)
    x = aggregate(correction_state["coil_features"], correction_state["active"])
    external_features, external_active, external_condition, _ = v38._external_features(correction_state)
    x_external = aggregate(external_features, external_active)
    splits = correction_state["group_splits"]

    correction_weights, correction_selection, x_mean, x_std = fit_selected(x, correction_state["targets"], splits)
    correction_coeff = ridge_predict((x - x_mean) / x_std, correction_weights)
    correction_external_coeff = ridge_predict((x_external - x_mean) / x_std, correction_weights)
    correction_external = v38._decode_residual(correction_external_coeff, correction_state)

    with np.load(v38.HEIGHT_TRUTH, allow_pickle=False) as stored:
        truth = np.asarray(stored["comsol"], dtype=np.float64)
    with np.load(v38.V37_ARRAYS, allow_pickle=False) as stored:
        frozen_external = np.asarray(stored["interaction_v37"], dtype=np.float64)
    correction_prediction = frozen_external * np.exp(correction_external)
    correction_kernel_coeff, correction_kernel_external_coeff, correction_kernel_selection = kernel_selected(
        correction_state["coil_features"],
        correction_state["active"],
        external_features,
        external_active,
        correction_state["targets"],
        splits,
    )
    correction_kernel_external = v38._decode_residual(correction_kernel_external_coeff, correction_state)
    correction_kernel_prediction = frozen_external * np.exp(correction_kernel_external)

    groups = correction_state["groups_case"]
    train_case = correction_state["splits_case"] == "train"
    log_flux = np.log(np.maximum(cache["flux_profiles"], 1.0e-30))
    condition_weights = v25._ridge(correction_state["condition"][train_case], log_flux[train_case], penalty=1.0e-2)
    baseline = v25._ridge_predict(correction_state["condition"], condition_weights)
    residual = log_flux - baseline
    group_residual = np.asarray([residual[members].mean(axis=0) for members in correction_state["group_members"]])
    train_group = splits == "train"
    pod_mean = group_residual[train_group].mean(axis=0)
    _, singular, vt = np.linalg.svd(group_residual[train_group] - pod_mean[None], full_matrices=False)
    components = vt[:2]
    coefficient = (group_residual - pod_mean[None]) @ components.T
    coefficient_std = coefficient[train_group].std(axis=0)
    target = coefficient / coefficient_std[None]
    direct_weights, direct_selection, direct_x_mean, direct_x_std = fit_selected(x, target, splits)
    direct_external_coeff = ridge_predict((x_external - direct_x_mean) / direct_x_std, direct_weights)
    direct_residual = pod_mean[None] + (direct_external_coeff * coefficient_std[None]) @ components
    direct_baseline = v25._ridge_predict(external_condition, condition_weights)
    direct_prediction = np.exp(direct_baseline + direct_residual)
    anchored_direct = frozen_external.copy()
    anchored_direct[1:] = frozen_external[0][None] + direct_prediction[1:] - direct_prediction[0][None]
    direct_kernel_coeff, direct_kernel_external_coeff, direct_kernel_selection = kernel_selected(
        correction_state["coil_features"],
        correction_state["active"],
        external_features,
        external_active,
        target,
        splits,
    )
    direct_kernel_residual = pod_mean[None] + (direct_kernel_external_coeff * coefficient_std[None]) @ components
    direct_kernel_prediction = np.exp(direct_baseline + direct_kernel_residual)
    anchored_direct_kernel = frozen_external.copy()
    anchored_direct_kernel[1:] = frozen_external[0][None] + direct_kernel_prediction[1:] - direct_kernel_prediction[0][None]

    result = {
        "correction_ridge": {
            "selection": correction_selection,
            "external": response_metrics(correction_prediction, truth),
        },
        "correction_kernel": {
            "selection": correction_kernel_selection,
            "external": response_metrics(correction_kernel_prediction, truth),
        },
        "anchored_direct_ridge": {
            "selection": direct_selection,
            "output_two_mode_explained": float(np.sum(singular[:2] ** 2) / np.sum(singular**2)),
            "external": response_metrics(anchored_direct, truth),
        },
        "anchored_direct_kernel": {
            "selection": direct_kernel_selection,
            "output_two_mode_explained": float(np.sum(singular[:2] ** 2) / np.sum(singular**2)),
            "external": response_metrics(anchored_direct_kernel, truth),
        },
    }
    output = v38.REPORT_ROOT / "moment_ridge_probe.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
