#!/usr/bin/env python3
"""Train and evaluate the isolated shared-single-coil low-rank v38 model.

The experiment deliberately changes the learning target, not the production
UNO pipeline.  Operating-condition variation is removed first.  The remaining
structure-mean Bohm correction is represented by five train-only POD modes, and a
small permutation-invariant shared-coil network predicts only those modal
coefficients from per-coil SDF and analytic vacuum-field features.

External height-gradient COMSOL profiles are loaded only after all checkpoints
have been selected by the fixed internal validation split.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import prepare_icp_uno_gradient_geometry_inference_v32 as height_v34  # noqa: E402
from experiments.conference.scripts import run_icp_interaction_query_operators_v37 as v37  # noqa: E402
from experiments.conference.scripts import run_icp_response_preserving_operator_v35 as v35  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


RUN_ROOT = ROOT / "runs/icp_shared_coil_lowrank_v38"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_shared_coil_lowrank_v38"
CACHE_PATH = v25.CACHE_PATH
PER_COIL_CACHE = v35.PER_COIL_CACHE
HEIGHT_TRUTH = v35.HEIGHT_TRUTH
V37_ARRAYS = v37.REPORT_ROOT / "comparison_arrays.npz"
V37_INTERNAL_CACHE = RUN_ROOT / "frozen_v37_internal_predictions.npz"
SEEDS = (411, 823, 1237)
CASES = v35.CASES
CASE_TITLES = v35.CASE_TITLES
OUTPUT_MODES = 5


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "evaluate", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--epochs", type=int, default=1800)
    parser.add_argument("--patience", type=int, default=240)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--field-components", type=int, default=96)
    parser.add_argument("--sdf-components", type=int, default=24)
    parser.add_argument("--coil-width", type=int, default=32)
    parser.add_argument("--latent-width", type=int, default=16)
    return parser.parse_args()


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"empty rows: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _relative_l2_each(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    return 100.0 * np.linalg.norm(prediction - truth, axis=1) / np.maximum(
        np.linalg.norm(truth, axis=1), 1.0e-30
    )


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(_relative_l2_each(np.asarray(prediction)[None], np.asarray(truth)[None])[0])


def _fit_pca(samples: np.ndarray, components: int) -> dict[str, np.ndarray]:
    samples = np.asarray(samples, dtype=np.float64)
    mean = samples.mean(axis=0)
    centered = samples - mean
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * 1.0e-8))
    used = max(1, min(int(components), rank))
    basis = vt[:used]
    scores = centered @ basis.T
    score_std = scores.std(axis=0)
    score_std[score_std < 1.0e-8] = 1.0
    energy = np.square(singular)
    explained = float(np.sum(energy[:used]) / max(float(np.sum(energy)), 1.0e-30))
    return {
        "mean": mean.astype(np.float32),
        "components": basis.astype(np.float32),
        "score_std": score_std.astype(np.float32),
        "rank": np.asarray(rank, dtype=np.int64),
        "explained": np.asarray(explained, dtype=np.float64),
    }


def _pca_scores(values: np.ndarray, pca: dict[str, np.ndarray]) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float32).reshape(-1, np.asarray(pca["mean"]).size)
    scores = (flat - pca["mean"][None]) @ pca["components"].T
    return (scores / pca["score_std"][None]).astype(np.float32)


def _load_cache() -> dict[str, np.ndarray]:
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(CACHE_PATH)
    if not PER_COIL_CACHE.is_file():
        raise FileNotFoundError(PER_COIL_CACHE)
    with np.load(CACHE_PATH, allow_pickle=False) as pack:
        cache = {key: np.asarray(pack[key]) for key in pack.files}
    with np.load(PER_COIL_CACHE, allow_pickle=False) as pack:
        cache["per_coil_vacuum_fields"] = np.asarray(pack["per_coil_vacuum_fields"], dtype=np.float32)
    return cache


@torch.no_grad()
def _frozen_v37_predictions(
    cache: dict[str, np.ndarray],
    device: torch.device,
) -> np.ndarray:
    """Return the fixed three-seed v37 interaction ensemble on all labelled cases."""

    case_ids = np.asarray(cache["case_ids"]).astype(str)
    if V37_INTERNAL_CACHE.is_file():
        with np.load(V37_INTERNAL_CACHE, allow_pickle=False) as stored:
            cached_ids = np.asarray(stored["case_ids"]).astype(str)
            ensemble = np.asarray(stored["flux_ensemble"], dtype=np.float64)
        if np.array_equal(cached_ids, case_ids) and ensemble.shape == np.asarray(cache["flux_profiles"]).shape:
            print(f"[baseline] reuse {V37_INTERNAL_CACHE}", flush=True)
            return ensemble

    per_coil_raw = np.asarray(cache["per_coil_vacuum_fields"], dtype=np.float32)
    all_indices = np.arange(len(case_ids), dtype=np.int64)
    predictions: list[np.ndarray] = []
    for seed in SEEDS:
        checkpoint = v37.RUN_ROOT / "interaction" / f"seed_{seed}" / "best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        model, payload = v37._restore(checkpoint, device)
        baseline_state = v35._state_from_payload(payload, cache, per_coil_raw)
        tensors = v35._tensors(cache, baseline_state, device)
        predicted = v35._predict(model, all_indices, tensors, 64)
        predictions.append(np.asarray(predicted["flux"], dtype=np.float64))
        print(f"[baseline] frozen v37 seed={seed} complete", flush=True)
        del model, tensors, payload, baseline_state, predicted
        gc.collect()
        torch.cuda.empty_cache()
    stacked = np.asarray(predictions, dtype=np.float64)
    ensemble = stacked.mean(axis=0)
    V37_INTERNAL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        V37_INTERNAL_CACHE,
        case_ids=case_ids,
        flux_per_seed=stacked,
        flux_ensemble=ensemble,
    )
    return ensemble


def _prepare_state(
    cache: dict[str, np.ndarray],
    frozen_v37_flux: np.ndarray,
    field_components: int,
    sdf_components: int,
) -> dict[str, Any]:
    groups_case = cache["groups"].astype(str)
    splits_case = cache["splits"].astype(str)
    unique_groups = np.asarray(sorted(np.unique(groups_case).tolist()))
    group_members = [np.flatnonzero(groups_case == group) for group in unique_groups]
    representatives = np.asarray([members[0] for members in group_members], dtype=np.int64)
    group_splits = np.asarray([splits_case[index] for index in representatives])
    train_case = splits_case == "train"
    train_group = group_splits == "train"

    condition_raw = v25._condition_features(cache["pp"], cache["pp0"], cache["counts"])
    condition_mean = condition_raw[train_case].mean(axis=0)
    condition_std = condition_raw[train_case].std(axis=0)
    condition_std[condition_std < 1.0e-8] = 1.0
    condition = (condition_raw - condition_mean) / condition_std

    log_flux = np.log(np.maximum(np.asarray(cache["flux_profiles"], dtype=np.float64), 1.0e-30))
    baseline_log_flux = np.log(np.maximum(np.asarray(frozen_v37_flux, dtype=np.float64), 1.0e-30))
    residual = log_flux - baseline_log_flux
    group_residual = np.asarray([residual[members].mean(axis=0) for members in group_members])

    pod_mean = group_residual[train_group].mean(axis=0)
    centered_train = group_residual[train_group] - pod_mean[None]
    _, output_singular, output_vt = np.linalg.svd(centered_train, full_matrices=False)
    output_components = output_vt[:OUTPUT_MODES]
    coefficients = (group_residual - pod_mean[None]) @ output_components.T
    coefficient_std = coefficients[train_group].std(axis=0)
    coefficient_std[coefficient_std < 1.0e-8] = 1.0
    targets = (coefficients / coefficient_std[None]).astype(np.float32)
    output_energy = np.square(output_singular)
    output_explained = float(
        np.sum(output_energy[:OUTPUT_MODES]) / max(float(np.sum(output_energy)), 1.0e-30)
    )

    per_coil_raw = np.asarray(cache["per_coil_vacuum_fields"], dtype=np.float32)
    per_coil_scales = []
    for channel in range(3):
        values = np.abs(per_coil_raw[train_case, :, channel]).reshape(-1)
        positive = values[values > 0.0]
        per_coil_scales.append(max(float(np.quantile(positive, 0.90)), 1.0e-12))
    per_coil_scale = np.asarray(per_coil_scales, dtype=np.float32)
    normalized_per_coil = np.arcsinh(
        per_coil_raw / per_coil_scale[None, None, :, None, None]
    ).astype(np.float32)
    group_field = normalized_per_coil[representatives]
    group_sdf = np.asarray(cache["coil_inputs"], dtype=np.float32)[representatives]
    active = np.sum(np.abs(group_sdf[:, :, 1]), axis=(2, 3)) > 0.5

    train_fields = group_field[train_group][active[train_group]].reshape(int(np.sum(active[train_group])), -1)
    train_sdfs = group_sdf[train_group][active[train_group]].reshape(int(np.sum(active[train_group])), -1)
    field_pca = _fit_pca(train_fields, field_components)
    sdf_pca = _fit_pca(train_sdfs, sdf_components)
    field_scores = _pca_scores(group_field, field_pca).reshape(len(unique_groups), 6, -1)
    sdf_scores = _pca_scores(group_sdf, sdf_pca).reshape(len(unique_groups), 6, -1)
    coil_features = np.concatenate([field_scores, sdf_scores], axis=2).astype(np.float32)
    coil_features[~active] = 0.0

    vacuum_raw = np.asarray(cache["vacuum_fields"], dtype=np.float32)
    vacuum_scale = np.quantile(np.abs(vacuum_raw[train_case]), 0.90, axis=(0, 2, 3)).astype(np.float32)
    vacuum_scale[vacuum_scale < 1.0e-12] = 1.0

    group_counts = np.asarray(cache["counts"])[representatives].astype(np.int64)
    group_to_index = {group: index for index, group in enumerate(unique_groups.tolist())}
    return {
        "groups_case": groups_case,
        "splits_case": splits_case,
        "unique_groups": unique_groups,
        "group_members": group_members,
        "representatives": representatives,
        "group_splits": group_splits,
        "group_to_index": group_to_index,
        "group_counts": group_counts,
        "condition": condition.astype(np.float32),
        "condition_mean": condition_mean.astype(np.float32),
        "condition_std": condition_std.astype(np.float32),
        "baseline_log_flux": baseline_log_flux.astype(np.float32),
        "log_flux": log_flux.astype(np.float32),
        "group_residual": group_residual.astype(np.float32),
        "pod_mean": pod_mean.astype(np.float32),
        "output_components": output_components.astype(np.float32),
        "coefficient_std": coefficient_std.astype(np.float32),
        "targets": targets,
        "output_explained": output_explained,
        "field_pca": field_pca,
        "sdf_pca": sdf_pca,
        "coil_features": coil_features,
        "active": active,
        "per_coil_scale": per_coil_scale,
        "vacuum_scale": vacuum_scale,
    }


class SharedCoilLowRank(nn.Module):
    """Small DeepSets model predicting only two structural-response modes."""

    def __init__(self, input_dim: int, coil_width: int = 64, latent_width: int = 32):
        super().__init__()
        self.coil = nn.Sequential(
            nn.Linear(input_dim, coil_width),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(coil_width, latent_width),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * latent_width + 1, latent_width),
            nn.SiLU(),
            nn.Linear(latent_width, OUTPUT_MODES),
        )

    def forward(self, features: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        encoded = self.coil(features)
        mask = active[:, :, None].to(encoded.dtype)
        count = mask.sum(dim=1).clamp_min(1.0)
        summed = (encoded * mask).sum(dim=1) / torch.sqrt(count)
        maximum = encoded.masked_fill(mask < 0.5, -1.0e4).max(dim=1).values
        count_feature = count / 6.0
        return self.head(torch.cat([summed, maximum, count_feature], dim=1))


def _pair_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    error = prediction - target
    centered = error - error.mean(dim=0, keepdim=True)
    return 2.0 * torch.mean(torch.square(centered))


def _checkpoint_path(seed: int) -> Path:
    return RUN_ROOT / f"seed_{seed}" / "best.pt"


def _train_one(
    seed: int,
    state: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    _seed(seed)
    run_dir = RUN_ROOT / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    features = torch.from_numpy(state["coil_features"]).to(device)
    active = torch.from_numpy(state["active"]).to(device)
    target = torch.from_numpy(state["targets"]).to(device)
    train_indices = torch.from_numpy(np.flatnonzero(state["group_splits"] == "train")).to(device)
    val_indices = torch.from_numpy(np.flatnonzero(state["group_splits"] == "val")).to(device)

    model = SharedCoilLowRank(
        input_dim=features.shape[-1],
        coil_width=int(args.coil_width),
        latent_width=int(args.latent_width),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
    best_val = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred_train = model(features[train_indices], active[train_indices])
        absolute = F.mse_loss(pred_train, target[train_indices])
        pair = _pair_loss(pred_train, target[train_indices])
        loss = absolute + 0.35 * pair
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(features[val_indices], active[val_indices])
            val_absolute = F.mse_loss(pred_val, target[val_indices])
            val_pair = _pair_loss(pred_val, target[val_indices])
            val_loss = float((val_absolute + 0.35 * val_pair).item())
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.item()),
                "train_absolute": float(absolute.item()),
                "train_pair": float(pair.item()),
                "val_loss": val_loss,
                "val_absolute": float(val_absolute.item()),
                "val_pair": float(val_pair.item()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if val_loss < best_val - 1.0e-6:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 100 == 0:
            print(
                f"[seed {seed}] epoch={epoch:04d} train={float(loss.item()):.5f} "
                f"val={val_loss:.5f} best={best_val:.5f}@{best_epoch}",
                flush=True,
            )
        if stale >= int(args.patience):
            break
    if best_state is None:
        raise RuntimeError(f"no checkpoint for seed {seed}")
    payload = {
        "schema": "icp_shared_coil_lowrank_v38",
        "seed": seed,
        "model_state": best_state,
        "model_config": {
            "input_dim": int(features.shape[-1]),
            "coil_width": int(args.coil_width),
            "latent_width": int(args.latent_width),
            "output_modes": OUTPUT_MODES,
        },
        "training": {
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "elapsed_seconds": time.time() - started,
            "external_height_used_for_training": False,
            "external_height_used_for_checkpoint_selection": False,
        },
    }
    torch.save(payload, _checkpoint_path(seed))
    _write_csv(run_dir / "history.csv", history)
    return payload["training"]


def _restore(seed: int, device: torch.device) -> tuple[SharedCoilLowRank, dict[str, Any]]:
    payload = torch.load(_checkpoint_path(seed), map_location=device, weights_only=False)
    config = payload["model_config"]
    model = SharedCoilLowRank(
        input_dim=int(config["input_dim"]),
        coil_width=int(config["coil_width"]),
        latent_width=int(config["latent_width"]),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def _decode_residual(coefficients_normalized: np.ndarray, state: dict[str, Any]) -> np.ndarray:
    coefficients = np.asarray(coefficients_normalized, dtype=np.float64) * state["coefficient_std"][None]
    return state["pod_mean"][None] + coefficients @ state["output_components"]


@torch.no_grad()
def _predict_groups(model: SharedCoilLowRank, state: dict[str, Any], device: torch.device) -> np.ndarray:
    features = torch.from_numpy(state["coil_features"]).to(device)
    active = torch.from_numpy(state["active"]).to(device)
    return model(features, active).cpu().numpy()


def _external_features(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, float]]]]:
    raw_state = {
        "condition_mean": state["condition_mean"],
        "condition_std": state["condition_std"],
        "vacuum_scale": state["vacuum_scale"],
    }
    coils, _, condition, _, layouts, _ = height_v34._raw_inputs(raw_state)
    per_coil = v35._external_per_coil_vacuum(layouts, state["per_coil_scale"])
    field_scores = _pca_scores(per_coil, state["field_pca"]).reshape(len(CASES), 6, -1)
    sdf_scores = _pca_scores(coils, state["sdf_pca"]).reshape(len(CASES), 6, -1)
    features = np.concatenate([field_scores, sdf_scores], axis=2).astype(np.float32)
    active = np.sum(np.abs(coils[:, :, 1]), axis=(2, 3)) > 0.5
    features[~active] = 0.0
    return features, active, condition, layouts


@torch.no_grad()
def _external_predict(
    model: SharedCoilLowRank,
    state: dict[str, Any],
    device: torch.device,
    frozen_v37_external: np.ndarray,
) -> tuple[np.ndarray, list[list[dict[str, float]]]]:
    features, active, _, layouts = _external_features(state)
    coefficients = model(
        torch.from_numpy(features).to(device),
        torch.from_numpy(active).to(device),
    ).cpu().numpy()
    residual = _decode_residual(coefficients, state)
    baseline = np.log(np.maximum(np.asarray(frozen_v37_external, dtype=np.float64), 1.0e-30))
    return np.exp(baseline + residual), layouts


def _response_metrics(prediction: np.ndarray, truth: np.ndarray, model: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for case_index, case in enumerate(CASES[1:], start=1):
        predicted_delta = prediction[case_index] - prediction[0]
        truth_delta = truth[case_index] - truth[0]
        pred_norm = float(np.linalg.norm(predicted_delta))
        truth_norm = float(np.linalg.norm(truth_delta))
        rows.append(
            {
                "case": case,
                "model": model,
                "response_norm_ratio_pred_over_comsol": pred_norm / max(truth_norm, 1.0e-30),
                "response_direction_cosine": float(
                    np.dot(predicted_delta, truth_delta) / max(pred_norm * truth_norm, 1.0e-30)
                ),
                "prediction_change_rel_anchor_pct": _relative_l2(prediction[case_index], prediction[0]),
                "comsol_change_rel_anchor_pct": _relative_l2(truth[case_index], truth[0]),
            }
        )
    return rows


def _internal_metrics(
    seed: int,
    prediction_coeff: np.ndarray,
    state: dict[str, Any],
    cache: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    predicted_residual = _decode_residual(prediction_coeff, state)
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    group_pred_log = state["baseline_log_flux"].copy().astype(np.float64)
    for case_index, group in enumerate(state["groups_case"]):
        group_pred_log[case_index] += predicted_residual[state["group_to_index"][group]]
    flux_prediction = np.exp(group_pred_log)
    for split in ("val", "test"):
        case_indices = np.flatnonzero(state["splits_case"] == split)
        errors = _relative_l2_each(flux_prediction[case_indices], cache["flux_profiles"][case_indices])
        group_indices = np.flatnonzero(state["group_splits"] == split)
        target_coeff = state["targets"][group_indices]
        coeff_rmse = float(np.sqrt(np.mean(np.square(prediction_coeff[group_indices] - target_coeff))))
        rows.append(
            {
                "seed": seed,
                "split": split,
                "case_count": int(len(case_indices)),
                "structure_count": int(len(group_indices)),
                "case_relative_l2_mean_pct": float(np.mean(errors)),
                "case_relative_l2_median_pct": float(np.median(errors)),
                "case_relative_l2_p90_pct": float(np.quantile(errors, 0.90)),
                "coefficient_rmse_normalized": coeff_rmse,
            }
        )
        for left_pos, left in enumerate(group_indices):
            for right in group_indices[left_pos + 1 :]:
                predicted_delta = predicted_residual[right] - predicted_residual[left]
                truth_delta = state["group_residual"][right] - state["group_residual"][left]
                pred_norm = float(np.linalg.norm(predicted_delta))
                truth_norm = float(np.linalg.norm(truth_delta))
                pairs.append(
                    {
                        "seed": seed,
                        "split": split,
                        "left_group": str(state["unique_groups"][left]),
                        "right_group": str(state["unique_groups"][right]),
                        "response_gain": pred_norm / max(truth_norm, 1.0e-30),
                        "direction_cosine": float(
                            np.dot(predicted_delta, truth_delta) / max(pred_norm * truth_norm, 1.0e-30)
                        ),
                        "truth_delta_norm": truth_norm,
                        "predicted_delta_norm": pred_norm,
                    }
                )
    return rows, pairs


def _draw_layout(axis: plt.Axes, coils: list[dict[str, float]]) -> None:
    for index, coil in enumerate(coils, start=1):
        rectangle = Rectangle(
            (
                float(coil["r_center"]) - float(coil["width"]) / 2.0,
                float(coil["z_center"]) - float(coil["height"]) / 2.0,
            ),
            float(coil["width"]),
            float(coil["height"]),
            facecolor="#B9D2FF",
            edgecolor="#1E429F",
            linewidth=1.5,
        )
        axis.add_patch(rectangle)
        axis.text(
            float(coil["r_center"]),
            float(coil["z_center"]),
            str(index),
            ha="center",
            va="center",
            fontsize=8,
            weight="bold",
        )
    axis.set_xlim(6.5, 19.0)
    z_values = [float(coil["z_center"]) for coil in coils]
    axis.set_ylim(min(z_values) - 1.0, max(z_values) + 1.0)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.spines[:].set_visible(False)


def _lookup(rows: list[dict[str, Any]], case: str, model: str, key: str) -> float:
    return next(float(row[key]) for row in rows if row["case"] == case and row["model"] == model)


def _save_main_figure(
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    v37_prediction: np.ndarray,
    v38_prediction: np.ndarray,
    v38_per_seed: np.ndarray,
    layouts: list[list[dict[str, float]]],
    errors: list[dict[str, Any]],
    response: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(17.6, 8.2))
    grid = fig.add_gridspec(2, 3, height_ratios=(0.66, 3.0), hspace=0.10, wspace=0.20)
    all_values = np.concatenate([truth.ravel(), dimension.ravel(), v37_prediction.ravel(), v38_prediction.ravel()])
    y_min = float(np.min(all_values) - 0.05 * np.ptp(all_values))
    y_max = float(np.max(all_values) + 0.05 * np.ptp(all_values))
    profile_axes: list[plt.Axes] = []
    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        _draw_layout(layout_axis, layouts[index])
        layout_axis.set_title(title, fontsize=12.5, weight="bold", pad=5)
        axis = fig.add_subplot(grid[1, index])
        profile_axes.append(axis)
        seed_std = np.std(v38_per_seed[:, index], axis=0)
        axis.fill_between(
            radius,
            v38_prediction[index] - seed_std,
            v38_prediction[index] + seed_std,
            color="#2563EB",
            alpha=0.14,
            linewidth=0,
            label="v38 ±1 seed SD" if index == 0 else None,
        )
        axis.plot(radius, truth[index], color="#111827", linewidth=2.8, label="COMSOL", zorder=6)
        axis.plot(radius, dimension[index], color="#9CA3AF", linewidth=1.8, linestyle="--", label="Dimension-UNO")
        axis.plot(
            radius,
            v37_prediction[index],
            color="#CC79A7",
            linewidth=2.0,
            linestyle=":",
            marker="o",
            markersize=3.0,
            markevery=3,
            label="Interaction SDF v37",
        )
        axis.plot(
            radius,
            v38_prediction[index],
            color="#2563EB",
            linewidth=2.6,
            marker="s",
            markersize=3.1,
            markevery=3,
            label="Shared-coil low-rank SDF v38",
        )
        note = (
            f"relative L2: dimension {_lookup(errors, case, 'Dimension-UNO', 'relative_l2_error_pct'):.2f}%"
            f"  |  v37 {_lookup(errors, case, 'Interaction SDF v37', 'relative_l2_error_pct'):.2f}%"
            f"  |  v38 {_lookup(errors, case, 'Shared-coil SDF v38', 'relative_l2_error_pct'):.2f}%"
        )
        if index > 0:
            note += (
                f"\nresponse gain: v37 {_lookup(response, case, 'Interaction SDF v37', 'response_norm_ratio_pred_over_comsol'):.2f}"
                f"  |  v38 {_lookup(response, case, 'Shared-coil SDF v38', 'response_norm_ratio_pred_over_comsol'):.2f}  (ideal 1.00)"
            )
        axis.text(
            0.02,
            0.025,
            note,
            transform=axis.transAxes,
            fontsize=8.2,
            color="#475569",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.94},
        )
        axis.set_xlim(float(radius[0]) - 0.8, float(radius[-1]) + 0.8)
        axis.set_ylim(y_min, y_max)
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Bohm-flux response to per-coil height gradients", fontsize=20, weight="bold", y=0.985)
    fig.text(
        0.5,
        0.947,
        "v38 learns five frozen-v37 correction modes from shared single-coil features; external height COMSOL used only after checkpoint selection",
        ha="center",
        fontsize=10.5,
        color="#64748B",
    )
    handles, labels = profile_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=9.5)
    fig.subplots_adjust(bottom=0.10, top=0.90, left=0.055, right=0.985)
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_shared_coil_lowrank_v38_comparison.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_external_metrics(errors: list[dict[str, Any]], response: list[dict[str, Any]]) -> None:
    models_error = ("Dimension-UNO", "Interaction SDF v37", "Shared-coil SDF v38")
    models_response = ("Interaction SDF v37", "Shared-coil SDF v38")
    labels = {"Dimension-UNO": "Dimension", "Interaction SDF v37": "SDF v37", "Shared-coil SDF v38": "SDF v38"}
    colors = {"Dimension-UNO": "#9CA3AF", "Interaction SDF v37": "#CC79A7", "Shared-coil SDF v38": "#2563EB"}
    hatches = {"Dimension-UNO": "//", "Interaction SDF v37": "..", "Shared-coil SDF v38": ""}
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.0))
    x = np.arange(3)
    width = 0.24
    for model_index, model in enumerate(models_error):
        values = [_lookup(errors, case, model, "relative_l2_error_pct") for case in CASES]
        bars = axes[0].bar(
            x + (model_index - 1) * width,
            values,
            width,
            color=colors[model],
            edgecolor="#334155",
            linewidth=0.7,
            hatch=hatches[model],
            label=labels[model],
        )
        axes[0].bar_label(bars, fmt="%.2f", fontsize=7.8, padding=2)
    axes[0].set_xticks(x, ("equal", "mild", "strong"))
    axes[0].set_ylabel("relative L2 error (%)")
    axes[0].set_title("Absolute Bohm-profile error", weight="bold")

    x2 = np.arange(2)
    for model_index, model in enumerate(models_response):
        gains = [_lookup(response, case, model, "response_norm_ratio_pred_over_comsol") for case in CASES[1:]]
        bars = axes[1].bar(
            x2 + (model_index - 0.5) * 0.34,
            gains,
            0.34,
            color=colors[model],
            edgecolor="#334155",
            linewidth=0.7,
            hatch=hatches[model],
            label=labels[model],
        )
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2)
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(x2, ("mild", "strong"))
    axes[1].set_ylabel("predicted / COMSOL response norm")
    axes[1].set_title("Height-response gain", weight="bold")

    for model_index, model in enumerate(models_response):
        cosines = [_lookup(response, case, model, "response_direction_cosine") for case in CASES[1:]]
        xpos = x2 + (model_index - 0.5) * 0.16
        axes[2].scatter(xpos, cosines, s=85, color=colors[model], edgecolor="#334155", marker="o" if model_index == 0 else "s", label=labels[model])
        for pos, value in zip(xpos, cosines, strict=True):
            axes[2].text(pos, value + 0.004, f"{value:.3f}", ha="center", fontsize=8.3)
    axes[2].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[2].set_xticks(x2, ("mild", "strong"))
    axes[2].set_ylim(0.80, 1.025)
    axes[2].set_ylabel("cosine of predicted and COMSOL change")
    axes[2].set_title("Response direction", weight="bold")

    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0.0)
    axes[1].set_ylim(0.0, max(1.12, axes[1].get_ylim()[1]))
    axes[0].legend(frameon=False, fontsize=8.8, loc="upper left")
    axes[1].legend(frameon=False, fontsize=8.8, loc="upper left")
    axes[2].legend(frameon=False, fontsize=8.8, loc="lower right")
    fig.suptitle("External height-gradient evaluation", fontsize=18, weight="bold", y=0.99)
    fig.text(0.5, 0.90, "Three-seed ensembles; ideal response gain and direction cosine are 1.00", ha="center", color="#64748B")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"01_external_metrics_shared_coil_lowrank_v38.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_internal_figure(
    internal: list[dict[str, Any]],
    pairs: list[dict[str, Any]],
    histories: dict[int, list[dict[str, Any]]],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    seeds = sorted({int(row["seed"]) for row in internal})
    x = np.arange(len(seeds))
    width = 0.34
    for split_index, split in enumerate(("val", "test")):
        values = [next(float(row["case_relative_l2_mean_pct"]) for row in internal if int(row["seed"]) == seed and row["split"] == split) for seed in seeds]
        bars = axes[0].bar(
            x + (split_index - 0.5) * width,
            values,
            width,
            color="#94A3B8" if split == "val" else "#2563EB",
            edgecolor="#334155",
            linewidth=0.7,
            hatch="//" if split == "val" else "",
            label=split,
        )
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8.0, padding=2)
    axes[0].set_xticks(x, [str(seed) for seed in seeds])
    axes[0].set_xlabel("seed")
    axes[0].set_ylabel("case mean relative L2 (%)")
    axes[0].set_title("Internal absolute accuracy", weight="bold")
    axes[0].legend(frameon=False)

    positions = np.arange(2)
    gain_data = [
        [float(row["response_gain"]) for row in pairs if row["split"] == split]
        for split in ("val", "test")
    ]
    box = axes[1].boxplot(gain_data, positions=positions, widths=0.55, patch_artist=True, showfliers=True)
    for patch, color in zip(box["boxes"], ("#CBD5E1", "#93C5FD"), strict=True):
        patch.set_facecolor(color)
        patch.set_edgecolor("#334155")
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(positions, ("val", "test"))
    axes[1].set_ylabel("predicted / true pair-response norm")
    axes[1].set_title("Internal structural-response gain", weight="bold")

    for seed, rows in histories.items():
        sampled = rows[:: max(1, len(rows) // 120)]
        axes[2].plot(
            [int(row["epoch"]) for row in sampled],
            [float(row["val_loss"]) for row in sampled],
            linewidth=1.8,
            label=f"seed {seed}",
        )
    axes[2].set_yscale("log")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("validation modal loss")
    axes[2].set_title("Training convergence", weight="bold")
    axes[2].legend(frameon=False, fontsize=8.5)
    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Internal validation of the shared-coil low-rank model", fontsize=17.5, weight="bold", y=0.99)
    fig.text(0.5, 0.90, "Structure-group split only; external height-gradient COMSOL is not used", ha="center", color="#64748B")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"02_internal_learning_shared_coil_lowrank_v38.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _evaluate(
    seeds: list[int],
    state: dict[str, Any],
    cache: dict[str, np.ndarray],
    device: torch.device,
) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if not HEIGHT_TRUTH.is_file() or not V37_ARRAYS.is_file():
        raise FileNotFoundError(f"required fixed external arrays missing: {HEIGHT_TRUTH}, {V37_ARRAYS}")
    with np.load(HEIGHT_TRUTH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=np.float64)
        truth = np.asarray(stored["comsol"], dtype=np.float64)
        dimension_single = np.asarray(stored["dimension"], dtype=np.float64)
        names = tuple(np.asarray(stored["case_names"]).astype(str).tolist())
    if names != CASES:
        raise RuntimeError(f"external case mismatch: {names} vs {CASES}")
    with np.load(V37_ARRAYS, allow_pickle=False) as stored:
        v37_prediction = np.asarray(stored["interaction_v37"], dtype=np.float64)
    dimension = np.repeat(dimension_single[None], len(CASES), axis=0)

    per_seed_external: list[np.ndarray] = []
    internal_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    seed_external_rows: list[dict[str, Any]] = []
    histories: dict[int, list[dict[str, Any]]] = {}
    layouts: list[list[dict[str, float]]] | None = None
    for seed in seeds:
        model, payload = _restore(seed, device)
        group_prediction = _predict_groups(model, state, device)
        current_internal, current_pairs = _internal_metrics(seed, group_prediction, state, cache)
        internal_rows.extend(current_internal)
        pair_rows.extend(current_pairs)
        external, current_layouts = _external_predict(model, state, device, v37_prediction)
        per_seed_external.append(external)
        layouts = current_layouts
        for row in _response_metrics(external, truth, "Shared-coil SDF v38"):
            seed_external_rows.append({"seed": seed, **row})
        with (_checkpoint_path(seed).parent / "history.csv").open("r", encoding="utf-8", newline="") as handle:
            histories[seed] = list(csv.DictReader(handle))
        del model, payload
        gc.collect()
        torch.cuda.empty_cache()
    if layouts is None:
        raise RuntimeError("external layouts were not generated")
    per_seed_array = np.asarray(per_seed_external, dtype=np.float64)
    v38_prediction = per_seed_array.mean(axis=0)

    errors: list[dict[str, Any]] = []
    response: list[dict[str, Any]] = []
    for model, prediction in (
        ("Dimension-UNO", dimension),
        ("Interaction SDF v37", v37_prediction),
        ("Shared-coil SDF v38", v38_prediction),
    ):
        for index, case in enumerate(CASES):
            errors.append(
                {
                    "case": case,
                    "model": model,
                    "relative_l2_error_pct": _relative_l2(prediction[index], truth[index]),
                }
            )
        if model != "Dimension-UNO":
            response.extend(_response_metrics(prediction, truth, model))

    _write_csv(REPORT_ROOT / "internal_metrics.csv", internal_rows)
    _write_csv(REPORT_ROOT / "internal_pair_response.csv", pair_rows)
    _write_csv(REPORT_ROOT / "external_profile_errors.csv", errors)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response)
    _write_csv(REPORT_ROOT / "external_seed_response.csv", seed_external_rows)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz",
        radial_centers=radius,
        comsol=truth,
        dimension=dimension_single,
        interaction_v37=v37_prediction,
        shared_coil_v38=v38_prediction,
        shared_coil_v38_per_seed=per_seed_array,
        case_names=np.asarray(CASES),
    )
    summary = {
        "schema": "icp_shared_coil_lowrank_v38_evaluation",
        "method": {
            "frozen_v37_absolute_baseline": True,
            "target_is_truth_minus_frozen_v37_log_flux": True,
            "structure_mean_targets": True,
            "output_pod_modes": OUTPUT_MODES,
            "output_pod_train_explained_fraction": float(state["output_explained"]),
            "field_pca_components": int(state["field_pca"]["components"].shape[0]),
            "field_pca_train_explained_fraction": float(state["field_pca"]["explained"]),
            "sdf_pca_components": int(state["sdf_pca"]["components"].shape[0]),
            "sdf_pca_train_explained_fraction": float(state["sdf_pca"]["explained"]),
            "shared_single_coil_encoder": True,
            "permutation_invariant_sum_max": True,
        },
        "data_guardrails": {
            "labelled_cases": int(len(cache["case_ids"])),
            "structures": int(len(state["unique_groups"])),
            "new_comsol_teacher_cases": 0,
            "external_height_used_for_gradient_updates": False,
            "external_height_used_for_checkpoint_or_seed_selection": False,
            "external_height_used_for_calibration": False,
            "seeds": seeds,
        },
        "internal": internal_rows,
        "internal_pairs": pair_rows,
        "external_profile_errors": errors,
        "external_response": response,
        "external_seed_response": seed_external_rows,
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _save_main_figure(
        radius,
        truth,
        dimension,
        v37_prediction,
        v38_prediction,
        per_seed_array,
        layouts,
        errors,
        response,
    )
    _save_external_metrics(errors, response)
    _save_internal_figure(internal_rows, pair_rows, histories)


def _smoke(state: dict[str, Any], device: torch.device, args: argparse.Namespace) -> None:
    model = SharedCoilLowRank(
        input_dim=int(state["coil_features"].shape[-1]),
        coil_width=int(args.coil_width),
        latent_width=int(args.latent_width),
    ).to(device)
    features = torch.from_numpy(state["coil_features"][:4]).to(device)
    active = torch.from_numpy(state["active"][:4]).to(device)
    output = model(features, active)
    if output.shape != (4, OUTPUT_MODES) or not torch.isfinite(output).all():
        raise RuntimeError(f"smoke output invalid: {output.shape}")
    print(
        f"[smoke] input_dim={features.shape[-1]} parameters={sum(p.numel() for p in model.parameters())} "
        f"output_explained={100.0 * float(state['output_explained']):.3f}%",
        flush=True,
    )


def main() -> None:
    args = _args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    device = _device()
    cache = _load_cache()
    frozen_v37_flux = _frozen_v37_predictions(cache, device)
    state = _prepare_state(cache, frozen_v37_flux, args.field_components, args.sdf_components)
    print(
        f"[setup] device={device} cases={len(cache['case_ids'])} structures={len(state['unique_groups'])} "
        f"field_pc={state['field_pca']['components'].shape[0]} ({100.0 * float(state['field_pca']['explained']):.2f}%) "
        f"sdf_pc={state['sdf_pca']['components'].shape[0]} ({100.0 * float(state['sdf_pca']['explained']):.2f}%) "
        f"output_{OUTPUT_MODES}mode={100.0 * float(state['output_explained']):.3f}%",
        flush=True,
    )
    _smoke(state, device, args)
    if args.stage == "smoke":
        return
    if args.stage in ("train", "all"):
        training_rows = []
        for seed in seeds:
            training_rows.append({"seed": seed, **_train_one(seed, state, device, args)})
        _write_csv(REPORT_ROOT / "training_summary.csv", training_rows)
    if args.stage in ("evaluate", "all"):
        for seed in seeds:
            if not _checkpoint_path(seed).is_file():
                raise FileNotFoundError(_checkpoint_path(seed))
        _evaluate(seeds, state, cache, device)
    print(f"[done] report={REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
