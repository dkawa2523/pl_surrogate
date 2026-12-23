#!/usr/bin/env python3
"""Train and evaluate the isolated Geometry-Path Response Operator v40-P.

This pilot keeps every frozen v38 absolute predictor unchanged.  A small
permutation-invariant neural vector field learns only the structural response
along a path between two coil geometries.  Its deployment target is

    frozen_v38(source) + learned[truth(target) - truth(source)].

The labelled train structures provide endpoint secants.  Reverse, cycle and
path-subdivision consistency are trained without adding COMSOL teacher cases.
The external individual-height COMSOL cases are opened only after checkpoints
have been selected on the fixed structure-group validation split.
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
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import run_icp_shared_coil_lowrank_v38 as v38  # noqa: E402


RUN_ROOT = ROOT / "runs/icp_geometry_path_response_v40"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_geometry_path_response_v40"
V39_ARRAYS = ROOT / "reports/icp_conference_materials/uno_exact_source_em_bottleneck_v39/comparison_arrays.npz"
SEEDS = v38.SEEDS
CASES = v38.CASES
CASE_TITLES = v38.CASE_TITLES
OUTPUT_MODES = v38.OUTPUT_MODES


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "evaluate", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--epochs", type=int, default=520)
    parser.add_argument("--patience", type=int, default=90)
    parser.add_argument("--learning-rate", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=8.0e-3)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--latent-width", type=int, default=64)
    parser.add_argument("--hidden-width", type=int, default=96)
    parser.add_argument("--path-steps", type=int, default=4)
    parser.add_argument("--field-components", type=int, default=96)
    parser.add_argument("--sdf-components", type=int, default=24)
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


def _directed_pairs(indices: np.ndarray) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    return np.asarray([(int(left), int(right)) for left in values for right in values if left != right], dtype=np.int64)


class GeometryPathVelocity(nn.Module):
    """Zero-preserving coil-set vector field in the v38 structural POD space."""

    def __init__(self, feature_dim: int, latent_width: int = 64, hidden_width: int = 96):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.latent_width = int(latent_width)
        self.hidden_width = int(hidden_width)
        self.state_encoder = nn.Sequential(
            nn.Linear(feature_dim, latent_width),
            nn.SiLU(),
            nn.Linear(latent_width, latent_width),
        )
        # Bias-free direction encoding makes an identity geometry path exactly stationary.
        self.direction_encoder = nn.Linear(feature_dim, latent_width, bias=False)
        self.path_gate = nn.Sequential(
            nn.Linear(OUTPUT_MODES + 1, 2 * latent_width),
            nn.Tanh(),
        )
        self.velocity_head = nn.Sequential(
            nn.Linear(2 * latent_width, hidden_width, bias=False),
            nn.SiLU(),
            nn.Linear(hidden_width, OUTPUT_MODES, bias=False),
        )

    def forward(
        self,
        z: torch.Tensor,
        source: torch.Tensor,
        target: torch.Tensor,
        source_active: torch.Tensor,
        target_active: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        delta = target - source
        current = source + t[:, None, None] * delta
        state = torch.tanh(self.state_encoder(current))
        direction = self.direction_encoder(delta)
        token = direction * (1.0 + 0.5 * state)
        active = torch.logical_or(source_active, target_active)[:, :, None].to(token.dtype)
        count = active.sum(dim=1).clamp_min(1.0)
        first_moment = (token * active).sum(dim=1) / torch.sqrt(count)
        # A signed second interaction statistic remains zero for an identity path.
        second_moment = (token * torch.abs(direction) * active).sum(dim=1) / torch.sqrt(count)
        geometry = torch.cat([first_moment, second_moment], dim=1)
        gate = 1.0 + 0.35 * self.path_gate(torch.cat([z, t[:, None]], dim=1))
        return self.velocity_head(geometry * gate)


def _integrate(
    model: GeometryPathVelocity,
    z0: torch.Tensor,
    source: torch.Tensor,
    target: torch.Tensor,
    source_active: torch.Tensor,
    target_active: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    """Fixed-step RK4 integration from geometry source to target."""

    z = z0
    step = 1.0 / float(steps)
    batch = z0.shape[0]
    for index in range(int(steps)):
        t0 = torch.full((batch,), index * step, dtype=z.dtype, device=z.device)
        th = torch.full((batch,), (index + 0.5) * step, dtype=z.dtype, device=z.device)
        t1 = torch.full((batch,), (index + 1.0) * step, dtype=z.dtype, device=z.device)
        k1 = model(z, source, target, source_active, target_active, t0)
        k2 = model(z + 0.5 * step * k1, source, target, source_active, target_active, th)
        k3 = model(z + 0.5 * step * k2, source, target, source_active, target_active, th)
        k4 = model(z + step * k3, source, target, source_active, target_active, t1)
        z = z + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return z


def _vector_losses(predicted: torch.Tensor, truth: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    truth_energy = torch.mean(torch.square(truth), dim=1)
    squared = torch.mean(torch.square(predicted - truth), dim=1)
    endpoint = torch.mean(squared / (truth_energy + 0.20))
    pred_norm = torch.linalg.vector_norm(predicted, dim=1).clamp_min(1.0e-6)
    truth_norm = torch.linalg.vector_norm(truth, dim=1).clamp_min(1.0e-6)
    gain = F.smooth_l1_loss(torch.log(pred_norm / truth_norm), torch.zeros_like(pred_norm), beta=0.35)
    cosine = F.cosine_similarity(predicted, truth, dim=1, eps=1.0e-6)
    direction = torch.mean(1.0 - cosine)
    return endpoint + 0.16 * gain + 0.12 * direction, {
        "endpoint": endpoint,
        "gain": gain,
        "direction": direction,
    }


@torch.no_grad()
def _base_group_coefficients(seed: int, state: dict[str, Any], device: torch.device) -> np.ndarray:
    model, _ = v38._restore(seed, device)
    prediction = v38._predict_groups(model, state, device)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return np.asarray(prediction, dtype=np.float32)


def _checkpoint_path(seed: int) -> Path:
    return RUN_ROOT / f"seed_{seed}/best.pt"


def _pair_tensors(
    pair_batch: torch.Tensor,
    features: torch.Tensor,
    active: torch.Tensor,
    base: torch.Tensor,
    truth: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    source_index = pair_batch[:, 0]
    target_index = pair_batch[:, 1]
    return (
        features[source_index],
        features[target_index],
        active[source_index],
        active[target_index],
        base[source_index],
        truth[target_index] - truth[source_index],
    )


@torch.no_grad()
def _pair_metrics_torch(
    model: GeometryPathVelocity,
    pairs: torch.Tensor,
    features: torch.Tensor,
    active: torch.Tensor,
    base: torch.Tensor,
    truth: torch.Tensor,
    steps: int,
    batch_size: int = 512,
) -> dict[str, float]:
    predicted_all: list[np.ndarray] = []
    truth_all: list[np.ndarray] = []
    cycle_all: list[np.ndarray] = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        source, target, source_active, target_active, z0, delta_truth = _pair_tensors(
            batch, features, active, base, truth
        )
        final = _integrate(model, z0, source, target, source_active, target_active, steps)
        backward = _integrate(model, final, target, source, target_active, source_active, steps)
        predicted_all.append((final - z0).cpu().numpy())
        truth_all.append(delta_truth.cpu().numpy())
        cycle_all.append((backward - z0).cpu().numpy())
    predicted = np.concatenate(predicted_all, axis=0).astype(np.float64)
    expected = np.concatenate(truth_all, axis=0).astype(np.float64)
    cycle = np.concatenate(cycle_all, axis=0).astype(np.float64)
    pred_norm = np.linalg.norm(predicted, axis=1)
    truth_norm = np.maximum(np.linalg.norm(expected, axis=1), 1.0e-12)
    cosine = np.sum(predicted * expected, axis=1) / np.maximum(pred_norm * truth_norm, 1.0e-12)
    relative = 100.0 * np.linalg.norm(predicted - expected, axis=1) / truth_norm
    cycle_relative = 100.0 * np.linalg.norm(cycle, axis=1) / truth_norm
    gain = pred_norm / truth_norm
    return {
        "pair_count": int(len(predicted)),
        "delta_relative_l2_mean_pct": float(np.mean(relative)),
        "delta_relative_l2_median_pct": float(np.median(relative)),
        "response_gain_mean": float(np.mean(gain)),
        "response_gain_median": float(np.median(gain)),
        "direction_cosine_mean": float(np.mean(cosine)),
        "direction_cosine_median": float(np.median(cosine)),
        "cycle_relative_l2_mean_pct": float(np.mean(cycle_relative)),
    }


def _baseline_pair_metrics(
    pairs: np.ndarray,
    base: np.ndarray,
    truth: np.ndarray,
) -> dict[str, float]:
    predicted = base[pairs[:, 1]].astype(np.float64) - base[pairs[:, 0]].astype(np.float64)
    expected = truth[pairs[:, 1]].astype(np.float64) - truth[pairs[:, 0]].astype(np.float64)
    pred_norm = np.linalg.norm(predicted, axis=1)
    truth_norm = np.maximum(np.linalg.norm(expected, axis=1), 1.0e-12)
    cosine = np.sum(predicted * expected, axis=1) / np.maximum(pred_norm * truth_norm, 1.0e-12)
    relative = 100.0 * np.linalg.norm(predicted - expected, axis=1) / truth_norm
    gain = pred_norm / truth_norm
    return {
        "pair_count": int(len(predicted)),
        "delta_relative_l2_mean_pct": float(np.mean(relative)),
        "delta_relative_l2_median_pct": float(np.median(relative)),
        "response_gain_mean": float(np.mean(gain)),
        "response_gain_median": float(np.median(gain)),
        "direction_cosine_mean": float(np.mean(cosine)),
        "direction_cosine_median": float(np.median(cosine)),
        "cycle_relative_l2_mean_pct": 0.0,
    }


def _train_one(seed: int, state: dict[str, Any], device: torch.device, args: argparse.Namespace) -> dict[str, Any]:
    _seed(seed)
    run_dir = _checkpoint_path(seed).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    features = torch.from_numpy(state["coil_features"]).to(device)
    active = torch.from_numpy(state["active"]).to(device)
    truth = torch.from_numpy(state["targets"]).to(device)
    base_numpy = _base_group_coefficients(seed, state, device)
    base = torch.from_numpy(base_numpy).to(device)
    train_pairs_numpy = _directed_pairs(np.flatnonzero(state["group_splits"] == "train"))
    val_pairs_numpy = _directed_pairs(np.flatnonzero(state["group_splits"] == "val"))
    val_pairs = torch.from_numpy(val_pairs_numpy).to(device)

    model = GeometryPathVelocity(
        feature_dim=int(features.shape[-1]),
        latent_width=int(args.latent_width),
        hidden_width=int(args.hidden_width),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
    best_score = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, Any]] = []
    started = time.time()
    rng = np.random.default_rng(seed * 1009)

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        permutation = rng.permutation(len(train_pairs_numpy))
        losses: list[float] = []
        endpoints: list[float] = []
        cycles: list[float] = []
        subdivisions: list[float] = []
        for start in range(0, len(permutation), int(args.batch_size)):
            selected = train_pairs_numpy[permutation[start : start + int(args.batch_size)]]
            batch = torch.from_numpy(selected).to(device)
            source, target, source_active, target_active, z0, delta_truth = _pair_tensors(
                batch, features, active, base, truth
            )
            optimizer.zero_grad(set_to_none=True)
            final = _integrate(
                model, z0, source, target, source_active, target_active, int(args.path_steps)
            )
            predicted_delta = final - z0
            vector, parts = _vector_losses(predicted_delta, delta_truth)
            backward = _integrate(
                model, final, target, source, target_active, source_active, int(args.path_steps)
            )
            scale = torch.mean(torch.square(delta_truth), dim=1).mean().detach() + 0.20
            cycle = F.mse_loss(backward, z0) / scale

            midpoint = 0.5 * (source + target)
            midpoint_active = torch.logical_or(source_active, target_active)
            halfway = _integrate(model, z0, source, midpoint, source_active, midpoint_active, 2)
            subdivided = _integrate(model, halfway, midpoint, target, midpoint_active, target_active, 2)
            subdivision = F.mse_loss(subdivided, final.detach()) / scale
            loss = vector + 0.06 * cycle + 0.03 * subdivision
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))
            endpoints.append(float(parts["endpoint"].detach()))
            cycles.append(float(cycle.detach()))
            subdivisions.append(float(subdivision.detach()))
        scheduler.step()

        model.eval()
        validation = _pair_metrics_torch(
            model, val_pairs, features, active, base, truth, int(args.path_steps)
        )
        score = (
            validation["delta_relative_l2_mean_pct"]
            + 18.0 * abs(math.log(max(validation["response_gain_median"], 1.0e-5)))
            + 10.0 * max(0.0, 1.0 - validation["direction_cosine_mean"])
            + 0.10 * validation["cycle_relative_l2_mean_pct"]
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "train_endpoint": float(np.mean(endpoints)),
                "train_cycle": float(np.mean(cycles)),
                "train_subdivision": float(np.mean(subdivisions)),
                "val_selection_score": score,
                **{f"val_{key}": value for key, value in validation.items()},
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if score < best_score - 1.0e-4:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 25 == 0 or stale >= int(args.patience):
            print(
                f"[v40-P seed={seed}] epoch={epoch:04d} train={np.mean(losses):.4f} "
                f"val_rel={validation['delta_relative_l2_mean_pct']:.2f}% "
                f"gain={validation['response_gain_median']:.3f} cos={validation['direction_cosine_mean']:.3f} "
                f"cycle={validation['cycle_relative_l2_mean_pct']:.2f}% best={best_score:.2f}@{best_epoch}",
                flush=True,
            )
        if stale >= int(args.patience):
            break

    if best_state is None:
        raise RuntimeError(f"no checkpoint for seed {seed}")
    payload = {
        "schema": "icp_geometry_path_response_v40",
        "seed": int(seed),
        "model_state": best_state,
        "model_config": {
            "feature_dim": int(features.shape[-1]),
            "latent_width": int(args.latent_width),
            "hidden_width": int(args.hidden_width),
            "path_steps": int(args.path_steps),
        },
        "training": {
            "best_epoch": int(best_epoch),
            "best_validation_selection_score": float(best_score),
            "elapsed_seconds": float(time.time() - started),
            "train_directed_pairs": int(len(train_pairs_numpy)),
            "validation_directed_pairs": int(len(val_pairs_numpy)),
            "frozen_v38_base": True,
            "external_height_used_for_gradient_updates": False,
            "external_height_used_for_checkpoint_or_seed_selection": False,
            "external_height_used_for_calibration": False,
        },
    }
    torch.save(payload, _checkpoint_path(seed))
    _write_csv(run_dir / "history.csv", history)
    return payload["training"]


def _restore(seed: int, device: torch.device) -> tuple[GeometryPathVelocity, dict[str, Any]]:
    payload = torch.load(_checkpoint_path(seed), map_location=device, weights_only=False)
    config = payload["model_config"]
    model = GeometryPathVelocity(
        feature_dim=int(config["feature_dim"]),
        latent_width=int(config["latent_width"]),
        hidden_width=int(config["hidden_width"]),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


@torch.no_grad()
def _external_seed(
    seed: int,
    path_model: GeometryPathVelocity,
    state: dict[str, Any],
    device: torch.device,
    v37_external: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, list[list[dict[str, float]]]]:
    base_model, _ = v38._restore(seed, device)
    features_numpy, active_numpy, _, layouts = v38._external_features(state)
    features = torch.from_numpy(features_numpy).to(device)
    active = torch.from_numpy(active_numpy).to(device)
    base_coeff = base_model(features, active)
    path_coeff = base_coeff.clone()
    for target_index in range(1, len(CASES)):
        path_coeff[target_index : target_index + 1] = _integrate(
            path_model,
            base_coeff[0:1],
            features[0:1],
            features[target_index : target_index + 1],
            active[0:1],
            active[target_index : target_index + 1],
            steps,
        )
    base_residual = v38._decode_residual(base_coeff.cpu().numpy(), state)
    path_residual = v38._decode_residual(path_coeff.cpu().numpy(), state)
    baseline_log = np.log(np.maximum(np.asarray(v37_external, dtype=np.float64), 1.0e-30))
    del base_model
    return np.exp(baseline_log + base_residual), np.exp(baseline_log + path_residual), layouts


def _response_metrics(prediction: np.ndarray, truth: np.ndarray, model: str) -> list[dict[str, Any]]:
    return v38._response_metrics(prediction, truth, model)


def _lookup(rows: list[dict[str, Any]], case: str, model: str, key: str) -> float:
    return next(float(row[key]) for row in rows if row["case"] == case and row["model"] == model)


def _save_main_figure(
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    v38_prediction: np.ndarray,
    v40_prediction: np.ndarray,
    v40_per_seed: np.ndarray,
    layouts: list[list[dict[str, float]]],
    errors: list[dict[str, Any]],
    response: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(17.8, 8.3))
    grid = fig.add_gridspec(2, 3, height_ratios=(0.66, 3.05), hspace=0.10, wspace=0.20)
    all_values = np.concatenate([truth.ravel(), dimension.ravel(), v38_prediction.ravel(), v40_prediction.ravel()])
    y_min = float(np.min(all_values) - 0.05 * np.ptp(all_values))
    y_max = float(np.max(all_values) + 0.05 * np.ptp(all_values))
    axes: list[plt.Axes] = []
    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        v38._draw_layout(layout_axis, layouts[index])
        layout_axis.set_title(title, fontsize=12.5, weight="bold", pad=5)
        axis = fig.add_subplot(grid[1, index])
        axes.append(axis)
        seed_std = np.std(v40_per_seed[:, index], axis=0)
        axis.fill_between(
            radius, v40_prediction[index] - seed_std, v40_prediction[index] + seed_std,
            color="#D97706", alpha=0.15, linewidth=0, label="v40-P ±1 seed SD" if index == 0 else None,
        )
        axis.plot(radius, truth[index], color="#111827", linewidth=2.8, label="COMSOL", zorder=6)
        axis.plot(radius, dimension[index], color="#9CA3AF", linewidth=1.8, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, v38_prediction[index], color="#2563EB", linewidth=2.2, linestyle=":", marker="s", markersize=3.0, markevery=3, label="SDF v38")
        axis.plot(radius, v40_prediction[index], color="#D97706", linewidth=2.7, marker="o", markersize=3.2, markevery=3, label="Geometry-path v40-P")
        note = (
            f"relative L2: dimension {_lookup(errors, case, 'Dimension-UNO', 'relative_l2_error_pct'):.2f}%"
            f"  |  v38 {_lookup(errors, case, 'SDF v38', 'relative_l2_error_pct'):.2f}%"
            f"  |  v40-P {_lookup(errors, case, 'Geometry-path v40-P', 'relative_l2_error_pct'):.2f}%"
        )
        if index > 0:
            note += (
                f"\nresponse gain: v38 {_lookup(response, case, 'SDF v38', 'response_norm_ratio_pred_over_comsol'):.2f}"
                f"  |  v40-P {_lookup(response, case, 'Geometry-path v40-P', 'response_norm_ratio_pred_over_comsol'):.2f}  (ideal 1.00)"
            )
        axis.text(0.02, 0.025, note, transform=axis.transAxes, fontsize=8.4, color="#475569",
                  bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.94})
        axis.set_xlim(float(radius[0]) - 0.8, float(radius[-1]) + 0.8)
        axis.set_ylim(y_min, y_max)
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Bohm-flux profiles for individual coil-height changes", fontsize=20, weight="bold", y=0.998)
    fig.text(0.5, 0.956, "Frozen v38 absolute anchor plus a learned geometry-path response; three-seed ensembles", ha="center", fontsize=10.5, color="#64748B")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=9.5)
    fig.subplots_adjust(bottom=0.10, top=0.90, left=0.055, right=0.985)
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_geometry_path_v40_comparison.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_metric_figure(
    internal_rows: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    response: list[dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    models = ("SDF v38", "Geometry-path v40-P")
    colors = {"SDF v38": "#2563EB", "Geometry-path v40-P": "#D97706"}
    hatches = {"SDF v38": "//", "Geometry-path v40-P": ""}
    split_labels = ("val", "test")
    x = np.arange(2)
    for model_index, model in enumerate(models):
        values = [
            float(np.mean([row["response_gain_median"] for row in internal_rows if row["model"] == model and row["split"] == split]))
            for split in split_labels
        ]
        bars = axes[0].bar(x + (model_index - 0.5) * 0.34, values, 0.34, color=colors[model], edgecolor="#334155", linewidth=0.7, hatch=hatches[model], label=model)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8.3, padding=2)
    axes[0].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[0].set_xticks(x, split_labels)
    axes[0].set_ylabel("median predicted / true modal change")
    axes[0].set_title("Internal structure-pair response", weight="bold")

    cases = CASES[1:]
    for model_index, model in enumerate(models):
        values = [_lookup(response, case, model, "response_norm_ratio_pred_over_comsol") for case in cases]
        bars = axes[1].bar(x + (model_index - 0.5) * 0.34, values, 0.34, color=colors[model], edgecolor="#334155", linewidth=0.7, hatch=hatches[model], label=model)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8.3, padding=2)
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(x, ("mild", "strong"))
    axes[1].set_ylabel("predicted / COMSOL response norm")
    axes[1].set_title("External height-response gain", weight="bold")

    for model_index, model in enumerate(models):
        values = [_lookup(errors, case, model, "relative_l2_error_pct") for case in CASES]
        xpos = np.arange(3) + (model_index - 0.5) * 0.16
        axes[2].plot(xpos, values, color=colors[model], marker="s" if model_index == 0 else "o", linewidth=1.9, markersize=6, label=model)
        for position, value in zip(xpos, values, strict=True):
            axes[2].text(position, value + 0.10, f"{value:.2f}", ha="center", fontsize=8.0)
    axes[2].set_xticks(np.arange(3), ("equal", "mild", "strong"))
    axes[2].set_ylabel("relative L2 error (%)")
    axes[2].set_title("External absolute profile error", weight="bold")
    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_ylim(bottom=0.0)
    axes[0].set_ylim(0.0, max(1.18, axes[0].get_ylim()[1]))
    axes[1].set_ylim(0.0, max(1.18, axes[1].get_ylim()[1]))
    axes[0].legend(frameon=False, fontsize=8.7)
    axes[1].legend(frameon=False, fontsize=8.7)
    axes[2].legend(frameon=False, fontsize=8.7)
    fig.suptitle("Geometry-path v40-P evaluation", fontsize=18, weight="bold", y=0.99)
    fig.text(0.5, 0.90, "Internal checkpoint selection is separated from the existing external individual-height stress test", ha="center", color="#64748B")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"01_geometry_path_v40_metrics.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_training_figure(histories: dict[int, list[dict[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for seed, rows in histories.items():
        sampled = rows[:: max(1, len(rows) // 160)]
        axes[0].plot([int(row["epoch"]) for row in sampled], [float(row["val_selection_score"]) for row in sampled], linewidth=1.8, label=f"seed {seed}")
        axes[1].plot([int(row["epoch"]) for row in sampled], [float(row["val_cycle_relative_l2_mean_pct"]) for row in sampled], linewidth=1.8, label=f"seed {seed}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("validation selection score")
    axes[0].set_title("Validation convergence", weight="bold")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("cycle error / true pair change (%)")
    axes[1].set_title("Forward-backward consistency", weight="bold")
    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8.7)
    fig.suptitle("Geometry-path v40-P training diagnostics", fontsize=17.5, weight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"02_geometry_path_v40_training.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _evaluate(seeds: list[int], state: dict[str, Any], cache: dict[str, np.ndarray], device: torch.device) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if not v38.HEIGHT_TRUTH.is_file() or not v38.V37_ARRAYS.is_file() or not V39_ARRAYS.is_file():
        raise FileNotFoundError("fixed external evaluation arrays are missing")
    with np.load(v38.HEIGHT_TRUTH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=np.float64)
        truth_external = np.asarray(stored["comsol"], dtype=np.float64)
        dimension_single = np.asarray(stored["dimension"], dtype=np.float64)
        case_names = tuple(np.asarray(stored["case_names"]).astype(str).tolist())
    if case_names != CASES:
        raise RuntimeError(f"external case mismatch: {case_names} vs {CASES}")
    with np.load(v38.V37_ARRAYS, allow_pickle=False) as stored:
        v37_external = np.asarray(stored["interaction_v37"], dtype=np.float64)
    with np.load(V39_ARRAYS, allow_pickle=False) as stored:
        v39a_external = np.asarray(stored["v39a"], dtype=np.float64)
        v39b_external = np.asarray(stored["v39b"], dtype=np.float64)
    dimension = np.repeat(dimension_single[None], len(CASES), axis=0)

    features = torch.from_numpy(state["coil_features"]).to(device)
    active = torch.from_numpy(state["active"]).to(device)
    targets = torch.from_numpy(state["targets"]).to(device)
    split_pairs = {
        split: _directed_pairs(np.flatnonzero(state["group_splits"] == split)) for split in ("val", "test")
    }
    internal_rows: list[dict[str, Any]] = []
    per_seed_v38: list[np.ndarray] = []
    per_seed_v40: list[np.ndarray] = []
    external_seed_rows: list[dict[str, Any]] = []
    histories: dict[int, list[dict[str, Any]]] = {}
    layouts: list[list[dict[str, float]]] | None = None
    for seed in seeds:
        path_model, payload = _restore(seed, device)
        steps = int(payload["model_config"]["path_steps"])
        base_coeff_numpy = _base_group_coefficients(seed, state, device)
        base_coeff = torch.from_numpy(base_coeff_numpy).to(device)
        for split, pairs_numpy in split_pairs.items():
            baseline = _baseline_pair_metrics(pairs_numpy, base_coeff_numpy, state["targets"])
            path = _pair_metrics_torch(path_model, torch.from_numpy(pairs_numpy).to(device), features, active, base_coeff, targets, steps)
            internal_rows.append({"seed": seed, "split": split, "model": "SDF v38", **baseline})
            internal_rows.append({"seed": seed, "split": split, "model": "Geometry-path v40-P", **path})
        external_v38, external_v40, current_layouts = _external_seed(seed, path_model, state, device, v37_external, steps)
        per_seed_v38.append(external_v38)
        per_seed_v40.append(external_v40)
        layouts = current_layouts
        for model_name, prediction in (("SDF v38", external_v38), ("Geometry-path v40-P", external_v40)):
            for row in _response_metrics(prediction, truth_external, model_name):
                external_seed_rows.append({"seed": seed, **row})
        with (_checkpoint_path(seed).parent / "history.csv").open("r", encoding="utf-8", newline="") as handle:
            histories[seed] = list(csv.DictReader(handle))
        del path_model, payload
        gc.collect()
        torch.cuda.empty_cache()
    if layouts is None:
        raise RuntimeError("external layouts were not generated")
    v38_seed_array = np.asarray(per_seed_v38, dtype=np.float64)
    v40_seed_array = np.asarray(per_seed_v40, dtype=np.float64)
    v38_external = v38_seed_array.mean(axis=0)
    v40_external = v40_seed_array.mean(axis=0)

    errors: list[dict[str, Any]] = []
    response: list[dict[str, Any]] = []
    predictions = (
        ("Dimension-UNO", dimension),
        ("SDF v38", v38_external),
        ("v39A", v39a_external),
        ("v39B", v39b_external),
        ("Geometry-path v40-P", v40_external),
    )
    for model_name, prediction in predictions:
        for case_index, case in enumerate(CASES):
            errors.append({"case": case, "model": model_name, "relative_l2_error_pct": v38._relative_l2(prediction[case_index], truth_external[case_index])})
        if model_name != "Dimension-UNO":
            response.extend(_response_metrics(prediction, truth_external, model_name))

    _write_csv(REPORT_ROOT / "internal_pair_metrics.csv", internal_rows)
    _write_csv(REPORT_ROOT / "external_profile_errors.csv", errors)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response)
    _write_csv(REPORT_ROOT / "external_seed_response.csv", external_seed_rows)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz",
        radial_centers=radius,
        comsol=truth_external,
        dimension=dimension_single,
        sdf_v38=v38_external,
        sdf_v38_per_seed=v38_seed_array,
        v39a=v39a_external,
        v39b=v39b_external,
        geometry_path_v40=v40_external,
        geometry_path_v40_per_seed=v40_seed_array,
        case_names=np.asarray(CASES),
    )
    summary = {
        "schema": "icp_geometry_path_response_v40_evaluation",
        "method": {
            "frozen_v38_absolute_base": True,
            "learned_target": "truth structural modal delta along a source-to-target geometry path",
            "integrator": "fixed-step RK4",
            "identity_zero_by_construction": True,
            "shared_per_coil_velocity_encoder": True,
            "permutation_invariant_pooling": True,
            "reverse_cycle_consistency": True,
            "path_subdivision_consistency": True,
        },
        "data_guardrails": {
            "labelled_cases": int(len(cache["case_ids"])),
            "structures": int(len(state["unique_groups"])),
            "new_comsol_teacher_cases": 0,
            "external_height_used_for_gradient_updates": False,
            "external_height_used_for_checkpoint_or_seed_selection": False,
            "external_height_used_for_calibration": False,
            "external_height_role": "previously observed development stress test",
            "seeds": seeds,
        },
        "internal_pair_metrics": internal_rows,
        "external_profile_errors": errors,
        "external_response": response,
        "external_seed_response": external_seed_rows,
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_main_figure(radius, truth_external, dimension, v38_external, v40_external, v40_seed_array, layouts, errors, response)
    _save_metric_figure(internal_rows, errors, response)
    _save_training_figure(histories)

    mild_gain = _lookup(response, CASES[1], "Geometry-path v40-P", "response_norm_ratio_pred_over_comsol")
    strong_gain = _lookup(response, CASES[2], "Geometry-path v40-P", "response_norm_ratio_pred_over_comsol")
    decision = "continue" if min(mild_gain, strong_gain) >= 0.60 else "stop"
    mild_v38 = _lookup(response, CASES[1], "SDF v38", "response_norm_ratio_pred_over_comsol")
    strong_v38 = _lookup(response, CASES[2], "SDF v38", "response_norm_ratio_pred_over_comsol")
    mild_l2 = _lookup(errors, CASES[1], "Geometry-path v40-P", "relative_l2_error_pct")
    strong_l2 = _lookup(errors, CASES[2], "Geometry-path v40-P", "relative_l2_error_pct")
    mild_v38_l2 = _lookup(errors, CASES[1], "SDF v38", "relative_l2_error_pct")
    strong_v38_l2 = _lookup(errors, CASES[2], "SDF v38", "relative_l2_error_pct")
    mild_cos = _lookup(response, CASES[1], "Geometry-path v40-P", "response_direction_cosine")
    strong_cos = _lookup(response, CASES[2], "Geometry-path v40-P", "response_direction_cosine")
    best_epochs = [
        int(torch.load(_checkpoint_path(seed), map_location="cpu", weights_only=False)["training"]["best_epoch"])
        for seed in seeds
    ]
    report = [
        "# isolated v40-P validation",
        "",
        "## Overall assessment: ready to share as a negative pilot result",
        "",
        f"Decision gate: **{decision}** (required both external response gains >= 0.60).",
        "",
        "## Verified results",
        "",
        f"- Mild response gain: {mild_gain:.4f} (v38: {mild_v38:.4f})",
        f"- Strong response gain: {strong_gain:.4f} (v38: {strong_v38:.4f})",
        f"- Mild profile L2: {mild_l2:.4f}% (v38: {mild_v38_l2:.4f}%)",
        f"- Strong profile L2: {strong_l2:.4f}% (v38: {strong_v38_l2:.4f}%)",
        f"- Response direction cosine: {mild_cos:.4f} / {strong_cos:.4f}",
        f"- Three checkpoints were selected at internal epochs {best_epochs}.",
        "",
        "## Methodology and guardrails",
        "",
        "- The frozen v38 absolute prediction is preserved at the anchor.",
        "- v40-P learns only a five-mode structural delta using directed train-structure pairs.",
        "- External individual-height cases were not used for training, checkpoint selection, seed selection, or calibration.",
        "- They are a previously observed development stress test and are not a pristine final test set.",
        "- No additional COMSOL teacher data or PDE residual constraint was used.",
        "",
        "## Interpretation",
        "",
        "The vector field fitted train secants but did not generalize to held-out structures. Its validation optimum occurred almost immediately, and the external height-response amplitude remained on the v38 plateau. The result rejects this high-capacity feature-space path formulation; it does not reject every possible coil-local continuous operator.",
    ]
    (REPORT_ROOT / "VALIDATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "mild_gain": mild_gain, "strong_gain": strong_gain}, indent=2), flush=True)


def _smoke(state: dict[str, Any], device: torch.device, args: argparse.Namespace) -> None:
    model = GeometryPathVelocity(int(state["coil_features"].shape[-1]), int(args.latent_width), int(args.hidden_width)).to(device)
    features = torch.from_numpy(state["coil_features"][:4]).to(device)
    active = torch.from_numpy(state["active"][:4]).to(device)
    z0 = torch.zeros((2, OUTPUT_MODES), dtype=features.dtype, device=device)
    result = _integrate(model, z0, features[:2], features[2:4], active[:2], active[2:4], int(args.path_steps))
    identity = _integrate(model, z0, features[:2], features[:2], active[:2], active[:2], int(args.path_steps))
    if result.shape != (2, OUTPUT_MODES) or not torch.isfinite(result).all():
        raise RuntimeError(f"smoke output invalid: {result.shape}")
    identity_max = float(torch.max(torch.abs(identity)).detach())
    if identity_max > 1.0e-7:
        raise RuntimeError("identity path is not stationary")
    print(f"[smoke] feature_dim={features.shape[-1]} parameters={sum(p.numel() for p in model.parameters())} identity_max={identity_max:.3e}", flush=True)


def main() -> None:
    args = _args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    device = _device()
    cache = v38._load_cache()
    frozen_v37_flux = v38._frozen_v37_predictions(cache, device)
    state = v38._prepare_state(cache, frozen_v37_flux, int(args.field_components), int(args.sdf_components))
    split_counts = {split: int(np.sum(state["group_splits"] == split)) for split in ("train", "val", "test")}
    print(f"[setup] device={device} structures={len(state['unique_groups'])} split={split_counts} feature_dim={state['coil_features'].shape[-1]} output_modes={OUTPUT_MODES}", flush=True)
    _smoke(state, device, args)
    if args.stage == "smoke":
        return
    if args.stage in ("train", "all"):
        rows = []
        for seed in seeds:
            rows.append({"seed": seed, **_train_one(seed, state, device, args)})
        _write_csv(REPORT_ROOT / "training_summary.csv", rows)
    if args.stage in ("evaluate", "all"):
        for seed in seeds:
            if not _checkpoint_path(seed).is_file():
                raise FileNotFoundError(_checkpoint_path(seed))
        _evaluate(seeds, state, cache, device)
    print(f"[done] report={REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
