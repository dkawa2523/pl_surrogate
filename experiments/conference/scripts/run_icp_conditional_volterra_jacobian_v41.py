#!/usr/bin/env python3
"""Train and evaluate the isolated conditional Volterra--Jacobian v41 pilot.

This script is intentionally independent of the production UNO pipeline.  It
keeps the frozen v38 external anchor and learns only a structural response from
the existing 359 labelled cases.  The response is hard-factorized into a
shared single-coil term and a low-rank symmetric pair term.  Operating-condition
effects are estimated with structure-group cross-fitting; the external height
cases are opened only after all checkpoints are selected internally.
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
from experiments.conference.scripts import run_icp_response_preserving_operator_v35 as v35  # noqa: E402
from experiments.conference.scripts import run_icp_shared_coil_lowrank_v38 as v38  # noqa: E402


RUN_ROOT = ROOT / "runs/icp_conditional_volterra_jacobian_v41"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_conditional_volterra_jacobian_v41"
SEEDS = (411, 823, 1237)
CASES = v38.CASES
CASE_TITLES = v38.CASE_TITLES
OUTPUT_MODES = v38.OUTPUT_MODES
CONDITION_COLUMNS = np.asarray([0, 1, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "evaluate", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--variant", choices=("k1", "cvj"), default="cvj")
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--patience", type=int, default=220)
    parser.add_argument("--learning-rate", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=7.5e-3)
    parser.add_argument("--field-components", type=int, default=96)
    parser.add_argument("--sdf-components", type=int, default=24)
    parser.add_argument("--source-width", type=int, default=48)
    parser.add_argument("--volterra-rank", type=int, default=20)
    parser.add_argument("--condition-width", type=int, default=24)
    parser.add_argument("--pair-weight", type=float, default=0.55)
    parser.add_argument("--crossfit-folds", type=int, default=5)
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


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float = 3.0e-2) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    gram = x.T @ x + float(penalty) * np.eye(x.shape[1], dtype=np.float64)
    return np.linalg.solve(gram, x.T @ y)


def _within_group_condition_weights(
    condition: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    allowed_groups: set[str],
    penalty: float = 3.0e-2,
) -> np.ndarray:
    x_rows: list[np.ndarray] = []
    y_rows: list[np.ndarray] = []
    for group in sorted(allowed_groups):
        indices = np.flatnonzero(groups == group)
        if len(indices) < 2:
            continue
        x = condition[indices]
        y = targets[indices]
        x_rows.append(x - x.mean(axis=0, keepdims=True))
        y_rows.append(y - y.mean(axis=0, keepdims=True))
    if not x_rows:
        raise RuntimeError("condition fixed-effect fit has no within-group rows")
    return _ridge(np.concatenate(x_rows), np.concatenate(y_rows), penalty)


def _crossfit_condition_effect(
    condition: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    splits: np.ndarray,
    folds: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_groups = sorted(np.unique(groups[splits == "train"]).tolist())
    if len(train_groups) < folds + 1:
        raise RuntimeError(f"not enough train groups for {folds}-fold cross-fit")
    full_weights = _within_group_condition_weights(
        condition, targets, groups, set(train_groups)
    )
    effect = condition @ full_weights
    fold_rows: list[dict[str, Any]] = []
    for fold in range(folds):
        held = {group for index, group in enumerate(train_groups) if index % folds == fold}
        fitted = set(train_groups) - held
        weights = _within_group_condition_weights(condition, targets, groups, fitted)
        held_indices = np.flatnonzero(np.isin(groups, list(held)))
        effect[held_indices] = condition[held_indices] @ weights
        within_truth: list[np.ndarray] = []
        within_pred: list[np.ndarray] = []
        for group in sorted(held):
            indices = np.flatnonzero(groups == group)
            truth = targets[indices] - targets[indices].mean(axis=0, keepdims=True)
            pred = effect[indices] - effect[indices].mean(axis=0, keepdims=True)
            within_truth.append(truth)
            within_pred.append(pred)
        truth_all = np.concatenate(within_truth)
        pred_all = np.concatenate(within_pred)
        fold_rows.append(
            {
                "fold": fold,
                "held_structure_count": len(held),
                "within_rmse": float(np.sqrt(np.mean(np.square(pred_all - truth_all)))),
                "within_truth_rms": float(np.sqrt(np.mean(np.square(truth_all)))),
            }
        )
    diagnostics = {
        "folds": folds,
        "condition_columns": CONDITION_COLUMNS.tolist(),
        "train_structure_count": len(train_groups),
        "folds_detail": fold_rows,
        "full_weight_norm": float(np.linalg.norm(full_weights)),
    }
    return effect.astype(np.float32), full_weights.astype(np.float32), diagnostics


def _source_moments(fields: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Generic full-volume location/spread moments for every field channel."""

    values = np.asarray(fields, dtype=np.float64)
    h, w = values.shape[-2:]
    z_grid = np.linspace(-1.0, 1.0, h, dtype=np.float64)[:, None]
    r_grid = np.linspace(-1.0, 1.0, w, dtype=np.float64)[None, :]
    feature_rows: list[np.ndarray] = []
    for channel in range(values.shape[2]):
        magnitude = np.abs(values[:, :, channel])
        total = magnitude.sum(axis=(-2, -1)) + 1.0e-12
        mean_r = (magnitude * r_grid).sum(axis=(-2, -1)) / total
        mean_z = (magnitude * z_grid).sum(axis=(-2, -1)) / total
        var_r = (magnitude * np.square(r_grid - mean_r[..., None, None])).sum(axis=(-2, -1)) / total
        var_z = (magnitude * np.square(z_grid - mean_z[..., None, None])).sum(axis=(-2, -1)) / total
        signed = values[:, :, channel].sum(axis=(-2, -1)) / total
        peak = magnitude.max(axis=(-2, -1))
        feature_rows.extend([np.log1p(total), mean_r, mean_z, var_r, var_z, signed, np.log1p(peak)])
    result = np.stack(feature_rows, axis=-1).astype(np.float32)
    result[~active] = 0.0
    return result


def _prepare_state(
    cache: dict[str, np.ndarray],
    frozen_v37_flux: np.ndarray,
    field_components: int,
    sdf_components: int,
    crossfit_folds: int,
) -> dict[str, Any]:
    base = v38._prepare_state(cache, frozen_v37_flux, field_components, sdf_components)
    groups = np.asarray(base["groups_case"]).astype(str)
    splits = np.asarray(base["splits_case"]).astype(str)
    representatives = np.asarray(base["representatives"], dtype=np.int64)

    residual = np.asarray(base["log_flux"], dtype=np.float64) - np.asarray(
        base["baseline_log_flux"], dtype=np.float64
    )
    target_coeff = (
        (residual - np.asarray(base["pod_mean"], dtype=np.float64)[None])
        @ np.asarray(base["output_components"], dtype=np.float64).T
    ) / np.asarray(base["coefficient_std"], dtype=np.float64)[None]

    condition = np.asarray(base["condition"], dtype=np.float32)[:, CONDITION_COLUMNS]
    condition_effect, condition_weights, condition_diagnostics = _crossfit_condition_effect(
        condition,
        target_coeff,
        groups,
        splits,
        int(crossfit_folds),
    )
    structural_target = (target_coeff - condition_effect).astype(np.float32)

    per_coil_raw = np.asarray(cache["per_coil_vacuum_fields"], dtype=np.float32)
    normalized = np.arcsinh(
        per_coil_raw
        / np.asarray(base["per_coil_scale"], dtype=np.float32)[None, None, :, None, None]
    ).astype(np.float32)
    group_fields = normalized[representatives]
    active = np.asarray(base["active"], dtype=bool)
    field_scores = v38._pca_scores(group_fields, base["field_pca"]).reshape(
        len(representatives), 6, -1
    )
    moments = _source_moments(group_fields, active)
    train_group = np.asarray(base["group_splits"]).astype(str) == "train"
    moment_train = moments[train_group][active[train_group]]
    moment_mean = moment_train.mean(axis=0)
    moment_std = moment_train.std(axis=0)
    moment_std[moment_std < 1.0e-6] = 1.0
    moments = (moments - moment_mean[None, None]) / moment_std[None, None]
    moments[~active] = 0.0
    source_features = np.concatenate([field_scores, moments], axis=2).astype(np.float32)
    source_features[~active] = 0.0

    group_to_index = base["group_to_index"]
    case_group_index = np.asarray([group_to_index[group] for group in groups], dtype=np.int64)
    full_condition_effect = condition @ condition_weights
    return {
        **base,
        "condition_selected": condition,
        "condition_weights": condition_weights,
        "condition_effect_crossfit": condition_effect,
        "condition_effect_full": full_condition_effect.astype(np.float32),
        "condition_diagnostics": condition_diagnostics,
        "target_coeff_case": target_coeff.astype(np.float32),
        "structural_target": structural_target,
        "source_features": source_features,
        "source_moment_mean": moment_mean.astype(np.float32),
        "source_moment_std": moment_std.astype(np.float32),
        "case_group_index": case_group_index,
    }


class ConditionalVolterraJacobian(nn.Module):
    """Permutation-invariant K1 + low-rank K2 response operator."""

    def __init__(
        self,
        source_dim: int,
        condition_dim: int,
        source_width: int,
        rank: int,
        condition_width: int,
        use_pair: bool,
        use_condition_gate: bool,
    ) -> None:
        super().__init__()
        self.use_pair = bool(use_pair)
        self.use_condition_gate = bool(use_condition_gate)
        self.source_encoder = nn.Sequential(
            nn.Linear(source_dim, source_width),
            nn.SiLU(),
            nn.LayerNorm(source_width),
            nn.Linear(source_width, rank),
        )
        self.single_out = nn.Linear(rank, OUTPUT_MODES, bias=False)
        self.condition_encoder = nn.Sequential(
            nn.Linear(condition_dim, condition_width),
            nn.SiLU(),
            nn.Linear(condition_width, 2 * rank),
        )
        if self.use_pair:
            self.pair_source = nn.Sequential(
                nn.Linear(source_dim, source_width),
                nn.SiLU(),
                nn.Linear(source_width, rank),
            )
            self.pair_out = nn.Linear(rank, OUTPUT_MODES, bias=False)
        self.bias = nn.Parameter(torch.zeros(OUTPUT_MODES))

    def forward(
        self,
        group_sources: torch.Tensor,
        group_active: torch.Tensor,
        case_group_index: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        sources = group_sources[case_group_index]
        active = group_active[case_group_index]
        mask = active[:, :, None].to(sources.dtype)
        count = mask.sum(dim=1).clamp_min(1.0)
        condition_gates = self.condition_encoder(condition)
        gate_single, gate_pair = torch.chunk(condition_gates, 2, dim=1)
        if self.use_condition_gate:
            gate_single = 1.0 + 0.35 * torch.tanh(gate_single)
            gate_pair = 1.0 + 0.35 * torch.tanh(gate_pair)
        else:
            gate_single = torch.ones_like(gate_single)
            gate_pair = torch.ones_like(gate_pair)

        single_each = self.source_encoder(sources)
        single = (single_each * mask).sum(dim=1) / torch.sqrt(count)
        output = self.bias[None] + self.single_out(single * gate_single)

        if self.use_pair:
            q = self.pair_source(sources) * mask
            summed = q.sum(dim=1)
            pair = 0.5 * (torch.square(summed) - torch.square(q).sum(dim=1))
            pair_count = (count * (count - 1.0) / 2.0).clamp_min(1.0)
            pair = pair / torch.sqrt(pair_count)
            output = output + self.pair_out(pair * gate_pair)
        return output


def _pair_loss(prediction: torch.Tensor, target: torch.Tensor, group_index: torch.Tensor) -> torch.Tensor:
    unique_groups = torch.unique(group_index, sorted=True)
    pred_group = torch.stack([prediction[group_index == group].mean(dim=0) for group in unique_groups])
    target_group = torch.stack([target[group_index == group].mean(dim=0) for group in unique_groups])
    error = pred_group - target_group
    centered = error - error.mean(dim=0, keepdim=True)
    return 2.0 * torch.mean(torch.square(centered))


def _variant_config(variant: str) -> tuple[bool, bool]:
    if variant == "k1":
        return False, False
    if variant == "cvj":
        return True, True
    raise ValueError(variant)


def _checkpoint_path(variant: str, seed: int) -> Path:
    return RUN_ROOT / variant / f"seed_{seed}" / "best.pt"


def _train_one(
    variant: str,
    seed: int,
    state: dict[str, Any],
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    _seed(seed)
    run_dir = _checkpoint_path(variant, seed).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    sources = torch.from_numpy(state["source_features"]).to(device)
    active = torch.from_numpy(state["active"]).to(device)
    conditions = torch.from_numpy(state["condition_selected"]).to(device)
    targets = torch.from_numpy(state["structural_target"]).to(device)
    case_groups = torch.from_numpy(state["case_group_index"]).to(device)
    train_indices = torch.from_numpy(np.flatnonzero(state["splits_case"] == "train")).to(device)
    val_indices = torch.from_numpy(np.flatnonzero(state["splits_case"] == "val")).to(device)
    use_pair, use_gate = _variant_config(variant)
    model = ConditionalVolterraJacobian(
        source_dim=int(sources.shape[-1]),
        condition_dim=int(conditions.shape[-1]),
        source_width=int(args.source_width),
        rank=int(args.volterra_rank),
        condition_width=int(args.condition_width),
        use_pair=use_pair,
        use_condition_gate=use_gate,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
    best_score = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale = 0
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred_train = model(
            sources,
            active,
            case_groups[train_indices],
            conditions[train_indices],
        )
        absolute = F.smooth_l1_loss(pred_train, targets[train_indices], beta=0.35)
        pair = _pair_loss(pred_train, targets[train_indices], case_groups[train_indices])
        loss = absolute + float(args.pair_weight) * pair
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(
                sources,
                active,
                case_groups[val_indices],
                conditions[val_indices],
            )
            val_absolute = F.mse_loss(pred_val, targets[val_indices])
            val_pair = _pair_loss(pred_val, targets[val_indices], case_groups[val_indices])
            val_score = float((val_absolute + float(args.pair_weight) * val_pair).item())
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.item()),
                "train_absolute": float(absolute.item()),
                "train_pair": float(pair.item()),
                "val_selection_score": val_score,
                "val_absolute": float(val_absolute.item()),
                "val_pair": float(val_pair.item()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )
        if val_score < best_score - 1.0e-6:
            best_score = val_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 100 == 0 or stale >= int(args.patience):
            print(
                f"[{variant} seed={seed}] epoch={epoch:04d} train={float(loss.item()):.5f} "
                f"val={val_score:.5f} best={best_score:.5f}@{best_epoch}",
                flush=True,
            )
        if stale >= int(args.patience):
            break
    if best_state is None:
        raise RuntimeError(f"no checkpoint: {variant} seed={seed}")
    payload = {
        "schema": "icp_conditional_volterra_jacobian_v41",
        "variant": variant,
        "seed": seed,
        "model_state": best_state,
        "model_config": {
            "source_dim": int(sources.shape[-1]),
            "condition_dim": int(conditions.shape[-1]),
            "source_width": int(args.source_width),
            "rank": int(args.volterra_rank),
            "condition_width": int(args.condition_width),
            "use_pair": use_pair,
            "use_condition_gate": use_gate,
            "output_modes": OUTPUT_MODES,
        },
        "training": {
            "best_epoch": best_epoch,
            "best_val_selection_score": best_score,
            "elapsed_seconds": time.time() - started,
            "external_height_used_for_training": False,
            "external_height_used_for_checkpoint_selection": False,
        },
    }
    torch.save(payload, _checkpoint_path(variant, seed))
    _write_csv(run_dir / "history.csv", history)
    return payload["training"]


def _restore(
    variant: str,
    seed: int,
    device: torch.device,
) -> tuple[ConditionalVolterraJacobian, dict[str, Any]]:
    payload = torch.load(_checkpoint_path(variant, seed), map_location=device, weights_only=False)
    cfg = payload["model_config"]
    model = ConditionalVolterraJacobian(
        source_dim=int(cfg["source_dim"]),
        condition_dim=int(cfg["condition_dim"]),
        source_width=int(cfg["source_width"]),
        rank=int(cfg["rank"]),
        condition_width=int(cfg["condition_width"]),
        use_pair=bool(cfg["use_pair"]),
        use_condition_gate=bool(cfg["use_condition_gate"]),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


@torch.no_grad()
def _predict_cases(
    model: ConditionalVolterraJacobian,
    state: dict[str, Any],
    device: torch.device,
) -> np.ndarray:
    return model(
        torch.from_numpy(state["source_features"]).to(device),
        torch.from_numpy(state["active"]).to(device),
        torch.from_numpy(state["case_group_index"]).to(device),
        torch.from_numpy(state["condition_selected"]).to(device),
    ).cpu().numpy()


def _decode_coefficients(coefficients: np.ndarray, state: dict[str, Any], include_mean: bool = True) -> np.ndarray:
    coefficients = np.asarray(coefficients, dtype=np.float64) * np.asarray(
        state["coefficient_std"], dtype=np.float64
    )[None]
    decoded = coefficients @ np.asarray(state["output_components"], dtype=np.float64)
    if include_mean:
        decoded = decoded + np.asarray(state["pod_mean"], dtype=np.float64)[None]
    return decoded


def _external_sources(
    state: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, float]]]]:
    raw_state = {
        "condition_mean": state["condition_mean"],
        "condition_std": state["condition_std"],
        "vacuum_scale": state["vacuum_scale"],
    }
    coils, _, condition_full, _, layouts, _ = height_v34._raw_inputs(raw_state)
    fields = v35._external_per_coil_vacuum(layouts, state["per_coil_scale"])
    active = np.sum(np.abs(coils[:, :, 1]), axis=(2, 3)) > 0.5
    field_scores = v38._pca_scores(fields, state["field_pca"]).reshape(len(CASES), 6, -1)
    moments = _source_moments(fields, active)
    moments = (
        moments - state["source_moment_mean"][None, None]
    ) / state["source_moment_std"][None, None]
    moments[~active] = 0.0
    source = np.concatenate([field_scores, moments], axis=2).astype(np.float32)
    source[~active] = 0.0
    condition = np.asarray(condition_full, dtype=np.float32)[:, CONDITION_COLUMNS]
    return source, active, condition, layouts


@torch.no_grad()
def _external_seed(
    model: ConditionalVolterraJacobian,
    state: dict[str, Any],
    device: torch.device,
    v38_external: np.ndarray,
    v37_external: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[list[dict[str, float]]]]:
    source, active, condition, layouts = _external_sources(state)
    indices = np.arange(len(CASES), dtype=np.int64)
    coeff = model(
        torch.from_numpy(source).to(device),
        torch.from_numpy(active).to(device),
        torch.from_numpy(indices).to(device),
        torch.from_numpy(condition).to(device),
    ).cpu().numpy()
    delta = coeff - coeff[0:1]
    delta_log = _decode_coefficients(delta, state, include_mean=False)
    anchor_log = np.log(np.maximum(np.asarray(v38_external[0], dtype=np.float64), 1.0e-30))
    v37_log = np.log(np.maximum(np.asarray(v37_external, dtype=np.float64), 1.0e-30))
    v37_delta_log = v37_log - v37_log[0:1]
    prediction = np.exp(anchor_log[None] + v37_delta_log + delta_log)
    # Avoid reporting a false anchor failure caused only by exp(log(x)) roundoff.
    prediction[0] = np.asarray(v38_external[0], dtype=np.float64)
    return prediction, coeff, layouts


def _group_mean(values: np.ndarray, group_indices: np.ndarray, group_count: int) -> np.ndarray:
    return np.asarray([values[group_indices == index].mean(axis=0) for index in range(group_count)])


def _pair_rows(
    seed: int,
    split: str,
    prediction_coeff: np.ndarray,
    state: dict[str, Any],
    model_name: str,
) -> list[dict[str, Any]]:
    full_coeff = prediction_coeff + np.asarray(state["condition_effect_full"], dtype=np.float64)
    group_pred_coeff = _group_mean(full_coeff, state["case_group_index"], len(state["unique_groups"]))
    predicted_residual = _decode_coefficients(group_pred_coeff, state)
    group_indices = np.flatnonzero(state["group_splits"] == split)
    rows: list[dict[str, Any]] = []
    for left_pos, left in enumerate(group_indices):
        for right in group_indices[left_pos + 1 :]:
            predicted_delta = predicted_residual[right] - predicted_residual[left]
            truth_delta = np.asarray(state["group_residual"][right] - state["group_residual"][left], dtype=np.float64)
            pred_norm = float(np.linalg.norm(predicted_delta))
            truth_norm = float(np.linalg.norm(truth_delta))
            rows.append(
                {
                    "seed": seed,
                    "split": split,
                    "model": model_name,
                    "left_group": str(state["unique_groups"][left]),
                    "right_group": str(state["unique_groups"][right]),
                    "response_gain": pred_norm / max(truth_norm, 1.0e-30),
                    "direction_cosine": float(
                        np.dot(predicted_delta, truth_delta) / max(pred_norm * truth_norm, 1.0e-30)
                    ),
                    "delta_relative_l2_pct": 100.0 * float(
                        np.linalg.norm(predicted_delta - truth_delta) / max(truth_norm, 1.0e-30)
                    ),
                }
            )
    return rows


def _internal_rows(
    seed: int,
    prediction_coeff: np.ndarray,
    state: dict[str, Any],
    cache: dict[str, np.ndarray],
    model_name: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    full_coeff = prediction_coeff + np.asarray(state["condition_effect_full"], dtype=np.float64)
    residual = _decode_coefficients(full_coeff, state)
    prediction = np.exp(np.asarray(state["baseline_log_flux"], dtype=np.float64) + residual)
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for split in ("val", "test"):
        indices = np.flatnonzero(state["splits_case"] == split)
        errors = _relative_l2_each(prediction[indices], cache["flux_profiles"][indices])
        split_pairs = _pair_rows(seed, split, prediction_coeff, state, model_name)
        pairs.extend(split_pairs)
        rows.append(
            {
                "seed": seed,
                "split": split,
                "model": model_name,
                "case_count": len(indices),
                "case_relative_l2_mean_pct": float(np.mean(errors)),
                "case_relative_l2_median_pct": float(np.median(errors)),
                "pair_response_gain_median": float(np.median([row["response_gain"] for row in split_pairs])),
                "pair_direction_cosine_mean": float(np.mean([row["direction_cosine"] for row in split_pairs])),
                "pair_delta_relative_l2_mean_pct": float(np.mean([row["delta_relative_l2_pct"] for row in split_pairs])),
            }
        )
    return rows, pairs, prediction


def _response_metrics(prediction: np.ndarray, truth: np.ndarray, model: str) -> list[dict[str, Any]]:
    return v38._response_metrics(prediction, truth, model)


def _layout_design(source: np.ndarray, active: np.ndarray) -> np.ndarray:
    mask = active[:, :, None].astype(np.float64)
    count = mask.sum(axis=1).clip(min=1.0)
    single = (source * mask).sum(axis=1) / np.sqrt(count)
    # Low-rank-free quadratic summary used only to measure support, not to fit output.
    reduced = source[..., : min(24, source.shape[-1])] * mask
    summed = reduced.sum(axis=1)
    pair = 0.5 * (np.square(summed) - np.square(reduced).sum(axis=1))
    pair_count = (count * (count - 1.0) / 2.0).clip(min=1.0)
    pair = pair / np.sqrt(pair_count)
    return np.concatenate([single, pair], axis=1)


def _projection_coverage(train_design: np.ndarray, delta: np.ndarray) -> float:
    centered = train_design - train_design.mean(axis=0, keepdims=True)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * 1.0e-8)) if singular.size and singular[0] > 0 else 0
    if rank == 0:
        return 0.0
    basis = vt[:rank]
    projected = (delta @ basis.T) @ basis
    return float(np.linalg.norm(projected) / max(np.linalg.norm(delta), 1.0e-30))


def _uncertainty(
    state: dict[str, Any],
    internal_coeff_per_seed: np.ndarray,
    external_coeff_per_seed: np.ndarray,
    external_source: np.ndarray,
    external_active: np.ndarray,
    truth_external: np.ndarray,
    v38_anchor: np.ndarray,
    v37_external: np.ndarray,
) -> dict[str, Any]:
    val = np.flatnonzero(state["splits_case"] == "val")
    ensemble_internal = internal_coeff_per_seed.mean(axis=0)
    target_structural = np.asarray(state["structural_target"], dtype=np.float64)
    residual = ensemble_internal[val] - target_structural[val]
    residual_scale = np.sqrt(np.mean(np.square(residual), axis=0)) + 1.0e-6
    ratios = np.max(np.abs(residual) / residual_scale[None], axis=1)
    conformal_q = float(np.quantile(ratios, 0.90, method="higher"))

    train_groups = np.flatnonzero(state["group_splits"] == "train")
    train_design = _layout_design(state["source_features"][train_groups], state["active"][train_groups])
    external_design = _layout_design(external_source, external_active)
    coverage: dict[str, float] = {}
    null_fraction: dict[str, float] = {}
    interval_rows: list[dict[str, Any]] = []
    lower_profiles: list[np.ndarray] = []
    upper_profiles: list[np.ndarray] = []
    for case_index, case in enumerate(CASES):
        delta_design = external_design[case_index] - external_design[0]
        current_coverage = 1.0 if case_index == 0 else _projection_coverage(train_design, delta_design)
        coverage[case] = current_coverage
        null_fraction[case] = float(math.sqrt(max(0.0, 1.0 - min(current_coverage, 1.0) ** 2)))
        delta_coeff_seed = external_coeff_per_seed[:, case_index] - external_coeff_per_seed[:, 0]
        mean_delta = delta_coeff_seed.mean(axis=0)
        seed_std = delta_coeff_seed.std(axis=0, ddof=1) if delta_coeff_seed.shape[0] > 1 else np.zeros(OUTPUT_MODES)
        total_std = np.sqrt(np.square(seed_std) + np.square(residual_scale) * (1.0 + null_fraction[case]) ** 2)
        half = conformal_q * total_std
        lower_log_delta = _decode_coefficients((mean_delta - half)[None], state, include_mean=False)[0]
        upper_log_delta = _decode_coefficients((mean_delta + half)[None], state, include_mean=False)[0]
        lo_delta = np.minimum(lower_log_delta, upper_log_delta)
        hi_delta = np.maximum(lower_log_delta, upper_log_delta)
        anchor_log = np.log(np.maximum(v38_anchor, 1.0e-30))
        v37_log = np.log(np.maximum(v37_external, 1.0e-30))
        v37_delta_log = v37_log[case_index] - v37_log[0]
        lower = np.exp(anchor_log + v37_delta_log + lo_delta)
        upper = np.exp(anchor_log + v37_delta_log + hi_delta)
        if case_index == 0:
            lower = np.asarray(v38_anchor, dtype=np.float64).copy()
            upper = np.asarray(v38_anchor, dtype=np.float64).copy()
        lower_profiles.append(lower)
        upper_profiles.append(upper)
        inside = (truth_external[case_index] >= lower) & (truth_external[case_index] <= upper)
        interval_rows.append(
            {
                "case": case,
                "design_coverage": current_coverage,
                "nullspace_fraction": null_fraction[case],
                "pointwise_comsol_coverage": float(np.mean(inside)),
                "all_20_points_covered": bool(np.all(inside)),
                "median_relative_half_width_pct": float(
                    100.0 * np.median((upper - lower) / (2.0 * np.maximum(truth_external[case_index], 1.0e-30)))
                ),
            }
        )
    return {
        "conformal_q_90": conformal_q,
        "validation_residual_scale_normalized_coeff": residual_scale.tolist(),
        "design_coverage": coverage,
        "nullspace_fraction": null_fraction,
        "interval_rows": interval_rows,
        "lower_profiles": np.asarray(lower_profiles),
        "upper_profiles": np.asarray(upper_profiles),
    }


def _draw_layout(axis: plt.Axes, coils: list[dict[str, float]]) -> None:
    for index, coil in enumerate(coils, start=1):
        axis.add_patch(
            Rectangle(
                (
                    float(coil["r_center"]) - float(coil["width"]) / 2.0,
                    float(coil["z_center"]) - float(coil["height"]) / 2.0,
                ),
                float(coil["width"]),
                float(coil["height"]),
                facecolor="#D8E7FF",
                edgecolor="#1E429F",
                linewidth=1.5,
            )
        )
        axis.text(float(coil["r_center"]), float(coil["z_center"]), str(index), ha="center", va="center", fontsize=8, weight="bold")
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
    v38_prediction: np.ndarray,
    v41_prediction: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    layouts: list[list[dict[str, float]]],
    errors: list[dict[str, Any]],
    response: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(17.6, 8.2))
    grid = fig.add_gridspec(2, 3, height_ratios=(0.66, 3.0), hspace=0.10, wspace=0.20)
    all_values = np.concatenate([truth.ravel(), dimension.ravel(), v38_prediction.ravel(), v41_prediction.ravel()])
    y_min = float(np.min(all_values) - 0.05 * np.ptp(all_values))
    y_max = float(np.max(all_values) + 0.05 * np.ptp(all_values))
    profile_axes: list[plt.Axes] = []
    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        _draw_layout(layout_axis, layouts[index])
        layout_axis.set_title(title, fontsize=12.5, weight="bold", pad=5)
        axis = fig.add_subplot(grid[1, index])
        profile_axes.append(axis)
        axis.fill_between(radius, lower[index], upper[index], color="#D97706", alpha=0.16, linewidth=0, label="v41 90% interval" if index == 0 else None)
        axis.plot(radius, truth[index], color="#111827", linewidth=2.8, label="COMSOL", zorder=6)
        axis.plot(radius, dimension[index], color="#9CA3AF", linewidth=1.8, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, v38_prediction[index], color="#2563EB", linewidth=2.2, marker="s", markersize=3.0, markevery=3, label="SDF v38")
        axis.plot(radius, v41_prediction[index], color="#D97706", linewidth=2.6, marker="o", markersize=3.1, markevery=3, label="CVJ v41")
        note = (
            f"L2: dimension {_lookup(errors, case, 'Dimension-UNO', 'relative_l2_error_pct'):.2f}%"
            f" | v38 {_lookup(errors, case, 'SDF v38', 'relative_l2_error_pct'):.2f}%"
            f" | v41 {_lookup(errors, case, 'CVJ v41', 'relative_l2_error_pct'):.2f}%"
        )
        if index > 0:
            note += (
                f"\nresponse gain: v38 {_lookup(response, case, 'SDF v38', 'response_norm_ratio_pred_over_comsol'):.2f}"
                f" | v41 {_lookup(response, case, 'CVJ v41', 'response_norm_ratio_pred_over_comsol'):.2f} (ideal 1.00)"
            )
        axis.text(0.02, 0.025, note, transform=axis.transAxes, fontsize=8.2, color="#475569", bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.94})
        axis.set_xlim(float(radius[0]) - 0.8, float(radius[-1]) + 0.8)
        axis.set_ylim(y_min, y_max)
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Conditional Volterra–Jacobian response to per-coil height gradients", fontsize=19, weight="bold", y=0.985)
    fig.text(0.5, 0.947, "v38 anchor is fixed exactly; v41 learns only the K1 + low-rank K2 structural response from the original 359 cases", ha="center", fontsize=10.4, color="#64748B")
    handles, labels = profile_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=9.5)
    fig.subplots_adjust(bottom=0.10, top=0.90, left=0.055, right=0.985)
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_conditional_volterra_v41_comparison.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_metric_figure(
    errors: list[dict[str, Any]],
    response: list[dict[str, Any]],
    internal_rows: list[dict[str, Any]],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    models = ("SDF v38", "CVJ v41")
    colors = {"SDF v38": "#2563EB", "CVJ v41": "#D97706"}
    hatches = {"SDF v38": "//", "CVJ v41": ""}
    x = np.arange(3)
    for model_index, model in enumerate(models):
        values = [_lookup(errors, case, model, "relative_l2_error_pct") for case in CASES]
        bars = axes[0].bar(x + (model_index - 0.5) * 0.34, values, 0.34, color=colors[model], edgecolor="#334155", linewidth=0.7, hatch=hatches[model], label=model)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8.2, padding=2)
    axes[0].set_xticks(x, ("equal", "mild", "strong"))
    axes[0].set_ylabel("relative L2 error (%)")
    axes[0].set_title("External absolute profile error", weight="bold")

    x2 = np.arange(2)
    for model_index, model in enumerate(models):
        values = [_lookup(response, case, model, "response_norm_ratio_pred_over_comsol") for case in CASES[1:]]
        bars = axes[1].bar(x2 + (model_index - 0.5) * 0.34, values, 0.34, color=colors[model], edgecolor="#334155", linewidth=0.7, hatch=hatches[model], label=model)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8.2, padding=2)
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(x2, ("mild", "strong"))
    axes[1].set_ylabel("predicted / COMSOL response norm")
    axes[1].set_title("External height-response gain", weight="bold")

    split_labels = ("val", "test")
    for model_index, model in enumerate(models):
        values = [float(np.median([row["pair_response_gain_median"] for row in internal_rows if row["model"] == model and row["split"] == split])) for split in split_labels]
        bars = axes[2].bar(x2 + (model_index - 0.5) * 0.34, values, 0.34, color=colors[model], edgecolor="#334155", linewidth=0.7, hatch=hatches[model], label=model)
        axes[2].bar_label(bars, fmt="%.2f", fontsize=8.2, padding=2)
    axes[2].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[2].set_xticks(x2, split_labels)
    axes[2].set_ylabel("median predicted / true pair response")
    axes[2].set_title("Internal family-holdout response", weight="bold")
    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_ylim(bottom=0.0)
        axis.legend(frameon=False, fontsize=8.7)
    axes[1].set_ylim(0.0, max(1.15, axes[1].get_ylim()[1]))
    axes[2].set_ylim(0.0, max(1.15, axes[2].get_ylim()[1]))
    fig.suptitle("v41 evaluation against the frozen v38 benchmark", fontsize=18, weight="bold", y=0.99)
    fig.text(0.5, 0.90, "Three seeds; external height cases were not used for fitting, checkpoint selection, seed selection, or calibration", ha="center", color="#64748B")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"01_conditional_volterra_v41_metrics.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_training_figure(histories: dict[int, list[dict[str, Any]]], uncertainty: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    for seed, rows in histories.items():
        sampled = rows[:: max(1, len(rows) // 160)]
        axes[0].plot([int(row["epoch"]) for row in sampled], [float(row["val_selection_score"]) for row in sampled], linewidth=1.8, label=f"seed {seed}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("internal validation score")
    axes[0].set_title("Validation convergence", weight="bold")
    rows = uncertainty["interval_rows"]
    x = np.arange(len(rows))
    coverage = [float(row["design_coverage"]) for row in rows]
    point = [float(row["pointwise_comsol_coverage"]) for row in rows]
    width = 0.34
    axes[1].bar(x - width / 2, coverage, width, color="#2563EB", edgecolor="#334155", label="train-design coverage")
    axes[1].bar(x + width / 2, point, width, color="#D97706", edgecolor="#334155", label="COMSOL interval coverage")
    axes[1].set_xticks(x, ("equal", "mild", "strong"))
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("fraction (0–1)")
    axes[1].set_title("Null-space and 90% interval audit", weight="bold")
    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8.7)
    fig.suptitle("v41 training and uncertainty diagnostics", fontsize=17.5, weight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"02_conditional_volterra_v41_training_uncertainty.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _load_v38_internal_baseline() -> list[dict[str, Any]]:
    path = v38.REPORT_ROOT / "evaluation_summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    internal = payload["internal"]
    pairs = payload["internal_pairs"]
    for item in internal:
        seed = int(item["seed"])
        split = str(item["split"])
        current_pairs = [row for row in pairs if int(row["seed"]) == seed and row["split"] == split]
        rows.append(
            {
                "seed": seed,
                "split": split,
                "model": "SDF v38",
                "case_count": int(item["case_count"]),
                "case_relative_l2_mean_pct": float(item["case_relative_l2_mean_pct"]),
                "case_relative_l2_median_pct": float(item["case_relative_l2_median_pct"]),
                "pair_response_gain_median": float(np.median([row["response_gain"] for row in current_pairs])),
                "pair_direction_cosine_mean": float(np.mean([row["direction_cosine"] for row in current_pairs])),
                "pair_delta_relative_l2_mean_pct": float("nan"),
            }
        )
    return rows


def _evaluate(
    variant: str,
    seeds: list[int],
    state: dict[str, Any],
    cache: dict[str, np.ndarray],
    device: torch.device,
) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    with np.load(v38.HEIGHT_TRUTH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=np.float64)
        truth_external = np.asarray(stored["comsol"], dtype=np.float64)
        dimension_single = np.asarray(stored["dimension"], dtype=np.float64)
        case_names = tuple(np.asarray(stored["case_names"]).astype(str).tolist())
    if case_names != CASES:
        raise RuntimeError(f"external case mismatch: {case_names} vs {CASES}")
    with np.load(v38.REPORT_ROOT / "comparison_arrays.npz", allow_pickle=False) as stored:
        v38_external = np.asarray(stored["shared_coil_v38"], dtype=np.float64)
        v37_external = np.asarray(stored["interaction_v37"], dtype=np.float64)
    dimension = np.repeat(dimension_single[None], len(CASES), axis=0)

    internal_rows = _load_v38_internal_baseline()
    pair_rows: list[dict[str, Any]] = []
    internal_coeff_seed: list[np.ndarray] = []
    external_prediction_seed: list[np.ndarray] = []
    external_coeff_seed: list[np.ndarray] = []
    external_seed_rows: list[dict[str, Any]] = []
    histories: dict[int, list[dict[str, Any]]] = {}
    layouts: list[list[dict[str, float]]] | None = None
    for seed in seeds:
        model, _ = _restore(variant, seed, device)
        coeff = _predict_cases(model, state, device)
        internal_coeff_seed.append(coeff)
        current_internal, current_pairs, _ = _internal_rows(seed, coeff, state, cache, "CVJ v41")
        internal_rows.extend(current_internal)
        pair_rows.extend(current_pairs)
        external, external_coeff, current_layouts = _external_seed(
            model, state, device, v38_external, v37_external
        )
        external_prediction_seed.append(external)
        external_coeff_seed.append(external_coeff)
        layouts = current_layouts
        for row in _response_metrics(external, truth_external, "CVJ v41"):
            external_seed_rows.append({"seed": seed, **row})
        with (_checkpoint_path(variant, seed).parent / "history.csv").open("r", encoding="utf-8", newline="") as handle:
            histories[seed] = list(csv.DictReader(handle))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if layouts is None:
        raise RuntimeError("external layouts missing")

    internal_coeff_array = np.asarray(internal_coeff_seed, dtype=np.float64)
    external_prediction_array = np.asarray(external_prediction_seed, dtype=np.float64)
    external_coeff_array = np.asarray(external_coeff_seed, dtype=np.float64)
    v41_external = external_prediction_array.mean(axis=0)
    external_source, external_active, _, _ = _external_sources(state)
    uncertainty = _uncertainty(
        state,
        internal_coeff_array,
        external_coeff_array,
        external_source,
        external_active,
        truth_external,
        v38_external[0],
        v37_external,
    )

    errors: list[dict[str, Any]] = []
    response: list[dict[str, Any]] = []
    for model_name, prediction in (("Dimension-UNO", dimension), ("SDF v38", v38_external), ("CVJ v41", v41_external)):
        for index, case in enumerate(CASES):
            errors.append({"case": case, "model": model_name, "relative_l2_error_pct": _relative_l2(prediction[index], truth_external[index])})
        if model_name != "Dimension-UNO":
            response.extend(_response_metrics(prediction, truth_external, model_name))

    _write_csv(REPORT_ROOT / "internal_metrics.csv", internal_rows)
    _write_csv(REPORT_ROOT / "internal_pair_response.csv", pair_rows)
    _write_csv(REPORT_ROOT / "external_profile_errors.csv", errors)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response)
    _write_csv(REPORT_ROOT / "external_seed_response.csv", external_seed_rows)
    _write_csv(REPORT_ROOT / "uncertainty_metrics.csv", uncertainty["interval_rows"])
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz",
        radial_centers=radius,
        comsol=truth_external,
        dimension=dimension_single,
        sdf_v38=v38_external,
        cvj_v41=v41_external,
        cvj_v41_per_seed=external_prediction_array,
        cvj_v41_interval_lower=uncertainty["lower_profiles"],
        cvj_v41_interval_upper=uncertainty["upper_profiles"],
        case_names=np.asarray(CASES),
    )

    mild_gain = _lookup(response, CASES[1], "CVJ v41", "response_norm_ratio_pred_over_comsol")
    strong_gain = _lookup(response, CASES[2], "CVJ v41", "response_norm_ratio_pred_over_comsol")
    mild_v38 = _lookup(response, CASES[1], "SDF v38", "response_norm_ratio_pred_over_comsol")
    strong_v38 = _lookup(response, CASES[2], "SDF v38", "response_norm_ratio_pred_over_comsol")
    anchor_l2 = _lookup(errors, CASES[0], "CVJ v41", "relative_l2_error_pct")
    anchor_v38_l2 = _lookup(errors, CASES[0], "SDF v38", "relative_l2_error_pct")
    mild_l2 = _lookup(errors, CASES[1], "CVJ v41", "relative_l2_error_pct")
    strong_l2 = _lookup(errors, CASES[2], "CVJ v41", "relative_l2_error_pct")
    mild_v38_l2 = _lookup(errors, CASES[1], "SDF v38", "relative_l2_error_pct")
    strong_v38_l2 = _lookup(errors, CASES[2], "SDF v38", "relative_l2_error_pct")
    mild_cos = _lookup(response, CASES[1], "CVJ v41", "response_direction_cosine")
    strong_cos = _lookup(response, CASES[2], "CVJ v41", "response_direction_cosine")
    seed_medians = {
        case: float(np.median([row["response_norm_ratio_pred_over_comsol"] for row in external_seed_rows if row["case"] == case]))
        for case in CASES[1:]
    }
    decision = "continue" if min(mild_gain, strong_gain) >= 0.60 and min(seed_medians.values()) >= 0.55 else "stop"
    summary = {
        "schema": "icp_conditional_volterra_jacobian_v41_evaluation",
        "variant": variant,
        "method": {
            "frozen_v38_external_anchor": True,
            "case_level_training_not_group_mean": True,
            "structure_group_crossfit_condition_residual": True,
            "shared_single_coil_k1": True,
            "low_rank_symmetric_k2": bool(_variant_config(variant)[0]),
            "condition_dependent_jacobian": bool(_variant_config(variant)[1]),
            "permutation_invariant": True,
            "output_modes": OUTPUT_MODES,
            "source_feature_definition": "train-only full-volume Aphi/Br/Bz PCA scores plus full-volume signed location/spread moments",
            "uncertainty": "three-seed ensemble + validation split-conformal residual scale + source-design null-space inflation",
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
        "condition_crossfit": state["condition_diagnostics"],
        "decision_gate": {
            "decision": decision,
            "required_external_gain": 0.60,
            "required_seed_median_gain": 0.55,
            "mild_gain": mild_gain,
            "strong_gain": strong_gain,
            "mild_seed_median": seed_medians[CASES[1]],
            "strong_seed_median": seed_medians[CASES[2]],
        },
        "anchor": {"v38_l2_pct": anchor_v38_l2, "v41_l2_pct": anchor_l2, "exactly_preserved": bool(np.array_equal(v41_external[0], v38_external[0]))},
        "external_comparison": {
            "mild": {"v38_gain": mild_v38, "v41_gain": mild_gain, "v38_l2_pct": mild_v38_l2, "v41_l2_pct": mild_l2, "v41_direction_cosine": mild_cos},
            "strong": {"v38_gain": strong_v38, "v41_gain": strong_gain, "v38_l2_pct": strong_v38_l2, "v41_l2_pct": strong_l2, "v41_direction_cosine": strong_cos},
        },
        "internal_metrics": internal_rows,
        "external_profile_errors": errors,
        "external_response": response,
        "external_seed_response": external_seed_rows,
        "uncertainty": {key: value for key, value in uncertainty.items() if key not in {"lower_profiles", "upper_profiles"}},
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _save_main_figure(radius, truth_external, dimension, v38_external, v41_external, uncertainty["lower_profiles"], uncertainty["upper_profiles"], layouts, errors, response)
    _save_metric_figure(errors, response, internal_rows)
    _save_training_figure(histories, uncertainty)

    report_lines = [
        "# isolated v41-CVJ-U validation",
        "",
        f"Decision: **{decision}**. External response gain must be >= 0.60 for both cases and the three-seed median must be >= 0.55.",
        "",
        f"- Mild gain: {mild_gain:.4f} (v38 {mild_v38:.4f}); L2 {mild_l2:.4f}% (v38 {mild_v38_l2:.4f}%).",
        f"- Strong gain: {strong_gain:.4f} (v38 {strong_v38:.4f}); L2 {strong_l2:.4f}% (v38 {strong_v38_l2:.4f}%).",
        f"- Direction cosine: {mild_cos:.4f} / {strong_cos:.4f}.",
        f"- Anchor L2: {anchor_l2:.4f}% (v38 {anchor_v38_l2:.4f}%); exact numerical anchor preservation = {summary['anchor']['exactly_preserved']}.",
        "",
        "External individual-height COMSOL was used only after training and checkpoint selection. It remains a development stress test, not a pristine final test set.",
    ]
    (REPORT_ROOT / "VALIDATION_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "mild_gain": mild_gain, "strong_gain": strong_gain, "anchor_preserved": summary["anchor"]["exactly_preserved"]}, indent=2), flush=True)


def _smoke(state: dict[str, Any], device: torch.device, args: argparse.Namespace, variant: str) -> None:
    use_pair, use_gate = _variant_config(variant)
    model = ConditionalVolterraJacobian(
        source_dim=int(state["source_features"].shape[-1]),
        condition_dim=int(state["condition_selected"].shape[-1]),
        source_width=int(args.source_width),
        rank=int(args.volterra_rank),
        condition_width=int(args.condition_width),
        use_pair=use_pair,
        use_condition_gate=use_gate,
    ).to(device)
    result = model(
        torch.from_numpy(state["source_features"][:4]).to(device),
        torch.from_numpy(state["active"][:4]).to(device),
        torch.arange(4, device=device),
        torch.from_numpy(state["condition_selected"][:4]).to(device),
    )
    permuted_sources = torch.from_numpy(state["source_features"][:4, ::-1].copy()).to(device)
    permuted_active = torch.from_numpy(state["active"][:4, ::-1].copy()).to(device)
    permuted = model(permuted_sources, permuted_active, torch.arange(4, device=device), torch.from_numpy(state["condition_selected"][:4]).to(device))
    permutation_error = float(torch.max(torch.abs(result - permuted)).detach())
    if result.shape != (4, OUTPUT_MODES) or not torch.isfinite(result).all():
        raise RuntimeError(f"smoke output invalid: {result.shape}")
    if permutation_error > 1.0e-5:
        raise RuntimeError(f"permutation invariance failed: {permutation_error}")
    print(f"[smoke] variant={variant} source_dim={state['source_features'].shape[-1]} parameters={sum(p.numel() for p in model.parameters())} permutation_error={permutation_error:.3e}", flush=True)


def main() -> None:
    args = _args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    device = _device()
    cache = v38._load_cache()
    frozen_v37_flux = v38._frozen_v37_predictions(cache, device)
    state = _prepare_state(cache, frozen_v37_flux, int(args.field_components), int(args.sdf_components), int(args.crossfit_folds))
    split_counts = {split: int(np.sum(state["splits_case"] == split)) for split in ("train", "val", "test")}
    print(f"[setup] device={device} cases={len(cache['case_ids'])} structures={len(state['unique_groups'])} split={split_counts} source_dim={state['source_features'].shape[-1]} output_modes={OUTPUT_MODES}", flush=True)
    _smoke(state, device, args, args.variant)
    if args.stage == "smoke":
        return
    if args.stage in ("train", "all"):
        rows = []
        for seed in seeds:
            rows.append({"variant": args.variant, "seed": seed, **_train_one(args.variant, seed, state, device, args)})
        _write_csv(REPORT_ROOT / f"training_summary_{args.variant}.csv", rows)
    if args.stage in ("evaluate", "all"):
        for seed in seeds:
            if not _checkpoint_path(args.variant, seed).is_file():
                raise FileNotFoundError(_checkpoint_path(args.variant, seed))
        _evaluate(args.variant, seeds, state, cache, device)
    print(f"[done] report={REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
