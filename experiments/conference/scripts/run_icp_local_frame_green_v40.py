#!/usr/bin/env python3
"""Train and evaluate the isolated Local-Frame Green Operator v40-G.

The model does not consume a global SDF raster or SDF PCA.  Every active coil
is expressed in its own physical frame relative to each wafer query radius.
The shared query kernel receives local coordinates, coil width/height and the
coil's analytic unit-current Aphi/Br/Bz/Bmag sampled over the wafer surface.
Coil main effects and a low-rank pair interaction predict the structure-mean
log-Bohm correction on top of the frozen v37 absolute baseline.

External individual-height COMSOL cases are opened only after checkpoints have
been selected on the fixed structure-group validation split.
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
from experiments.icp_stage4.axisymmetric_vacuum_field import circular_loop_vacuum_field  # noqa: E402


RUN_ROOT = ROOT / "runs/icp_local_frame_green_v40"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_local_frame_green_v40"
V39_ARRAYS = ROOT / "reports/icp_conference_materials/uno_exact_source_em_bottleneck_v39/comparison_arrays.npz"
LAYOUT_ROOT = ROOT / "data/outputs_icp_stage4_enriched_360/structure/coil_layout"
SEEDS = v38.SEEDS
CASES = v38.CASES
CASE_TITLES = v38.CASE_TITLES
SLOTS = 6
FIELD_NAMES = ("Aphi", "Br", "Bz", "Bmag")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "evaluate", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--epochs", type=int, default=1800)
    parser.add_argument("--patience", type=int, default=240)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--token-width", type=int, default=48)
    parser.add_argument("--interaction-rank", type=int, default=12)
    parser.add_argument("--head-width", type=int, default=64)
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


def _wafer_coordinates(cache: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    rows = v38.v25._rows(v38.v25.DATASET / "index_ignited.csv")
    with np.load(v38.v25.DATASET / rows[0]["structure_npz"], allow_pickle=False) as stored:
        r = np.asarray(stored["r_coords"], dtype=np.float64)
        z = np.asarray(stored["z_coords"], dtype=np.float64)
        selector, _, _ = v38.v25._wafer_selector(np.asarray(stored["mask_plasma"], dtype=bool))
    wafer_rows = np.unique(np.where(selector)[0])
    radius = np.asarray(cache["radial_centers"], dtype=np.float64)
    return radius, z[wafer_rows]


def _layout_array(case_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    geometry = np.zeros((len(case_ids), SLOTS, 4), dtype=np.float32)
    active = np.zeros((len(case_ids), SLOTS), dtype=bool)
    for case_index, case_id in enumerate(np.asarray(case_ids).astype(str)):
        path = LAYOUT_ROOT / f"{case_id}__coil_layout.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in v38.v25._rows(path):
            slot = int(float(row["coil_index"])) - 1
            if int(float(row.get("active", 0) or 0)) != 1:
                continue
            geometry[case_index, slot] = np.asarray(
                [float(row["r_center"]), float(row["z_center"]), float(row["width"]), float(row["height"])],
                dtype=np.float32,
            )
            active[case_index, slot] = True
    return geometry, active


def _external_layout_array(layouts: list[list[dict[str, float]]]) -> tuple[np.ndarray, np.ndarray]:
    geometry = np.zeros((len(layouts), SLOTS, 4), dtype=np.float32)
    active = np.zeros((len(layouts), SLOTS), dtype=bool)
    for case_index, coils in enumerate(layouts):
        for slot, coil in enumerate(coils):
            geometry[case_index, slot] = np.asarray(
                [coil["r_center"], coil["z_center"], coil["width"], coil["height"]], dtype=np.float32
            )
            active[case_index, slot] = True
    return geometry, active


def _analytic_local_features(
    geometry: np.ndarray,
    active: np.ndarray,
    query_radius_cm: np.ndarray,
    wafer_z_cm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return local geometry (xi_r, xi_z, log w, log h) and analytic fields."""

    groups, slots, _ = geometry.shape
    queries = len(query_radius_cm)
    local = np.zeros((groups, slots, queries, 4), dtype=np.float32)
    fields = np.zeros((groups, slots, queries, 4), dtype=np.float32)
    rr_cm, zz_cm = np.meshgrid(np.asarray(query_radius_cm, dtype=np.float64), np.asarray(wafer_z_cm, dtype=np.float64))
    rr_m = rr_cm * 1.0e-2
    zz_m = zz_cm * 1.0e-2
    wafer_center = float(np.mean(wafer_z_cm))
    for group in range(groups):
        for slot in range(slots):
            if not active[group, slot]:
                continue
            r_center, z_center, width, height = [float(value) for value in geometry[group, slot]]
            width = max(width, 1.0e-3)
            height = max(height, 1.0e-3)
            local[group, slot, :, 0] = (query_radius_cm - r_center) / width
            local[group, slot, :, 1] = (wafer_center - z_center) / height
            local[group, slot, :, 2] = math.log(width)
            local[group, slot, :, 3] = math.log(height)
            aphi, br, bz = circular_loop_vacuum_field(
                rr_m,
                zz_m,
                loop_radius=r_center * 1.0e-2,
                loop_axial=z_center * 1.0e-2,
                current=1.0,
                softening=0.2 * min(width, height) * 1.0e-2,
            )
            aphi_mean = np.mean(aphi, axis=0)
            br_mean = np.mean(br, axis=0)
            bz_mean = np.mean(bz, axis=0)
            fields[group, slot] = np.stack(
                [aphi_mean, br_mean, bz_mean, np.sqrt(br_mean * br_mean + bz_mean * bz_mean)], axis=1
            )
    return local, fields


def _fit_normalization(
    local: np.ndarray,
    fields: np.ndarray,
    active: np.ndarray,
    train_group: np.ndarray,
) -> dict[str, np.ndarray]:
    train_mask = active[train_group, :, None].repeat(local.shape[2], axis=2)
    local_values = local[train_group][train_mask]
    local_mean = local_values.mean(axis=0)
    local_std = local_values.std(axis=0)
    local_std[local_std < 1.0e-6] = 1.0
    field_values = fields[train_group][train_mask]
    field_scale = np.quantile(np.abs(field_values), 0.90, axis=0)
    field_scale[field_scale < 1.0e-16] = 1.0
    transformed = np.arcsinh(field_values / field_scale[None])
    field_mean = transformed.mean(axis=0)
    field_std = transformed.std(axis=0)
    field_std[field_std < 1.0e-6] = 1.0
    return {
        "local_mean": local_mean.astype(np.float32),
        "local_std": local_std.astype(np.float32),
        "field_scale": field_scale.astype(np.float32),
        "field_mean": field_mean.astype(np.float32),
        "field_std": field_std.astype(np.float32),
    }


def _normalize_tokens(
    local: np.ndarray,
    fields: np.ndarray,
    active: np.ndarray,
    normalization: dict[str, np.ndarray],
) -> np.ndarray:
    local_norm = (local - normalization["local_mean"][None, None, None]) / normalization["local_std"][None, None, None]
    field_signed_log = np.arcsinh(fields / normalization["field_scale"][None, None, None])
    field_norm = (field_signed_log - normalization["field_mean"][None, None, None]) / normalization["field_std"][None, None, None]
    tokens = np.concatenate([local_norm, field_norm], axis=3).astype(np.float32)
    tokens[~active[:, :, None].repeat(tokens.shape[2], axis=2)] = 0.0
    return tokens


def _prepare_state(cache: dict[str, np.ndarray], frozen_v37_flux: np.ndarray) -> dict[str, Any]:
    groups_case = cache["groups"].astype(str)
    splits_case = cache["splits"].astype(str)
    unique_groups = np.asarray(sorted(np.unique(groups_case).tolist()))
    group_members = [np.flatnonzero(groups_case == group) for group in unique_groups]
    representatives = np.asarray([members[0] for members in group_members], dtype=np.int64)
    group_splits = np.asarray([splits_case[index] for index in representatives])
    train_group = group_splits == "train"

    log_flux = np.log(np.maximum(np.asarray(cache["flux_profiles"], dtype=np.float64), 1.0e-30))
    baseline_log = np.log(np.maximum(np.asarray(frozen_v37_flux, dtype=np.float64), 1.0e-30))
    residual = log_flux - baseline_log
    group_residual = np.asarray([residual[members].mean(axis=0) for members in group_members], dtype=np.float32)
    target_mean = group_residual[train_group].mean(axis=0)
    target_std = group_residual[train_group].std(axis=0)
    target_std[target_std < 1.0e-6] = 1.0
    targets = ((group_residual - target_mean[None]) / target_std[None]).astype(np.float32)

    representative_case_ids = np.asarray(cache["case_ids"])[representatives]
    geometry, active = _layout_array(representative_case_ids)
    expected_counts = np.asarray(cache["counts"])[representatives].astype(np.int64)
    if not np.array_equal(active.sum(axis=1), expected_counts):
        raise RuntimeError("layout active-coil counts do not match the labelled cache")
    query_radius, wafer_z = _wafer_coordinates(cache)
    local, fields = _analytic_local_features(geometry, active, query_radius, wafer_z)
    normalization = _fit_normalization(local, fields, active, train_group)
    tokens = _normalize_tokens(local, fields, active, normalization)
    query_mean = float(np.mean(query_radius))
    query_std = max(float(np.std(query_radius)), 1.0e-6)
    query = ((query_radius - query_mean) / query_std).astype(np.float32)

    return {
        "groups_case": groups_case,
        "splits_case": splits_case,
        "unique_groups": unique_groups,
        "group_members": group_members,
        "representatives": representatives,
        "group_splits": group_splits,
        "group_to_index": {group: index for index, group in enumerate(unique_groups.tolist())},
        "group_residual": group_residual,
        "target_mean": target_mean.astype(np.float32),
        "target_std": target_std.astype(np.float32),
        "targets": targets,
        "geometry": geometry,
        "active": active,
        "tokens": tokens,
        "query_radius": query_radius.astype(np.float32),
        "wafer_z": wafer_z.astype(np.float32),
        "query": query,
        "query_mean": np.asarray(query_mean, dtype=np.float32),
        "query_std": np.asarray(query_std, dtype=np.float32),
        "normalization": normalization,
        "baseline_log_flux": baseline_log.astype(np.float32),
    }


class LocalFrameGreenOperator(nn.Module):
    """Shared coil-query kernel with an explicit low-rank two-coil term."""

    def __init__(self, token_dim: int, token_width: int = 48, interaction_rank: int = 12, head_width: int = 64):
        super().__init__()
        self.token_dim = int(token_dim)
        self.token_width = int(token_width)
        self.interaction_rank = int(interaction_rank)
        self.head_width = int(head_width)
        self.single_coil = nn.Sequential(
            nn.Linear(token_dim, token_width),
            nn.SiLU(),
            nn.Linear(token_width, token_width),
            nn.SiLU(),
        )
        self.interaction = nn.Linear(token_width, interaction_rank, bias=False)
        self.query_context = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(token_width + interaction_rank + 16, head_width),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(head_width, 1),
        )

    def forward(self, tokens: torch.Tensor, active: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        # tokens: batch x coil x query x feature
        encoded = self.single_coil(tokens)
        mask = active[:, :, None, None].to(encoded.dtype)
        count = mask.sum(dim=1).clamp_min(1.0)
        main = (encoded * mask).sum(dim=1) / torch.sqrt(count)
        rank = self.interaction(encoded) * mask
        rank_sum = rank.sum(dim=1)
        pair = 0.5 * (rank_sum * rank_sum - torch.sum(rank * rank, dim=1))
        pair_count = (count * (count - 1.0) / 2.0).clamp_min(1.0)
        pair = pair / torch.sqrt(pair_count)
        batch, queries, _ = main.shape
        query_values = query[None, :, None].expand(batch, -1, -1)
        count_values = (count[:, 0:1, :] / float(SLOTS)).expand(-1, queries, -1)
        context = self.query_context(torch.cat([query_values, count_values], dim=2))
        return self.head(torch.cat([main, pair, context], dim=2)).squeeze(-1)


def _pair_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    error = prediction - target
    centered = error - error.mean(dim=0, keepdim=True)
    return 2.0 * torch.mean(torch.square(centered))


def _checkpoint_path(seed: int) -> Path:
    return RUN_ROOT / f"seed_{seed}/best.pt"


def _decode(prediction: np.ndarray, state: dict[str, Any]) -> np.ndarray:
    return state["target_mean"][None] + np.asarray(prediction, dtype=np.float64) * state["target_std"][None]


@torch.no_grad()
def _predict_groups(model: LocalFrameGreenOperator, state: dict[str, Any], device: torch.device) -> np.ndarray:
    return model(
        torch.from_numpy(state["tokens"]).to(device),
        torch.from_numpy(state["active"]).to(device),
        torch.from_numpy(state["query"]).to(device),
    ).cpu().numpy()


def _split_metrics(prediction: np.ndarray, split: str, state: dict[str, Any], cache: dict[str, np.ndarray]) -> dict[str, float]:
    group_indices = np.flatnonzero(state["group_splits"] == split)
    predicted_residual = _decode(prediction, state)
    gains: list[float] = []
    cosines: list[float] = []
    relative: list[float] = []
    for left_pos, left in enumerate(group_indices):
        for right in group_indices[left_pos + 1 :]:
            predicted_delta = predicted_residual[right] - predicted_residual[left]
            truth_delta = state["group_residual"][right] - state["group_residual"][left]
            pred_norm = float(np.linalg.norm(predicted_delta))
            truth_norm = max(float(np.linalg.norm(truth_delta)), 1.0e-30)
            gains.append(pred_norm / truth_norm)
            cosines.append(float(np.dot(predicted_delta, truth_delta) / max(pred_norm * truth_norm, 1.0e-30)))
            relative.append(100.0 * float(np.linalg.norm(predicted_delta - truth_delta)) / truth_norm)
    group_prediction_log = state["baseline_log_flux"].copy().astype(np.float64)
    for case_index, group in enumerate(state["groups_case"]):
        group_prediction_log[case_index] += predicted_residual[state["group_to_index"][group]]
    flux_prediction = np.exp(group_prediction_log)
    case_indices = np.flatnonzero(state["splits_case"] == split)
    case_errors = v38._relative_l2_each(flux_prediction[case_indices], cache["flux_profiles"][case_indices])
    return {
        "case_count": int(len(case_indices)),
        "structure_count": int(len(group_indices)),
        "case_relative_l2_mean_pct": float(np.mean(case_errors)),
        "case_relative_l2_median_pct": float(np.median(case_errors)),
        "pair_count": int(len(gains)),
        "pair_delta_relative_l2_mean_pct": float(np.mean(relative)),
        "pair_response_gain_mean": float(np.mean(gains)),
        "pair_response_gain_median": float(np.median(gains)),
        "pair_direction_cosine_mean": float(np.mean(cosines)),
    }


def _train_one(seed: int, state: dict[str, Any], cache: dict[str, np.ndarray], device: torch.device, args: argparse.Namespace) -> dict[str, Any]:
    _seed(seed)
    run_dir = _checkpoint_path(seed).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    tokens = torch.from_numpy(state["tokens"]).to(device)
    active = torch.from_numpy(state["active"]).to(device)
    query = torch.from_numpy(state["query"]).to(device)
    targets = torch.from_numpy(state["targets"]).to(device)
    train_indices = torch.from_numpy(np.flatnonzero(state["group_splits"] == "train")).to(device)
    val_indices = torch.from_numpy(np.flatnonzero(state["group_splits"] == "val")).to(device)
    model = LocalFrameGreenOperator(
        token_dim=int(tokens.shape[-1]), token_width=int(args.token_width),
        interaction_rank=int(args.interaction_rank), head_width=int(args.head_width),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
    best_score = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, Any]] = []
    started = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_prediction = model(tokens[train_indices], active[train_indices], query)
        absolute = F.mse_loss(train_prediction, targets[train_indices])
        pair = _pair_loss(train_prediction, targets[train_indices])
        loss = absolute + 0.40 * pair
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_prediction = model(tokens[val_indices], active[val_indices], query)
            val_absolute = F.mse_loss(val_prediction, targets[val_indices])
            val_pair = _pair_loss(val_prediction, targets[val_indices])
            val_loss = float((val_absolute + 0.40 * val_pair).item())
            all_prediction = model(tokens, active, query).cpu().numpy()
        validation = _split_metrics(all_prediction, "val", state, cache)
        score = val_loss + 0.08 * validation["case_relative_l2_mean_pct"] + 0.003 * validation["pair_delta_relative_l2_mean_pct"]
        history.append({
            "epoch": epoch,
            "train_loss": float(loss.item()),
            "train_absolute": float(absolute.item()),
            "train_pair": float(pair.item()),
            "val_loss": val_loss,
            "val_absolute": float(val_absolute.item()),
            "val_pair": float(val_pair.item()),
            "val_selection_score": score,
            **{f"val_{key}": value for key, value in validation.items()},
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        })
        if score < best_score - 1.0e-6:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 100 == 0 or stale >= int(args.patience):
            print(
                f"[v40-G seed={seed}] epoch={epoch:04d} train={float(loss.item()):.4f} "
                f"valL2={validation['case_relative_l2_mean_pct']:.3f}% pairGain={validation['pair_response_gain_median']:.3f} "
                f"pairCos={validation['pair_direction_cosine_mean']:.3f} best={best_score:.3f}@{best_epoch}", flush=True,
            )
        if stale >= int(args.patience):
            break
    if best_state is None:
        raise RuntimeError(f"no checkpoint for seed {seed}")
    payload = {
        "schema": "icp_local_frame_green_v40",
        "seed": int(seed),
        "model_state": best_state,
        "model_config": {
            "token_dim": int(tokens.shape[-1]),
            "token_width": int(args.token_width),
            "interaction_rank": int(args.interaction_rank),
            "head_width": int(args.head_width),
        },
        "training": {
            "best_epoch": int(best_epoch),
            "best_validation_selection_score": float(best_score),
            "elapsed_seconds": float(time.time() - started),
            "external_height_used_for_gradient_updates": False,
            "external_height_used_for_checkpoint_or_seed_selection": False,
            "external_height_used_for_calibration": False,
            "global_sdf_or_sdf_pca_used": False,
        },
    }
    torch.save(payload, _checkpoint_path(seed))
    _write_csv(run_dir / "history.csv", history)
    return payload["training"]


def _restore(seed: int, device: torch.device) -> tuple[LocalFrameGreenOperator, dict[str, Any]]:
    payload = torch.load(_checkpoint_path(seed), map_location=device, weights_only=False)
    config = payload["model_config"]
    model = LocalFrameGreenOperator(
        token_dim=int(config["token_dim"]), token_width=int(config["token_width"]),
        interaction_rank=int(config["interaction_rank"]), head_width=int(config["head_width"]),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def _external_tokens(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, list[list[dict[str, float]]]]:
    raw_state = {"condition_mean": np.zeros(10, dtype=np.float32), "condition_std": np.ones(10, dtype=np.float32), "vacuum_scale": np.ones(4, dtype=np.float32)}
    _, _, _, _, layouts, _ = v38.height_v34._raw_inputs(raw_state)
    geometry, active = _external_layout_array(layouts)
    local, fields = _analytic_local_features(geometry, active, state["query_radius"], state["wafer_z"])
    tokens = _normalize_tokens(local, fields, active, state["normalization"])
    return tokens, active, layouts


@torch.no_grad()
def _external_seed(model: LocalFrameGreenOperator, state: dict[str, Any], device: torch.device, v37_external: np.ndarray) -> tuple[np.ndarray, list[list[dict[str, float]]]]:
    tokens, active, layouts = _external_tokens(state)
    prediction = model(
        torch.from_numpy(tokens).to(device), torch.from_numpy(active).to(device), torch.from_numpy(state["query"]).to(device)
    ).cpu().numpy()
    residual = _decode(prediction, state)
    baseline_log = np.log(np.maximum(np.asarray(v37_external, dtype=np.float64), 1.0e-30))
    return np.exp(baseline_log + residual), layouts


def _lookup(rows: list[dict[str, Any]], case: str, model: str, key: str) -> float:
    return next(float(row[key]) for row in rows if row["case"] == case and row["model"] == model)


def _save_main_figure(
    radius: np.ndarray, truth: np.ndarray, dimension: np.ndarray, v38_prediction: np.ndarray,
    v40_prediction: np.ndarray, v40_per_seed: np.ndarray, layouts: list[list[dict[str, float]]],
    errors: list[dict[str, Any]], response: list[dict[str, Any]],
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
        axis.fill_between(radius, v40_prediction[index] - seed_std, v40_prediction[index] + seed_std, color="#7C3AED", alpha=0.14, linewidth=0, label="v40-G ±1 seed SD" if index == 0 else None)
        axis.plot(radius, truth[index], color="#111827", linewidth=2.8, label="COMSOL", zorder=6)
        axis.plot(radius, dimension[index], color="#9CA3AF", linewidth=1.8, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, v38_prediction[index], color="#2563EB", linewidth=2.2, linestyle=":", marker="s", markersize=3.0, markevery=3, label="SDF v38")
        axis.plot(radius, v40_prediction[index], color="#7C3AED", linewidth=2.7, marker="o", markersize=3.2, markevery=3, label="Local-frame v40-G")
        note = (
            f"relative L2: dimension {_lookup(errors, case, 'Dimension-UNO', 'relative_l2_error_pct'):.2f}%"
            f"  |  v38 {_lookup(errors, case, 'SDF v38', 'relative_l2_error_pct'):.2f}%"
            f"  |  v40-G {_lookup(errors, case, 'Local-frame v40-G', 'relative_l2_error_pct'):.2f}%"
        )
        if index > 0:
            note += (
                f"\nresponse gain: v38 {_lookup(response, case, 'SDF v38', 'response_norm_ratio_pred_over_comsol'):.2f}"
                f"  |  v40-G {_lookup(response, case, 'Local-frame v40-G', 'response_norm_ratio_pred_over_comsol'):.2f}  (ideal 1.00)"
            )
        axis.text(0.02, 0.025, note, transform=axis.transAxes, fontsize=8.4, color="#475569", bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.94})
        axis.set_xlim(float(radius[0]) - 0.8, float(radius[-1]) + 0.8)
        axis.set_ylim(y_min, y_max)
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Bohm-flux profiles for individual coil-height changes", fontsize=20, weight="bold", y=0.998)
    fig.text(0.5, 0.956, "Shared coil-local analytic-field kernel with low-rank pair interaction; three-seed ensembles", ha="center", fontsize=10.5, color="#64748B")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=9.5)
    fig.subplots_adjust(bottom=0.10, top=0.90, left=0.055, right=0.985)
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_local_frame_green_v40_comparison.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_metric_figure(internal: list[dict[str, Any]], errors: list[dict[str, Any]], response: list[dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    models = ("SDF v38", "Local-frame v40-G")
    colors = {"SDF v38": "#2563EB", "Local-frame v40-G": "#7C3AED"}
    hatches = {"SDF v38": "//", "Local-frame v40-G": ""}
    x = np.arange(2)
    for model_index, model in enumerate(models):
        values = [float(np.mean([row["pair_response_gain_median"] for row in internal if row["model"] == model and row["split"] == split])) for split in ("val", "test")]
        bars = axes[0].bar(x + (model_index - 0.5) * 0.34, values, 0.34, color=colors[model], edgecolor="#334155", linewidth=0.7, hatch=hatches[model], label=model)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8.3, padding=2)
    axes[0].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[0].set_xticks(x, ("val", "test"))
    axes[0].set_ylabel("median predicted / true residual change")
    axes[0].set_title("Internal structure-pair response", weight="bold")
    for model_index, model in enumerate(models):
        values = [_lookup(response, case, model, "response_norm_ratio_pred_over_comsol") for case in CASES[1:]]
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
    fig.suptitle("Local-frame Green v40-G evaluation", fontsize=18, weight="bold", y=0.99)
    fig.text(0.5, 0.90, "Internal checkpoint selection is separated from the existing external individual-height stress test", ha="center", color="#64748B")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"01_local_frame_green_v40_metrics.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_training_figure(histories: dict[int, list[dict[str, Any]]]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    for seed, rows in histories.items():
        sampled = rows[:: max(1, len(rows) // 160)]
        axes[0].plot([int(row["epoch"]) for row in sampled], [float(row["train_loss"]) for row in sampled], linewidth=1.7, label=f"train {seed}")
        axes[0].plot([int(row["epoch"]) for row in sampled], [float(row["val_loss"]) for row in sampled], linewidth=1.7, linestyle="--", label=f"val {seed}")
        axes[1].plot([int(row["epoch"]) for row in sampled], [float(row["val_pair_response_gain_median"]) for row in sampled], linewidth=1.8, label=f"seed {seed}")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("normalized loss")
    axes[0].set_title("Train and validation loss", weight="bold")
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation pair response gain")
    axes[1].set_title("Held-out structural response", weight="bold")
    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8.0, ncol=2)
    fig.suptitle("Local-frame Green v40-G training diagnostics", fontsize=17.5, weight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for suffix, kwargs in (("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"02_local_frame_green_v40_training.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _evaluate(seeds: list[int], state: dict[str, Any], cache: dict[str, np.ndarray], device: torch.device) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    with np.load(v38.HEIGHT_TRUTH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=np.float64)
        truth_external = np.asarray(stored["comsol"], dtype=np.float64)
        dimension_single = np.asarray(stored["dimension"], dtype=np.float64)
        names = tuple(np.asarray(stored["case_names"]).astype(str).tolist())
    if names != CASES:
        raise RuntimeError(f"external case mismatch: {names} vs {CASES}")
    with np.load(v38.V37_ARRAYS, allow_pickle=False) as stored:
        v37_external = np.asarray(stored["interaction_v37"], dtype=np.float64)
    with np.load(V39_ARRAYS, allow_pickle=False) as stored:
        v39a_external = np.asarray(stored["v39a"], dtype=np.float64)
        v39b_external = np.asarray(stored["v39b"], dtype=np.float64)
    with np.load(v38.REPORT_ROOT / "comparison_arrays.npz", allow_pickle=False) as stored:
        v38_external = np.asarray(stored["shared_coil_v38"], dtype=np.float64)
    dimension = np.repeat(dimension_single[None], len(CASES), axis=0)

    internal_rows: list[dict[str, Any]] = []
    per_seed: list[np.ndarray] = []
    external_seed_rows: list[dict[str, Any]] = []
    histories: dict[int, list[dict[str, Any]]] = {}
    layouts: list[list[dict[str, float]]] | None = None
    for seed in seeds:
        model, payload = _restore(seed, device)
        group_prediction = _predict_groups(model, state, device)
        for split in ("val", "test"):
            internal_rows.append({"seed": seed, "split": split, "model": "Local-frame v40-G", **_split_metrics(group_prediction, split, state, cache)})
        external, current_layouts = _external_seed(model, state, device, v37_external)
        per_seed.append(external)
        layouts = current_layouts
        for row in v38._response_metrics(external, truth_external, "Local-frame v40-G"):
            external_seed_rows.append({"seed": seed, **row})
        with (_checkpoint_path(seed).parent / "history.csv").open("r", encoding="utf-8", newline="") as handle:
            histories[seed] = list(csv.DictReader(handle))
        del model, payload
        gc.collect()
        torch.cuda.empty_cache()
    if layouts is None:
        raise RuntimeError("external layouts were not generated")

    # Reuse saved v38 internal rows for the visual baseline; both use the same structure split.
    with (v38.REPORT_ROOT / "internal_pair_response.csv").open("r", encoding="utf-8", newline="") as handle:
        v38_pairs = list(csv.DictReader(handle))
    for seed in seeds:
        for split in ("val", "test"):
            selected = [row for row in v38_pairs if int(row["seed"]) == seed and row["split"] == split]
            internal_rows.append({
                "seed": seed, "split": split, "model": "SDF v38",
                "pair_response_gain_median": float(np.median([float(row["response_gain"]) for row in selected])),
                "pair_direction_cosine_mean": float(np.mean([float(row["direction_cosine"]) for row in selected])),
            })
    per_seed_array = np.asarray(per_seed, dtype=np.float64)
    v40_external = per_seed_array.mean(axis=0)
    errors: list[dict[str, Any]] = []
    response: list[dict[str, Any]] = []
    for model_name, prediction in (
        ("Dimension-UNO", dimension), ("SDF v38", v38_external), ("v39A", v39a_external),
        ("v39B", v39b_external), ("Local-frame v40-G", v40_external),
    ):
        for case_index, case in enumerate(CASES):
            errors.append({"case": case, "model": model_name, "relative_l2_error_pct": v38._relative_l2(prediction[case_index], truth_external[case_index])})
        if model_name != "Dimension-UNO":
            response.extend(v38._response_metrics(prediction, truth_external, model_name))
    _write_csv(REPORT_ROOT / "internal_metrics.csv", internal_rows)
    _write_csv(REPORT_ROOT / "external_profile_errors.csv", errors)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response)
    _write_csv(REPORT_ROOT / "external_seed_response.csv", external_seed_rows)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz", radial_centers=radius, comsol=truth_external,
        dimension=dimension_single, sdf_v38=v38_external, v39a=v39a_external, v39b=v39b_external,
        local_frame_v40=v40_external, local_frame_v40_per_seed=per_seed_array, case_names=np.asarray(CASES),
    )
    mild_gain = _lookup(response, CASES[1], "Local-frame v40-G", "response_norm_ratio_pred_over_comsol")
    strong_gain = _lookup(response, CASES[2], "Local-frame v40-G", "response_norm_ratio_pred_over_comsol")
    decision = "continue" if min(mild_gain, strong_gain) >= 0.60 else "stop"
    summary = {
        "schema": "icp_local_frame_green_v40_evaluation",
        "method": {
            "global_sdf_or_sdf_pca_used": False,
            "physical_coil_local_coordinates": True,
            "analytic_single_coil_aphi_br_bz_bmag_at_wafer": True,
            "shared_continuous_query_kernel": True,
            "low_rank_pair_interaction": True,
            "frozen_v37_absolute_baseline": True,
        },
        "data_guardrails": {
            "labelled_cases": int(len(cache["case_ids"])), "structures": int(len(state["unique_groups"])),
            "new_comsol_teacher_cases": 0,
            "external_height_used_for_gradient_updates": False,
            "external_height_used_for_checkpoint_or_seed_selection": False,
            "external_height_used_for_calibration": False,
            "external_height_role": "previously observed development stress test", "seeds": seeds,
        },
        "decision_gate": {"decision": decision, "required_minimum_response_gain": 0.60, "mild_gain": mild_gain, "strong_gain": strong_gain},
        "internal": internal_rows, "external_profile_errors": errors, "external_response": response,
        "external_seed_response": external_seed_rows,
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _save_main_figure(radius, truth_external, dimension, v38_external, v40_external, per_seed_array, layouts, errors, response)
    _save_metric_figure(internal_rows, errors, response)
    _save_training_figure(histories)
    best_epochs = [int(torch.load(_checkpoint_path(seed), map_location="cpu", weights_only=False)["training"]["best_epoch"]) for seed in seeds]
    internal_v40_val = float(np.mean([row["pair_response_gain_median"] for row in internal_rows if row["model"] == "Local-frame v40-G" and row["split"] == "val"]))
    internal_v40_test = float(np.mean([row["pair_response_gain_median"] for row in internal_rows if row["model"] == "Local-frame v40-G" and row["split"] == "test"]))
    internal_v38_val = float(np.mean([row["pair_response_gain_median"] for row in internal_rows if row["model"] == "SDF v38" and row["split"] == "val"]))
    internal_v38_test = float(np.mean([row["pair_response_gain_median"] for row in internal_rows if row["model"] == "SDF v38" and row["split"] == "test"]))
    report = [
        "# isolated v40-G validation", "",
        f"## Overall assessment: {'continue to the next ablation' if decision == 'continue' else 'partial positive result; primary external-response gate failed'}", "",
        f"Decision gate: **{decision}** (required both external response gains >= 0.60).", "",
        "## Verified results", "",
        f"- Mild response gain: {mild_gain:.4f} (v38: {_lookup(response, CASES[1], 'SDF v38', 'response_norm_ratio_pred_over_comsol'):.4f})",
        f"- Strong response gain: {strong_gain:.4f} (v38: {_lookup(response, CASES[2], 'SDF v38', 'response_norm_ratio_pred_over_comsol'):.4f})",
        f"- Mild profile L2: {_lookup(errors, CASES[1], 'Local-frame v40-G', 'relative_l2_error_pct'):.4f}% (v38: {_lookup(errors, CASES[1], 'SDF v38', 'relative_l2_error_pct'):.4f}%)",
        f"- Strong profile L2: {_lookup(errors, CASES[2], 'Local-frame v40-G', 'relative_l2_error_pct'):.4f}% (v38: {_lookup(errors, CASES[2], 'SDF v38', 'relative_l2_error_pct'):.4f}%)",
        f"- Internal median pair-response gain, val: {internal_v40_val:.4f} (v38: {internal_v38_val:.4f})",
        f"- Internal median pair-response gain, test: {internal_v40_test:.4f} (v38: {internal_v38_test:.4f})",
        f"- External response direction cosine: {_lookup(response, CASES[1], 'Local-frame v40-G', 'response_direction_cosine'):.4f} / {_lookup(response, CASES[2], 'Local-frame v40-G', 'response_direction_cosine'):.4f}",
        f"- Three checkpoints were selected at internal epochs {best_epochs}.", "",
        "## Methodology and guardrails", "",
        "- No global SDF raster or SDF PCA is consumed by v40-G.",
        "- Exact layout CSV geometry and analytic unit-current fields define every coil-local token.",
        "- External individual-height cases were not used for training, checkpoint selection, seed selection, or calibration.",
        "- They are a previously observed development stress test and are not a pristine final test set.",
        "- No additional COMSOL teacher data or PDE residual constraint was used.",
        "", "## Interpretation", "",
        "The coil-local representation improves held-out structure-pair response and absolute height-case profiles, so the representation change is useful. However, its external individual-height response amplitude remains on the v38 plateau. The primary unknown-height claim is therefore not established, and no external-case tuning is justified.",
    ]
    (REPORT_ROOT / "VALIDATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"decision": decision, "mild_gain": mild_gain, "strong_gain": strong_gain}, indent=2), flush=True)


def _smoke(state: dict[str, Any], device: torch.device, args: argparse.Namespace) -> None:
    model = LocalFrameGreenOperator(
        int(state["tokens"].shape[-1]), int(args.token_width), int(args.interaction_rank), int(args.head_width)
    ).to(device)
    output = model(
        torch.from_numpy(state["tokens"][:4]).to(device),
        torch.from_numpy(state["active"][:4]).to(device),
        torch.from_numpy(state["query"]).to(device),
    )
    if output.shape != (4, len(state["query"])) or not torch.isfinite(output).all():
        raise RuntimeError(f"smoke output invalid: {output.shape}")
    if not np.all(np.isfinite(state["tokens"])):
        raise RuntimeError("non-finite local-frame tokens")
    print(
        f"[smoke] token_dim={state['tokens'].shape[-1]} queries={len(state['query'])} "
        f"parameters={sum(p.numel() for p in model.parameters())} "
        f"token_range=({float(np.min(state['tokens'])):.2f},{float(np.max(state['tokens'])):.2f})",
        flush=True,
    )


def main() -> None:
    args = _args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    device = _device()
    cache = v38._load_cache()
    frozen_v37_flux = v38._frozen_v37_predictions(cache, device)
    state = _prepare_state(cache, frozen_v37_flux)
    split_counts = {split: int(np.sum(state["group_splits"] == split)) for split in ("train", "val", "test")}
    print(
        f"[setup] device={device} structures={len(state['unique_groups'])} split={split_counts} "
        f"queries={len(state['query'])} wafer_z=({float(np.min(state['wafer_z'])):.3f},{float(np.max(state['wafer_z'])):.3f}) cm",
        flush=True,
    )
    _smoke(state, device, args)
    if args.stage == "smoke":
        return
    if args.stage in ("train", "all"):
        rows = []
        for seed in seeds:
            rows.append({"seed": seed, **_train_one(seed, state, cache, device, args)})
        _write_csv(REPORT_ROOT / "training_summary.csv", rows)
    if args.stage in ("evaluate", "all"):
        for seed in seeds:
            if not _checkpoint_path(seed).is_file():
                raise FileNotFoundError(_checkpoint_path(seed))
        _evaluate(seeds, state, cache, device)
    print(f"[done] report={REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
