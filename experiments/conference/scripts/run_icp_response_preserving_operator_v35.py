#!/usr/bin/env python3
"""Train and evaluate a response-preserving local-field SDF operator.

This experiment is isolated from the production model and from ``src/``.  It
uses the same 359 labelled COMSOL cases and structure-group split as v29.  The
external per-coil height-gradient COMSOL cases are opened only by the
``external`` stage and are never used for training, early stopping, model
selection, calibration, or post-processing.

The v35 pilot adds three geometry-general mechanisms to v29:

1. per-coil analytic vacuum-field channels alongside each per-coil SDF;
2. query/condition-aware late coil aggregation instead of unconditional max;
3. paired secant learning of the direction and magnitude of structural
   Bohm-response changes using only existing labelled training cases.

The remaining Aphi -> Pabs -> plasma field pipeline is inherited from v29 so
that the comparison isolates response preservation rather than model scale.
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
from experiments.conference.scripts import run_icp_local_field_operator_v29 as v29  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402
from experiments.icp_stage4.axisymmetric_vacuum_field import coil_layout_vacuum_field  # noqa: E402


RUN_ROOT = ROOT / "runs/icp_response_preserving_operator_v35"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_local_field_response_v35"
PER_COIL_CACHE = RUN_ROOT / "per_coil_vacuum_cache_v1.npz"
HEIGHT_TRUTH = ROOT / "reports/icp_conference_materials/uno_local_field_height_gradient_levels_v34/comparison_arrays.npz"
SEEDS = (411, 823, 1237)
CASES = ("anchor", "height_gradient_mild", "height_gradient")
CASE_TITLES = (
    "Equal coil height",
    "Height offsets: -0.25 / 0 / +0.25 cm",
    "Height offsets: -0.50 / 0 / +0.50 cm",
)
RADIAL_BINS = v29.RADIAL_BINS
GRID_H = v29.GRID_H
GRID_W = v29.GRID_W


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("cache", "smoke", "train", "internal", "external", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--base-learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--new-learning-rate", type=float, default=8.0e-4)
    return parser.parse_args()


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"empty rows: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _active_slots(coils: np.ndarray) -> list[int]:
    mask_energy = np.sum(np.abs(np.asarray(coils)[:, 1]), axis=(1, 2))
    return [int(index) for index in np.flatnonzero(mask_energy > 0.5)]


def _build_per_coil_vacuum_cache(cache: dict[str, np.ndarray]) -> np.ndarray:
    """Build deterministic per-coil Aphi/Br/Bz fields for the existing cases."""

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    if PER_COIL_CACHE.is_file():
        with np.load(PER_COIL_CACHE, allow_pickle=False) as stored:
            values = np.asarray(stored["per_coil_vacuum_fields"], dtype=np.float32)
        if values.shape == (len(cache["case_ids"]), 6, 3, GRID_H, GRID_W):
            return values

    index_rows = {row["case_id"]: row for row in v25._rows(v25.DATASET / "index_ignited.csv")}
    case_ids = np.asarray(cache["case_ids"]).astype(str)
    groups = np.asarray(cache["groups"]).astype(str)
    output = np.zeros((len(case_ids), 6, 3, GRID_H, GRID_W), dtype=np.float32)
    unique_groups = sorted(set(groups.tolist()))
    vector_sum_errors: list[float] = []
    started = time.time()

    for group_index, group in enumerate(unique_groups, start=1):
        members = np.flatnonzero(groups == group)
        representative = int(members[0])
        case_id = str(case_ids[representative])
        row = index_rows[case_id]
        with np.load(v25.DATASET / row["structure_npz"], allow_pickle=False) as stored:
            r = np.asarray(stored["r_coords"], dtype=np.float32)
            z = np.asarray(stored["z_coords"], dtype=np.float32)
        layout_path = ROOT / f"data/outputs_icp_stage4_enriched_360/structure/coil_layout/{case_id}__coil_layout.csv"
        layout = v25._active_coils(layout_path, 0.0)
        slots = _active_slots(np.asarray(cache["coil_inputs"])[representative])
        if len(slots) != len(layout):
            raise RuntimeError(f"slot/layout mismatch for {case_id}: {slots} vs {len(layout)}")

        group_fields = np.zeros((6, 3, GRID_H, GRID_W), dtype=np.float32)
        for slot, coil in zip(slots, layout, strict=True):
            field = coil_layout_vacuum_field(
                r_coords=r,
                z_coords=z,
                coils=[coil],
                length_unit_to_m=1.0e-2,
                quadrature_order=1,
            )
            group_fields[slot] = np.stack(
                [v25._pool(field[key]) for key in ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit")]
            ).astype(np.float32)
        output[members] = group_fields[None]

        total_vector = np.sum(group_fields, axis=0)
        cached_vector = np.asarray(cache["vacuum_fields"], dtype=np.float32)[representative, :3]
        error = float(np.linalg.norm(total_vector - cached_vector) / max(np.linalg.norm(cached_vector), 1.0e-30))
        vector_sum_errors.append(error)
        if group_index == 1 or group_index % 10 == 0 or group_index == len(unique_groups):
            print(
                f"[per-coil-cache] {group_index:02d}/{len(unique_groups)} groups "
                f"sum-check={100.0 * error:.5f}% elapsed={time.time() - started:.1f}s",
                flush=True,
            )

    if float(np.max(vector_sum_errors)) > 5.0e-3:
        raise RuntimeError(f"per-coil vacuum vector sum check failed: max={max(vector_sum_errors):.6g}")
    np.savez_compressed(
        PER_COIL_CACHE,
        per_coil_vacuum_fields=output,
        case_ids=case_ids,
        max_vector_sum_relative_error=np.asarray(max(vector_sum_errors)),
    )
    return output


def _prepare_state(cache: dict[str, np.ndarray], per_coil_raw: np.ndarray) -> dict[str, Any]:
    state = v29._prepare_state(cache)
    train = np.asarray(cache["splits"]).astype(str) == "train"
    scales = []
    for channel in range(3):
        values = np.abs(per_coil_raw[train, :, channel]).reshape(-1)
        positive = values[values > 0.0]
        scale = float(np.quantile(positive, 0.90)) if positive.size else 1.0
        scales.append(max(scale, 1.0e-12))
    per_coil_scale = np.asarray(scales, dtype=np.float32)
    state["per_coil_vacuum_scale"] = per_coil_scale
    state["per_coil_vacuum"] = np.arcsinh(
        per_coil_raw / per_coil_scale[None, None, :, None, None]
    ).astype(np.float32)
    return state


class QueryAwarePerCoilEncoder(nn.Module):
    """Shared coil operator with grid-query/condition-aware late aggregation."""

    def __init__(self, context_channels: int, width: int = 16):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(9, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(width + context_channels, width, 1),
            nn.GELU(),
            nn.Conv2d(width, 1, 1),
        )
        self.fusion = nn.Conv2d(2 * width, width, 1)
        with torch.no_grad():
            self.attention[-1].weight.zero_()
            self.attention[-1].bias.zero_()
            self.fusion.weight.zero_()
            self.fusion.bias.zero_()
            for channel in range(width):
                self.fusion.weight[channel, channel, 0, 0] = 0.90
                self.fusion.weight[channel, width + channel, 0, 0] = 0.10

    @staticmethod
    def _geometry_channels(coils: torch.Tensor, per_coil_vacuum: torch.Tensor) -> torch.Tensor:
        sdf = coils[:, :, 0:1]
        mask = coils[:, :, 1:2]
        boundary_fine = torch.exp(-torch.abs(sdf) / 0.15)
        boundary_wide = torch.exp(-torch.abs(sdf) / 0.35)
        grad_r = F.pad(sdf[..., 1:] - sdf[..., :-1], (0, 1, 0, 0))
        grad_z = F.pad(sdf[..., 1:, :] - sdf[..., :-1, :], (0, 0, 0, 1))
        return torch.cat([sdf, mask, boundary_fine, boundary_wide, grad_r, grad_z, per_coil_vacuum], dim=2)

    def forward(
        self,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        batch, slots, _, height, width = coils.shape
        geometry = self._geometry_channels(coils, per_coil_vacuum)
        encoded = self.shared(geometry.reshape(batch * slots, 9, height, width)).reshape(
            batch, slots, -1, height, width
        )
        active = (torch.arange(slots, device=coils.device)[None] < counts[:, None]).to(encoded.dtype)
        active5 = active[:, :, None, None, None]
        summed = (encoded * active5).sum(dim=1) / active.sum(dim=1)[:, None, None, None].sqrt().clamp_min(1.0)
        maximum = encoded.masked_fill(active5 < 0.5, -1.0e4).max(dim=1).values

        context_slots = context[:, None].expand(-1, slots, -1, -1, -1)
        logits = self.attention(
            torch.cat([encoded, context_slots], dim=2).reshape(batch * slots, -1, height, width)
        ).reshape(batch, slots, 1, height, width)
        logits = logits.masked_fill(active5 < 0.5, -1.0e4)
        weights = torch.softmax(logits, dim=1)
        attentive = torch.sum(encoded * weights, dim=1)
        focused = self.fusion(torch.cat([maximum, attentive], dim=1))
        return torch.cat([summed, focused], dim=1)


class ResponsePreservingOperator(nn.Module):
    def __init__(self, condition_dim: int, width: int = 64):
        super().__init__()
        context_channels = 4 + 2 + 16
        self.coils = QueryAwarePerCoilEncoder(context_channels=context_channels, width=16)
        self.condition = nn.Sequential(nn.Linear(condition_dim, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
        common_channels = 32 + 4 + 2 + 16
        self.common_stem = nn.Sequential(nn.Conv2d(common_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.common_blocks = nn.Sequential(*(v29.ResidualBlock(width, dilation) for dilation in (1, 2, 4, 2)))
        self.aphi_skip = nn.Conv2d(4 + 16 + 2, 2, 1)
        self.aphi_residual = nn.Sequential(v29.ResidualBlock(width, 2), nn.Conv2d(width, 2, 1))
        pabs_channels = width + 4 + 2 + 1
        self.pabs_stem = nn.Sequential(nn.Conv2d(pabs_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.pabs_blocks = nn.Sequential(v29.ResidualBlock(width, 1), v29.ResidualBlock(width, 4), v29.ResidualBlock(width, 2))
        self.pabs_output = nn.Conv2d(width, 1, 1)
        plasma_channels = width + width + 4 + 2 + 1
        self.plasma_stem = nn.Sequential(nn.Conv2d(plasma_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.plasma_blocks = nn.Sequential(v29.ResidualBlock(width, 1), v29.ResidualBlock(width, 2), v29.ResidualBlock(width, 4))
        self.profile = v29.RadialProfileHead(width)
        self.task_log_variance = nn.Parameter(torch.zeros(4))

    @staticmethod
    def _coordinates(batch: int, height: int, width: int, reference: torch.Tensor) -> torch.Tensor:
        return v29.LocalFieldOperator._coordinates(batch, height, width, reference)

    def forward(
        self,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
        vacuum: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, _, height, width = vacuum.shape
        coordinates = self._coordinates(batch, height, width, vacuum)
        condition_map = self.condition(condition)[:, :, None, None].expand(-1, -1, height, width)
        context = torch.cat([vacuum, coordinates, condition_map], dim=1)
        coil_field = self.coils(coils, per_coil_vacuum, counts, context)
        common = self.common_blocks(self.common_stem(torch.cat([coil_field, context], dim=1)))
        aphi = self.aphi_skip(torch.cat([vacuum, condition_map, coordinates], dim=1)) + self.aphi_residual(common)
        aphi_magnitude = torch.log1p(torch.square(aphi).sum(dim=1, keepdim=True))
        pabs_features = self.pabs_blocks(self.pabs_stem(torch.cat([common, vacuum, aphi, aphi_magnitude], dim=1)))
        pabs = self.pabs_output(pabs_features)
        plasma = self.plasma_blocks(self.plasma_stem(torch.cat([common, pabs_features, vacuum, aphi, pabs], dim=1)))
        profile = self.profile(plasma)
        return {"aphi": aphi, "pabs": pabs, "profile": profile, "common": common}


def _initialize_from_v29(model: ResponsePreservingOperator, checkpoint: Path, device: torch.device) -> dict[str, Any]:
    baseline, payload = v29._restore(checkpoint, device)
    source = baseline.state_dict()
    target = model.state_dict()
    copied = 0
    with torch.no_grad():
        for key, value in source.items():
            if key == "coils.shared.0.weight":
                target[key].zero_()
                target[key][:, :2].copy_(value)
                copied += 1
            elif key.startswith("coils."):
                if key in target and target[key].shape == value.shape:
                    target[key].copy_(value)
                    copied += 1
            elif key in target and target[key].shape == value.shape:
                target[key].copy_(value)
                copied += 1
        model.load_state_dict(target)
    print(f"[initialization] copied {copied}/{len(source)} v29 tensors from {checkpoint}", flush=True)
    return payload


def _tensors(cache: dict[str, np.ndarray], state: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    tensors = v29._tensors(cache, state, device)
    tensors["per_coil_vacuum"] = torch.from_numpy(np.asarray(state["per_coil_vacuum"], dtype=np.float32)).to(device)
    return tensors


def _forward(model: ResponsePreservingOperator, indices: torch.Tensor, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output = model(
        tensors["coils"][indices],
        tensors["per_coil_vacuum"][indices],
        tensors["counts"][indices],
        tensors["condition"][indices],
        tensors["vacuum"][indices],
    )
    output["task_log_variance"] = model.task_log_variance
    return output


def _log_flux_residual(profile: torch.Tensor, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    ni = profile[:, :RADIAL_BINS] * tensors["ni_std"][None]
    te = profile[:, RADIAL_BINS:] * tensors["te_std"][None]
    return ni + 0.5 * te


def _response_loss(
    first: dict[str, torch.Tensor],
    second: dict[str, torch.Tensor],
    first_indices: torch.Tensor,
    second_indices: torch.Tensor,
    tensors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    predicted_delta = _log_flux_residual(first["profile"], tensors) - _log_flux_residual(second["profile"], tensors)
    truth_delta = _log_flux_residual(tensors["profile"][first_indices], tensors) - _log_flux_residual(
        tensors["profile"][second_indices], tensors
    )
    predicted_norm = torch.linalg.vector_norm(predicted_delta, dim=1).clamp_min(1.0e-5)
    truth_norm = torch.linalg.vector_norm(truth_delta, dim=1).clamp_min(1.0e-5)
    cosine = torch.sum(predicted_delta * truth_delta, dim=1) / (predicted_norm * truth_norm)
    direction = torch.mean(1.0 - cosine)
    amplitude = F.smooth_l1_loss(torch.log(predicted_norm), torch.log(truth_norm), beta=0.25)
    relative = torch.linalg.vector_norm(predicted_delta - truth_delta, dim=1) / truth_norm
    vector = F.smooth_l1_loss(relative, torch.zeros_like(relative), beta=0.30)
    total = direction + amplitude + 0.50 * vector
    return total, {
        "pair_direction_cosine": float(cosine.mean().detach()),
        "pair_gain": float((predicted_norm / truth_norm).mean().detach()),
        "pair_relative_l2_pct": float(relative.mean().detach() * 100.0),
    }


def _make_pairs(indices: np.ndarray, cache: dict[str, np.ndarray], state: dict[str, Any]) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    groups = np.asarray(cache["groups"]).astype(str)
    counts = np.asarray(cache["counts"], dtype=np.int64)
    condition = np.asarray(state["condition"], dtype=np.float64)
    geometry = np.asarray(cache["coil_inputs"], dtype=np.float32)[:, :, :, ::4, ::4].reshape(len(groups), -1)
    pairs: set[tuple[int, int]] = set()
    for first in indices:
        candidates = indices[(groups[indices] != groups[first]) & (counts[indices] == counts[first])]
        if candidates.size == 0:
            continue
        condition_distance = np.linalg.norm(condition[candidates] - condition[first], axis=1)
        nearest_order = np.argsort(condition_distance)[: min(10, len(candidates))]
        nearest = candidates[nearest_order]
        choices = [int(nearest[0])]
        if len(nearest) > 1:
            geometry_distance = np.linalg.norm(geometry[nearest] - geometry[first], axis=1)
            choices.append(int(nearest[int(np.argmax(geometry_distance))]))
        for second in choices:
            pair = (int(first), int(second)) if first < second else (int(second), int(first))
            pairs.add(pair)
    if not pairs:
        raise RuntimeError("no same-count cross-structure response pairs available")
    result = np.asarray(sorted(pairs), dtype=np.int64)
    profile = np.asarray(state["profile"], dtype=np.float64)
    ni_std = np.asarray(state["ni_residual_std"], dtype=np.float64)
    te_std = np.asarray(state["te_residual_std"], dtype=np.float64)
    log_flux_residual = profile[:, :RADIAL_BINS] * ni_std[None] + 0.5 * profile[:, RADIAL_BINS:] * te_std[None]
    norms = np.linalg.norm(log_flux_residual[result[:, 0]] - log_flux_residual[result[:, 1]], axis=1)
    threshold = float(np.quantile(norms, 0.10))
    result = result[norms >= max(threshold, 1.0e-5)]
    return result


@torch.no_grad()
def _predict(
    model: ResponsePreservingOperator,
    indices: np.ndarray,
    tensors: dict[str, torch.Tensor],
    batch_size: int,
) -> dict[str, np.ndarray]:
    model.eval()
    collected: dict[str, list[np.ndarray]] = {"aphi": [], "pabs": [], "profile": [], "flux": []}
    device = next(model.parameters()).device
    for (batch_indices,) in v29._loader(np.asarray(indices), batch_size, False):
        idx = batch_indices.to(device)
        output = _forward(model, idx, tensors)
        collected["aphi"].append(output["aphi"].cpu().numpy())
        collected["pabs"].append(output["pabs"].cpu().numpy())
        collected["profile"].append(output["profile"].cpu().numpy())
        collected["flux"].append(v29._flux_from_profile(output["profile"], idx, tensors).cpu().numpy())
    return {key: np.concatenate(values) for key, values in collected.items()}


def _pair_metrics(predicted_profile: np.ndarray, indices: np.ndarray, pairs: np.ndarray, state: dict[str, Any]) -> dict[str, float]:
    lookup = {int(index): row for row, index in enumerate(np.asarray(indices))}
    available = np.asarray([pair for pair in pairs if int(pair[0]) in lookup and int(pair[1]) in lookup], dtype=np.int64)
    if available.size == 0:
        return {"pair_count": 0, "pair_relative_l2_pct": math.nan, "pair_response_gain": math.nan, "pair_direction_cosine": math.nan}
    ni_std = np.asarray(state["ni_residual_std"], dtype=np.float64)
    te_std = np.asarray(state["te_residual_std"], dtype=np.float64)
    truth_profile = np.asarray(state["profile"], dtype=np.float64)

    def log_flux(values: np.ndarray) -> np.ndarray:
        return values[:, :RADIAL_BINS] * ni_std[None] + 0.5 * values[:, RADIAL_BINS:] * te_std[None]

    pred_all = log_flux(np.asarray(predicted_profile, dtype=np.float64))
    truth_all = log_flux(truth_profile)
    pred_delta = np.asarray([pred_all[lookup[int(a)]] - pred_all[lookup[int(b)]] for a, b in available])
    truth_delta = np.asarray([truth_all[int(a)] - truth_all[int(b)] for a, b in available])
    pred_norm = np.linalg.norm(pred_delta, axis=1)
    truth_norm = np.maximum(np.linalg.norm(truth_delta, axis=1), 1.0e-12)
    relative = np.linalg.norm(pred_delta - truth_delta, axis=1) / truth_norm
    cosine = np.sum(pred_delta * truth_delta, axis=1) / np.maximum(pred_norm * truth_norm, 1.0e-12)
    return {
        "pair_count": int(len(available)),
        "pair_relative_l2_pct": float(100.0 * np.mean(relative)),
        "pair_response_gain": float(np.mean(pred_norm / truth_norm)),
        "pair_direction_cosine": float(np.mean(cosine)),
    }


def _split_metrics(
    predicted: dict[str, np.ndarray],
    indices: np.ndarray,
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    pairs: np.ndarray,
) -> dict[str, float]:
    values = v29._split_metrics(predicted, indices, cache, state)
    values.update(_pair_metrics(predicted["profile"], indices, pairs, state))
    return values


def _checkpoint_payload(
    model: ResponsePreservingOperator,
    state: dict[str, Any],
    seed: int,
    epoch: int,
    metrics: dict[str, float],
) -> dict[str, Any]:
    array_keys = (
        "condition_mean",
        "condition_std",
        "vacuum_scale",
        "aphi_scale",
        "pabs_scale",
        "condition_baseline_ni",
        "condition_baseline_te",
        "ni_residual_std",
        "te_residual_std",
        "per_coil_vacuum_scale",
    )
    return {
        "schema": "icp_response_preserving_operator_v35",
        "seed": int(seed),
        "best_epoch": int(epoch),
        "validation": metrics,
        "model_state": copy.deepcopy(model.state_dict()),
        "normalization": {key: np.asarray(state[key]) for key in array_keys},
        "condition_dim": int(state["condition"].shape[1]),
        "selection_uses_external_height_cases": False,
    }


def _restore(path: Path, device: torch.device) -> tuple[ResponsePreservingOperator, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = ResponsePreservingOperator(int(payload["condition_dim"])).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def _state_from_payload(payload: dict[str, Any], cache: dict[str, np.ndarray], per_coil_raw: np.ndarray) -> dict[str, Any]:
    state = v29._state_from_payload(payload, cache)
    normalization = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    scale = np.asarray(normalization["per_coil_vacuum_scale"], dtype=np.float32)
    state["per_coil_vacuum_scale"] = scale
    state["per_coil_vacuum"] = np.arcsinh(per_coil_raw / scale[None, None, :, None, None]).astype(np.float32)
    return state


def _train_seed(
    seed: int,
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    epochs: int,
    patience: int,
    batch_size: int,
    pair_batch_size: int,
    base_learning_rate: float,
    new_learning_rate: float,
    device: torch.device,
) -> None:
    _seed(seed)
    run_dir = RUN_ROOT / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tensors = _tensors(cache, state, device)
    train = np.flatnonzero(state["splits"] == "train")
    val = np.flatnonzero(state["splits"] == "val")
    train_pairs = _make_pairs(train, cache, state)
    val_pairs = _make_pairs(val, cache, state)
    model = ResponsePreservingOperator(state["condition"].shape[1]).to(device)
    _initialize_from_v29(model, v29.RUN_ROOT / f"seed_{seed}/best.pt", device)

    new_parameters = list(model.coils.attention.parameters()) + list(model.coils.fusion.parameters())
    new_ids = {id(parameter) for parameter in new_parameters}
    base_parameters = [parameter for parameter in model.parameters() if id(parameter) not in new_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_parameters, "lr": float(base_learning_rate)},
            {"params": new_parameters, "lr": float(new_learning_rate)},
        ],
        weight_decay=2.0e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=3.0e-5)
    best = math.inf
    best_epoch = 0
    stalled = 0
    history: list[dict[str, Any]] = []
    started = time.time()

    for epoch in range(1, int(epochs) + 1):
        model.train()
        absolute_losses: list[float] = []
        response_losses: list[float] = []
        response_gains: list[float] = []
        rng = np.random.default_rng(seed * 1000 + epoch)
        shuffled_pairs = train_pairs[rng.permutation(len(train_pairs))]
        pair_cursor = 0
        for (batch_indices,) in v29._loader(train, batch_size, True):
            idx = batch_indices.to(device)
            if pair_cursor + pair_batch_size > len(shuffled_pairs):
                shuffled_pairs = train_pairs[rng.permutation(len(train_pairs))]
                pair_cursor = 0
            pair_batch = shuffled_pairs[pair_cursor : pair_cursor + pair_batch_size]
            pair_cursor += pair_batch_size
            first_idx = torch.as_tensor(pair_batch[:, 0], dtype=torch.long, device=device)
            second_idx = torch.as_tensor(pair_batch[:, 1], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            output = _forward(model, idx, tensors)
            absolute, _ = v29._losses(output, idx, tensors)
            first = _forward(model, first_idx, tensors)
            second = _forward(model, second_idx, tensors)
            response, response_parts = _response_loss(first, second, first_idx, second_idx, tensors)
            scale = torch.clamp(absolute.detach() / response.detach().clamp_min(1.0e-6), 0.10, 10.0)
            ramp = min(1.0, float(epoch) / 12.0)
            loss = absolute + ramp * scale * response
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            absolute_losses.append(float(absolute.detach()))
            response_losses.append(float(response.detach()))
            response_gains.append(response_parts["pair_gain"])
        scheduler.step()

        predicted = _predict(model, val, tensors, 64)
        validation = _split_metrics(predicted, val, cache, state, val_pairs)
        score = float(validation["mean_flux_relative_l2_pct"] + 0.05 * validation["pair_relative_l2_pct"])
        row = {
            "epoch": epoch,
            "train_absolute_loss": float(np.mean(absolute_losses)),
            "train_response_loss": float(np.mean(response_losses)),
            "train_pair_gain": float(np.mean(response_gains)),
            "val_flux_relative_l2_pct": validation["mean_flux_relative_l2_pct"],
            "val_pair_relative_l2_pct": validation["pair_relative_l2_pct"],
            "val_pair_response_gain": validation["pair_response_gain"],
            "val_pair_direction_cosine": validation["pair_direction_cosine"],
            "selection_score": score,
            "base_learning_rate": float(optimizer.param_groups[0]["lr"]),
            "new_learning_rate": float(optimizer.param_groups[1]["lr"]),
        }
        history.append(row)
        if score < best - 1.0e-4:
            best = score
            best_epoch = epoch
            stalled = 0
            torch.save(_checkpoint_payload(model, state, seed, epoch, validation), run_dir / "best.pt")
        else:
            stalled += 1
        if epoch == 1 or epoch % 10 == 0 or stalled >= patience:
            print(
                f"[seed={seed}] epoch={epoch:03d} val={validation['mean_flux_relative_l2_pct']:.3f}% "
                f"pair={validation['pair_relative_l2_pct']:.2f}% gain={validation['pair_response_gain']:.3f} "
                f"cos={validation['pair_direction_cosine']:.3f} best={best:.3f} elapsed={time.time()-started:.1f}s",
                flush=True,
            )
        if stalled >= int(patience):
            break
    _write_csv(run_dir / "history.csv", history)
    print(f"[seed={seed}] complete best_epoch={best_epoch} selection_score={best:.3f}", flush=True)


def _internal(
    seeds: list[int],
    cache: dict[str, np.ndarray],
    per_coil_raw: np.ndarray,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        model, payload = _restore(RUN_ROOT / f"seed_{seed}/best.pt", device)
        state = _state_from_payload(payload, cache, per_coil_raw)
        tensors = _tensors(cache, state, device)
        for split_name in ("val", "test"):
            indices = np.flatnonzero(state["splits"] == split_name)
            pairs = _make_pairs(indices, cache, state)
            metrics = _split_metrics(_predict(model, indices, tensors, 64), indices, cache, state, pairs)
            rows.append({"seed": seed, "split": split_name, **metrics})
    _write_csv(REPORT_ROOT / "internal_metrics.csv", rows)
    return rows


def _external_per_coil_vacuum(
    layouts: list[list[dict[str, float]]],
    scale: np.ndarray,
) -> np.ndarray:
    row = next(item for item in v25._rows(v25.DATASET / "index_ignited.csv") if item["case_id"] == v25.ANCHOR_CASE)
    with np.load(v25.DATASET / row["structure_npz"], allow_pickle=False) as stored:
        r = np.asarray(stored["r_coords"], dtype=np.float32)
        z = np.asarray(stored["z_coords"], dtype=np.float32)
    output = np.zeros((len(layouts), 6, 3, GRID_H, GRID_W), dtype=np.float32)
    for case_index, layout in enumerate(layouts):
        for slot, coil in enumerate(layout):
            field = coil_layout_vacuum_field(
                r_coords=r,
                z_coords=z,
                coils=[coil],
                length_unit_to_m=1.0e-2,
                quadrature_order=1,
            )
            output[case_index, slot] = np.stack(
                [v25._pool(field[key]) for key in ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit")]
            )
    return np.arcsinh(output / scale[None, None, :, None, None]).astype(np.float32)


@torch.no_grad()
def _external_predict(
    checkpoint: Path,
    device: torch.device,
) -> tuple[np.ndarray, list[list[dict[str, float]]]]:
    model, payload = _restore(checkpoint, device)
    state = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    coils, counts, condition, vacuum, layouts, _ = height_v34._raw_inputs(state)
    per_coil = _external_per_coil_vacuum(layouts, np.asarray(state["per_coil_vacuum_scale"], dtype=np.float32))
    output = model(
        torch.from_numpy(coils).to(device),
        torch.from_numpy(per_coil).to(device),
        torch.from_numpy(counts).to(device),
        torch.from_numpy(condition).to(device),
        torch.from_numpy(vacuum).to(device),
    )
    _, _, flux = v25._decode_profile(output["profile"].cpu().numpy(), condition, state)
    return flux, layouts


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    return float(100.0 * np.linalg.norm(np.asarray(prediction) - np.asarray(truth)) / max(np.linalg.norm(truth), 1.0e-30))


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


def _draw_layout(axis: plt.Axes, coils: list[dict[str, float]]) -> None:
    for index, coil in enumerate(coils, start=1):
        rectangle = Rectangle(
            (float(coil["r_center"]) - float(coil["width"]) / 2.0, float(coil["z_center"]) - float(coil["height"]) / 2.0),
            float(coil["width"]),
            float(coil["height"]),
            facecolor="#B9D2FF",
            edgecolor="#1E429F",
            linewidth=1.5,
        )
        axis.add_patch(rectangle)
        axis.text(float(coil["r_center"]), float(coil["z_center"]), str(index), ha="center", va="center", fontsize=8, weight="bold")
    axis.set_xlim(6.5, 19.0)
    z_values = [float(coil["z_center"]) for coil in coils]
    axis.set_ylim(min(z_values) - 1.0, max(z_values) + 1.0)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.spines[:].set_visible(False)


def _save_main_figure(
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    v29_prediction: np.ndarray,
    v35_prediction: np.ndarray,
    layouts: list[list[dict[str, float]]],
    errors: list[dict[str, Any]],
    response: list[dict[str, Any]],
) -> None:
    error_lookup = {(row["case"], row["model"]): float(row["relative_l2_error_pct"]) for row in errors}
    response_lookup = {(row["case"], row["model"]): row for row in response}
    fig = plt.figure(figsize=(15.6, 7.0))
    grid = fig.add_gridspec(2, 3, height_ratios=(0.62, 3.2), hspace=0.16, wspace=0.22)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.87, bottom=0.13)
    fig.suptitle("Bohm-flux response to per-coil height gradients", fontsize=17, weight="bold", y=0.965)
    fig.text(
        0.5,
        0.915,
        "Same 359 labelled cases; external height-gradient COMSOL profiles are used only for final evaluation",
        ha="center",
        color="#667085",
        fontsize=10,
    )
    all_values = np.concatenate([truth.ravel(), dimension.ravel(), v29_prediction.ravel(), v35_prediction.ravel()])
    y_min = float(np.min(all_values)) * 0.94
    y_max = float(np.max(all_values)) * 1.05
    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        _draw_layout(layout_axis, layouts[index])
        layout_axis.set_title(title, fontsize=11.2, weight="bold", pad=3)
        axis = fig.add_subplot(grid[1, index])
        axis.plot(radius, truth[index], color="#111827", linewidth=2.8, label="COMSOL")
        axis.plot(radius, dimension, color="#98A2B3", linewidth=1.7, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, v29_prediction[index], color="#CC79A7", linewidth=1.8, linestyle=":", marker="o", markersize=2.7, markevery=3, label="SDF v29")
        axis.plot(radius, v35_prediction[index], color="#2F6BFF", linewidth=2.5, marker="s", markersize=3.0, markevery=3, label="Response-preserving SDF v35")
        annotation = (
            f"relative L2: v29 {error_lookup[(case, 'SDF v29')]:.2f}%  |  v35 {error_lookup[(case, 'SDF v35')]:.2f}%"
        )
        if case != "anchor":
            r29 = response_lookup[(case, "SDF v29")]
            r35 = response_lookup[(case, "SDF v35")]
            annotation += f"\nresponse gain: v29 {float(r29['response_norm_ratio_pred_over_comsol']):.2f}  |  v35 {float(r35['response_norm_ratio_pred_over_comsol']):.2f}  (ideal 1.00)"
        axis.text(
            0.025,
            0.035,
            annotation,
            transform=axis.transAxes,
            fontsize=8.4,
            color="#344054",
            bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": "#D0D5DD", "alpha": 0.95},
        )
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        axis.set_ylim(y_min, y_max)
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = fig.axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=False, fontsize=9.2)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_height_response_v35_comparison.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_metric_figure(errors: list[dict[str, Any]], response: list[dict[str, Any]]) -> None:
    error_models = ("Dimension-UNO", "SDF v29", "SDF v35")
    colors = {"Dimension-UNO": "#98A2B3", "SDF v29": "#CC79A7", "SDF v35": "#2F6BFF"}
    hatches = {"Dimension-UNO": "//", "SDF v29": "..", "SDF v35": ""}
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.78, bottom=0.20, wspace=0.28)
    fig.suptitle("External height-gradient evaluation metrics", fontsize=16.5, weight="bold", y=0.96)
    fig.text(0.5, 0.895, "COMSOL is used only here; response gain and direction have an ideal value of 1", ha="center", color="#667085", fontsize=9.5)

    x = np.arange(len(CASES))
    width = 0.24
    for model_index, model in enumerate(error_models):
        values = [next(float(row["relative_l2_error_pct"]) for row in errors if row["case"] == case and row["model"] == model) for case in CASES]
        bars = axes[0].bar(x + (model_index - 1) * width, values, width, color=colors[model], edgecolor="#475467", linewidth=0.7, hatch=hatches[model], label=model)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=7.7, padding=2)
    axes[0].set_xticks(x, ("anchor", "mild", "strong"))
    axes[0].set_ylabel("relative L2 error (%)")
    axes[0].set_title("Absolute profile error", weight="bold")
    axes[0].set_ylim(0.0, max(float(row["relative_l2_error_pct"]) for row in errors) * 1.25)

    response_cases = CASES[1:]
    x2 = np.arange(2)
    for model_index, model in enumerate(("SDF v29", "SDF v35")):
        gains = [next(float(row["response_norm_ratio_pred_over_comsol"]) for row in response if row["case"] == case and row["model"] == model) for case in response_cases]
        bars = axes[1].bar(x2 + (model_index - 0.5) * 0.34, gains, 0.34, color=colors[model], edgecolor="#475467", linewidth=0.7, hatch=hatches[model], label=model)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2)
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(x2, ("mild", "strong"))
    axes[1].set_ylabel("predicted / COMSOL response norm")
    axes[1].set_title("Response magnitude", weight="bold")
    axes[1].set_ylim(0.0, 1.18)

    for model_index, model in enumerate(("SDF v29", "SDF v35")):
        cosines = [next(float(row["response_direction_cosine"]) for row in response if row["case"] == case and row["model"] == model) for case in response_cases]
        marker = "o" if model == "SDF v29" else "s"
        axes[2].plot(x2, cosines, marker=marker, linewidth=2.0, color=colors[model], label=model)
        for xpos, value in zip(x2, cosines, strict=True):
            axes[2].text(xpos, value + 0.006, f"{value:.3f}", ha="center", fontsize=8.3, color=colors[model])
    axes[2].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[2].set_xticks(x2, ("mild", "strong"))
    axes[2].set_ylabel("cosine similarity")
    axes[2].set_title("Response direction", weight="bold")
    axes[2].set_ylim(0.90, 1.015)

    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False, fontsize=9)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"01_height_response_metrics_v35.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_learning_figure(seeds: list[int]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.80, bottom=0.16, wspace=0.25)
    fig.suptitle("Structure-holdout learning diagnostics", fontsize=16, weight="bold", y=0.96)
    fig.text(0.5, 0.89, "External height-gradient cases are excluded from checkpoint selection", ha="center", color="#667085", fontsize=9.5)
    colors = ("#2F6BFF", "#D55E00", "#6B7F2A")
    for seed, color in zip(seeds, colors):
        rows = v25._rows(RUN_ROOT / f"seed_{seed}/history.csv")
        epoch = [float(row["epoch"]) for row in rows]
        axes[0].plot(epoch, [float(row["val_flux_relative_l2_pct"]) for row in rows], color=color, linewidth=1.7, label=f"seed {seed}")
        axes[1].plot(epoch, [float(row["val_pair_response_gain"]) for row in rows], color=color, linewidth=1.7, label=f"seed {seed}")
    axes[0].set_title("Absolute Bohm-profile error", weight="bold")
    axes[0].set_ylabel("validation relative L2 (%)")
    axes[1].set_title("Paired structural response gain", weight="bold")
    axes[1].set_ylabel("predicted / labelled response norm")
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.grid(color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.5)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"02_internal_learning_v35.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _external(seeds: list[int], device: torch.device) -> None:
    if not HEIGHT_TRUTH.is_file():
        raise FileNotFoundError(f"fixed v34 height truth is required: {HEIGHT_TRUTH}")
    with np.load(HEIGHT_TRUTH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=np.float64)
        truth = np.asarray(stored["comsol"], dtype=np.float64)
        dimension = np.asarray(stored["dimension"], dtype=np.float64)
        v29_prediction = np.asarray(stored["local_field_v29"], dtype=np.float64)
        names = tuple(np.asarray(stored["case_names"]).astype(str).tolist())
    if names != CASES:
        raise RuntimeError(f"height case order mismatch: {names}")

    per_seed: list[np.ndarray] = []
    layouts: list[list[dict[str, float]]] | None = None
    for seed in seeds:
        prediction, layouts = _external_predict(RUN_ROOT / f"seed_{seed}/best.pt", device)
        per_seed.append(np.asarray(prediction, dtype=np.float64))
        gc.collect()
        torch.cuda.empty_cache()
    v35_prediction = np.mean(np.asarray(per_seed), axis=0)
    models = {
        "Dimension-UNO": np.repeat(dimension[None], len(CASES), axis=0),
        "SDF v29": v29_prediction,
        "SDF v35": v35_prediction,
    }
    errors: list[dict[str, Any]] = []
    for case_index, case in enumerate(CASES):
        for model, values in models.items():
            errors.append(
                {
                    "case": case,
                    "model": model,
                    "relative_l2_error_pct": _relative_l2(values[case_index], truth[case_index]),
                }
            )
    response = _response_metrics(v29_prediction, truth, "SDF v29") + _response_metrics(v35_prediction, truth, "SDF v35")
    seed_rows: list[dict[str, Any]] = []
    for seed, prediction in zip(seeds, per_seed, strict=True):
        for case_index, case in enumerate(CASES):
            seed_rows.append({"seed": seed, "case": case, "relative_l2_error_pct": _relative_l2(prediction[case_index], truth[case_index])})

    _write_csv(REPORT_ROOT / "external_profile_errors.csv", errors)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response)
    _write_csv(REPORT_ROOT / "external_seed_metrics.csv", seed_rows)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz",
        radial_centers=radius,
        comsol=truth,
        dimension=dimension,
        local_field_v29=v29_prediction,
        response_preserving_v35=v35_prediction,
        v35_per_seed=np.asarray(per_seed),
        case_names=np.asarray(CASES),
    )
    assert layouts is not None
    _save_main_figure(radius, truth, dimension, v29_prediction, v35_prediction, layouts, errors, response)
    _save_metric_figure(errors, response)
    _save_learning_figure(seeds)

    internal_rows = list(csv.DictReader((REPORT_ROOT / "internal_metrics.csv").open("r", encoding="utf-8")))
    summary = {
        "schema": "icp_response_preserving_operator_v35_evaluation",
        "data": {
            "labelled_training_cases": 359,
            "new_comsol_teacher_cases": 0,
            "external_height_cases_used_for_selection": False,
            "training_structures_have_common_within_structure_coil_height": True,
        },
        "architecture": {
            "per_coil_sdf": True,
            "per_coil_analytic_vacuum_aphi_br_bz": True,
            "query_condition_aware_late_aggregation": True,
            "paired_structural_secant_learning": True,
            "physics_residual_loss": False,
        },
        "internal": internal_rows,
        "external_profile_errors": errors,
        "external_response": response,
        "external_seed_metrics": seed_rows,
        "artifacts": [
            str(REPORT_ROOT / "00_bohm_flux_height_response_v35_comparison.svg"),
            str(REPORT_ROOT / "00_bohm_flux_height_response_v35_comparison.png"),
            str(REPORT_ROOT / "01_height_response_metrics_v35.svg"),
            str(REPORT_ROOT / "01_height_response_metrics_v35.png"),
            str(REPORT_ROOT / "02_internal_learning_v35.svg"),
            str(REPORT_ROOT / "02_internal_learning_v35.png"),
        ],
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"external_profile_errors": errors, "external_response": response}, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = _args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    device = v29._device()
    print(f"[device] {torch.cuda.get_device_name(device)}", flush=True)
    with np.load(v29.CACHE_PATH, allow_pickle=False) as stored:
        cache = {key: np.asarray(stored[key]) for key in stored.files}
    per_coil_raw = _build_per_coil_vacuum_cache(cache)
    if args.stage == "cache":
        return
    state = _prepare_state(cache, per_coil_raw)
    if args.stage == "smoke":
        _train_seed(
            seeds[0], cache, state, 3, 3, min(8, args.batch_size), min(3, args.pair_batch_size),
            args.base_learning_rate, args.new_learning_rate, device,
        )
        _internal([seeds[0]], cache, per_coil_raw, device)
        return
    if args.stage in ("train", "all"):
        for seed in seeds:
            _train_seed(
                seed, cache, state, args.epochs, args.patience, args.batch_size, args.pair_batch_size,
                args.base_learning_rate, args.new_learning_rate, device,
            )
    if args.stage in ("internal", "all"):
        _internal(seeds, cache, per_coil_raw, device)
    if args.stage in ("external", "all"):
        _external(seeds, device)


if __name__ == "__main__":
    main()
