#!/usr/bin/env python3
"""Train and evaluate a position-sensitive full-field ICP pilot.

This experiment is deliberately isolated from the production model.  It uses
only the existing 359 labelled COMSOL cases and the existing structure-level
train/validation/test split.  The locked left/equal/right COMSOL profiles are
opened only by the ``external`` stage.

The pilot tests three changes together:

1. a permutation-invariant *spatial* per-coil encoder (no global SDF pooling),
2. full 44 x 60 vacuum/Aphi/Pabs fields (no PCA bottleneck), and
3. a plasma head that receives complex Aphi, Pabs and vacuum-field context.

This is a validation pilot for the proposed local-coordinate, physics-embedded
operator.  It is not yet a differentiable Maxwell/plasma PDE solver.
"""

from __future__ import annotations

import argparse
import copy
import csv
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
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3  # noqa: E402
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402
from experiments.icp_stage4.axisymmetric_vacuum_field import coil_layout_vacuum_field  # noqa: E402
from plasma_surrogate.preprocessing.spatial_features import part_sdf_maps_from_stack  # noqa: E402


CACHE_PATH = ROOT / "runs/icp_two_route_accuracy_v25/feature_cache_v1.npz"
RUN_ROOT = ROOT / "runs/icp_local_field_operator_v29"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_local_field_operator_v29"
LOCKED_SOURCE = v25.LOCKED_SOURCE / "comparison_arrays.npz"
V25_ARRAYS = ROOT / "reports/icp_conference_materials/uno_two_route_accuracy_v25/comparison_arrays.npz"
V27_ARRAYS = ROOT / "reports/icp_conference_materials/uno_strict_causal_oof_v27/comparison_arrays.npz"

SEEDS = (411, 823, 1237)
CASES = ("left", "anchor", "right")
CASE_TITLES = ("Middle coil: 2.5 cm left", "Original equal spacing", "Middle coil: 2.5 cm right")
RADIAL_BINS = v25.RADIAL_BINS
GRID_H = v25.GRID_H
GRID_W = v25.GRID_W


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "internal", "external", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--epochs", type=int, default=220)
    parser.add_argument("--patience", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=8.0e-4)
    return parser.parse_args()


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the full-field v29 pilot")
    return torch.device("cuda")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _loader(indices: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(1907)
    return DataLoader(
        TensorDataset(torch.as_tensor(indices, dtype=torch.long)),
        batch_size=min(int(batch_size), len(indices)),
        shuffle=shuffle,
        generator=generator if shuffle else None,
    )


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float = 1.0e-2) -> np.ndarray:
    return v25._ridge(np.asarray(x), np.asarray(y), penalty)


def _prepare_state(cache: dict[str, np.ndarray]) -> dict[str, Any]:
    splits = np.asarray(cache["splits"]).astype(str)
    train = splits == "train"
    condition_raw = v25._condition_features(cache["pp"], cache["pp0"], cache["counts"])
    condition_mean = condition_raw[train].mean(axis=0)
    condition_std = condition_raw[train].std(axis=0)
    condition_std[condition_std < 1.0e-8] = 1.0
    condition = (condition_raw - condition_mean) / condition_std

    vacuum_raw = np.asarray(cache["vacuum_fields"], dtype=np.float32)
    vacuum_scale = np.quantile(np.abs(vacuum_raw[train]), 0.90, axis=(0, 2, 3)).astype(np.float32)
    vacuum_scale[vacuum_scale < 1.0e-12] = 1.0
    vacuum = np.arcsinh(vacuum_raw / vacuum_scale[None, :, None, None]).astype(np.float32)

    aphi_raw = np.asarray(cache["aphi_fields"], dtype=np.float32)
    aphi_scale = np.quantile(np.abs(aphi_raw[train]), 0.90, axis=(0, 2, 3)).astype(np.float32)
    aphi_scale[aphi_scale < 1.0e-12] = 1.0
    aphi = np.arcsinh(aphi_raw / aphi_scale[None, :, None, None]).astype(np.float32)

    pabs_raw = np.asarray(cache["pabs_fields"], dtype=np.float32)
    pabs_scale = np.quantile(np.abs(pabs_raw[train]), 0.90, axis=(0, 2, 3)).astype(np.float32)
    pabs_scale[pabs_scale < 1.0e-12] = 1.0
    pabs = np.arcsinh(pabs_raw / pabs_scale[None, :, None, None]).astype(np.float32)

    log_ni = np.log(np.maximum(np.asarray(cache["ni_profiles"]), 1.0e8))
    log_te = np.log(np.maximum(np.asarray(cache["te_effective_profiles"]), 0.01))
    ni_ridge = _ridge(condition[train], log_ni[train])
    te_ridge = _ridge(condition[train], log_te[train])
    ni_base = v25._ridge_predict(condition, ni_ridge)
    te_base = v25._ridge_predict(condition, te_ridge)
    ni_residual = log_ni - ni_base
    te_residual = log_te - te_base
    ni_std = ni_residual[train].std(axis=0).astype(np.float32)
    te_std = te_residual[train].std(axis=0).astype(np.float32)
    ni_std[ni_std < 1.0e-4] = 1.0
    te_std[te_std < 1.0e-4] = 1.0
    profile = np.concatenate([ni_residual / ni_std, te_residual / te_std], axis=1).astype(np.float32)

    return {
        "splits": splits,
        "condition": condition.astype(np.float32),
        "vacuum": vacuum,
        "aphi": aphi,
        "pabs": pabs,
        "profile": profile,
        "condition_mean": condition_mean.astype(np.float32),
        "condition_std": condition_std.astype(np.float32),
        "vacuum_scale": vacuum_scale,
        "aphi_scale": aphi_scale,
        "pabs_scale": pabs_scale,
        "condition_baseline_ni": ni_ridge.astype(np.float32),
        "condition_baseline_te": te_ridge.astype(np.float32),
        "ni_residual_std": ni_std,
        "te_residual_std": te_std,
    }


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(values + self.net(values))


class PerCoilSpatialEncoder(nn.Module):
    """Shared local operator followed by permutation-invariant spatial reduction."""

    def __init__(self, width: int = 16):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(2, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
        )

    def forward(self, coils: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        batch, slots, _, height, width = coils.shape
        encoded = self.shared(coils.reshape(batch * slots, 2, height, width)).reshape(batch, slots, -1, height, width)
        active = (torch.arange(slots, device=coils.device)[None] < counts[:, None]).to(encoded.dtype)
        active5 = active[:, :, None, None, None]
        summed = (encoded * active5).sum(dim=1) / active.sum(dim=1)[:, None, None, None].sqrt().clamp_min(1.0)
        maximum = encoded.masked_fill(active5 < 0.5, -1.0e4).max(dim=1).values
        return torch.cat([summed, maximum], dim=1)


class RadialProfileHead(nn.Module):
    """Preserve radial location while learning which axial layers matter."""

    def __init__(self, channels: int):
        super().__init__()
        self.axial_weights = nn.Conv2d(channels, 1, 1)
        self.radial = nn.Sequential(
            nn.Conv1d(channels + 1, 64, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(64, 64, 5, padding=4, dilation=2),
            nn.GELU(),
            nn.Conv1d(64, 32, 3, padding=1),
            nn.GELU(),
        )
        self.output = nn.Conv1d(32, 2, 1)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.axial_weights(field), dim=2)
        radial = (field * weights).sum(dim=2)
        coordinate = torch.linspace(-1.0, 1.0, radial.shape[-1], device=field.device, dtype=field.dtype)
        coordinate = coordinate[None, None].expand(radial.shape[0], 1, -1)
        radial = self.radial(torch.cat([radial, coordinate], dim=1))
        radial = torch.nn.functional.interpolate(radial, size=RADIAL_BINS, mode="linear", align_corners=True)
        output = self.output(radial)
        return torch.cat([output[:, 0], output[:, 1]], dim=1)


class LocalFieldOperator(nn.Module):
    def __init__(self, condition_dim: int, width: int = 64):
        super().__init__()
        self.coils = PerCoilSpatialEncoder(16)
        self.condition = nn.Sequential(nn.Linear(condition_dim, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
        common_channels = 32 + 4 + 2 + 16
        self.common_stem = nn.Sequential(nn.Conv2d(common_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.common_blocks = nn.Sequential(*(ResidualBlock(width, dilation) for dilation in (1, 2, 4, 2)))

        self.aphi_skip = nn.Conv2d(4 + 16 + 2, 2, 1)
        self.aphi_residual = nn.Sequential(ResidualBlock(width, 2), nn.Conv2d(width, 2, 1))

        pabs_channels = width + 4 + 2 + 1
        self.pabs_stem = nn.Sequential(nn.Conv2d(pabs_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.pabs_blocks = nn.Sequential(ResidualBlock(width, 1), ResidualBlock(width, 4), ResidualBlock(width, 2))
        self.pabs_output = nn.Conv2d(width, 1, 1)

        plasma_channels = width + width + 4 + 2 + 1
        self.plasma_stem = nn.Sequential(nn.Conv2d(plasma_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.plasma_blocks = nn.Sequential(ResidualBlock(width, 1), ResidualBlock(width, 2), ResidualBlock(width, 4))
        self.profile = RadialProfileHead(width)
        self.task_log_variance = nn.Parameter(torch.zeros(4))

    @staticmethod
    def _coordinates(batch: int, height: int, width: int, reference: torch.Tensor) -> torch.Tensor:
        z = torch.linspace(-1.0, 1.0, height, device=reference.device, dtype=reference.dtype)
        r = torch.linspace(-1.0, 1.0, width, device=reference.device, dtype=reference.dtype)
        zz, rr = torch.meshgrid(z, r, indexing="ij")
        return torch.stack([rr, zz])[None].expand(batch, -1, -1, -1)

    def forward(self, coils: torch.Tensor, counts: torch.Tensor, condition: torch.Tensor, vacuum: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, _, height, width = vacuum.shape
        coordinates = self._coordinates(batch, height, width, vacuum)
        condition_map = self.condition(condition)[:, :, None, None].expand(-1, -1, height, width)
        coil_field = self.coils(coils, counts)
        common = self.common_blocks(self.common_stem(torch.cat([coil_field, vacuum, coordinates, condition_map], dim=1)))

        aphi = self.aphi_skip(torch.cat([vacuum, condition_map, coordinates], dim=1)) + self.aphi_residual(common)
        aphi_magnitude = torch.log1p(torch.square(aphi).sum(dim=1, keepdim=True))
        pabs_features = self.pabs_blocks(self.pabs_stem(torch.cat([common, vacuum, aphi, aphi_magnitude], dim=1)))
        pabs = self.pabs_output(pabs_features)
        plasma = self.plasma_blocks(
            self.plasma_stem(torch.cat([common, pabs_features, vacuum, aphi, pabs], dim=1))
        )
        profile = self.profile(plasma)
        return {"aphi": aphi, "pabs": pabs, "profile": profile, "common": common}


def _tensors(cache: dict[str, np.ndarray], state: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "coils": torch.from_numpy(np.asarray(cache["coil_inputs"], dtype=np.float32)).to(device),
        "counts": torch.from_numpy(np.asarray(cache["counts"], dtype=np.int64)).to(device),
        "condition": torch.from_numpy(state["condition"]).to(device),
        "vacuum": torch.from_numpy(state["vacuum"]).to(device),
        "aphi": torch.from_numpy(state["aphi"]).to(device),
        "pabs": torch.from_numpy(state["pabs"]).to(device),
        "profile": torch.from_numpy(state["profile"]).to(device),
        "ni_base": torch.from_numpy(v25._ridge_predict(state["condition"], state["condition_baseline_ni"]).astype(np.float32)).to(device),
        "te_base": torch.from_numpy(v25._ridge_predict(state["condition"], state["condition_baseline_te"]).astype(np.float32)).to(device),
        "ni_std": torch.from_numpy(state["ni_residual_std"]).to(device),
        "te_std": torch.from_numpy(state["te_residual_std"]).to(device),
        "truth_flux": torch.from_numpy(np.asarray(cache["flux_profiles"], dtype=np.float32)).to(device),
    }


def _field_loss(prediction: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    base = nn.functional.smooth_l1_loss(prediction, truth, beta=0.30)
    dx = nn.functional.smooth_l1_loss(prediction[..., 1:] - prediction[..., :-1], truth[..., 1:] - truth[..., :-1], beta=0.20)
    dy = nn.functional.smooth_l1_loss(prediction[..., 1:, :] - prediction[..., :-1, :], truth[..., 1:, :] - truth[..., :-1, :], beta=0.20)
    return base + 0.20 * (dx + dy)


def _flux_from_profile(profile: torch.Tensor, indices: torch.Tensor, tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    log_ni = tensors["ni_base"][indices] + profile[:, :RADIAL_BINS] * tensors["ni_std"][None]
    log_te = tensors["te_base"][indices] + profile[:, RADIAL_BINS:] * tensors["te_std"][None]
    return torch.exp(log_ni) * torch.sqrt(torch.exp(log_te) * v25.E_CHARGE / v25.ARGON_ION_MASS)


def _losses(output: dict[str, torch.Tensor], indices: torch.Tensor, tensors: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    aphi = _field_loss(output["aphi"], tensors["aphi"][indices])
    pabs = _field_loss(output["pabs"], tensors["pabs"][indices])
    profile = nn.functional.smooth_l1_loss(output["profile"], tensors["profile"][indices], beta=0.30)
    flux = _flux_from_profile(output["profile"], indices, tensors)
    truth_flux = tensors["truth_flux"][indices]
    # Bohm flux is O(1e20); scaling before the float32 norm avoids overflow in
    # the squared accumulation while leaving the relative metric unchanged.
    flux_scaled = flux / 1.0e20
    truth_scaled = truth_flux / 1.0e20
    relative = torch.linalg.vector_norm(flux_scaled - truth_scaled, dim=1) / torch.linalg.vector_norm(truth_scaled, dim=1).clamp_min(1.0e-12)
    flux_loss = torch.mean(torch.square(relative))
    raw = torch.stack([aphi, pabs, profile, flux_loss])
    log_variance = torch.clamp(output["task_log_variance"], -3.0, 3.0)
    total = torch.sum(torch.exp(-log_variance) * raw + log_variance)
    return total, {
        "aphi": float(aphi.detach()), "pabs": float(pabs.detach()), "profile": float(profile.detach()),
        "flux_relative_l2_pct": float(relative.mean().detach() * 100.0),
    }


def _forward(model: LocalFieldOperator, indices: torch.Tensor, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output = model(tensors["coils"][indices], tensors["counts"][indices], tensors["condition"][indices], tensors["vacuum"][indices])
    output["task_log_variance"] = model.task_log_variance
    return output


@torch.no_grad()
def _predict(model: LocalFieldOperator, indices: np.ndarray, tensors: dict[str, torch.Tensor], batch_size: int) -> dict[str, np.ndarray]:
    model.eval()
    collected: dict[str, list[np.ndarray]] = {"aphi": [], "pabs": [], "profile": [], "flux": []}
    device = next(model.parameters()).device
    for (batch_indices,) in _loader(indices, batch_size, False):
        idx = batch_indices.to(device)
        output = _forward(model, idx, tensors)
        collected["aphi"].append(output["aphi"].cpu().numpy())
        collected["pabs"].append(output["pabs"].cpu().numpy())
        collected["profile"].append(output["profile"].cpu().numpy())
        collected["flux"].append(_flux_from_profile(output["profile"], idx, tensors).cpu().numpy())
    return {key: np.concatenate(value) for key, value in collected.items()}


def _split_metrics(predicted: dict[str, np.ndarray], indices: np.ndarray, cache: dict[str, np.ndarray], state: dict[str, Any]) -> dict[str, float]:
    errors = v25._relative_l2_each(predicted["flux"], np.asarray(cache["flux_profiles"])[indices])
    aphi_rmse = float(np.sqrt(np.mean(np.square(predicted["aphi"] - state["aphi"][indices]))))
    pabs_rmse = float(np.sqrt(np.mean(np.square(predicted["pabs"] - state["pabs"][indices]))))
    return {
        "case_count": int(len(indices)),
        "mean_flux_relative_l2_pct": float(np.mean(errors)),
        "median_flux_relative_l2_pct": float(np.median(errors)),
        "p90_flux_relative_l2_pct": float(np.quantile(errors, 0.90)),
        "aphi_transformed_rmse": aphi_rmse,
        "pabs_transformed_rmse": pabs_rmse,
    }


def _checkpoint_payload(model: LocalFieldOperator, state: dict[str, Any], seed: int, epoch: int, metrics: dict[str, float]) -> dict[str, Any]:
    array_keys = (
        "condition_mean", "condition_std", "vacuum_scale", "aphi_scale", "pabs_scale",
        "condition_baseline_ni", "condition_baseline_te", "ni_residual_std", "te_residual_std",
    )
    return {
        "schema": "icp_local_field_operator_v29",
        "seed": int(seed),
        "best_epoch": int(epoch),
        "validation": metrics,
        "model_state": copy.deepcopy(model.state_dict()),
        "normalization": {key: np.asarray(state[key]) for key in array_keys},
        "condition_dim": int(state["condition"].shape[1]),
    }


def _train_seed(seed: int, cache: dict[str, np.ndarray], state: dict[str, Any], epochs: int, patience: int, batch_size: int, learning_rate: float, device: torch.device) -> None:
    _seed(seed)
    run_dir = RUN_ROOT / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tensors = _tensors(cache, state, device)
    train = np.flatnonzero(state["splits"] == "train")
    val = np.flatnonzero(state["splits"] == "val")
    model = LocalFieldOperator(state["condition"].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=2.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=4.0e-5)
    best = math.inf
    best_epoch = 0
    stalled = 0
    history: list[dict[str, Any]] = []
    started = time.time()

    for epoch in range(1, int(epochs) + 1):
        model.train()
        totals: list[float] = []
        fluxes: list[float] = []
        for (batch_indices,) in _loader(train, batch_size, True):
            idx = batch_indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = _forward(model, idx, tensors)
            loss, parts = _losses(output, idx, tensors)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            totals.append(float(loss.detach()))
            fluxes.append(parts["flux_relative_l2_pct"])
        scheduler.step()

        predicted = _predict(model, val, tensors, 64)
        validation = _split_metrics(predicted, val, cache, state)
        score = validation["mean_flux_relative_l2_pct"]
        row = {
            "epoch": epoch, "train_total_loss": float(np.mean(totals)),
            "train_flux_relative_l2_pct": float(np.mean(fluxes)),
            "val_flux_relative_l2_pct": score,
            "val_aphi_transformed_rmse": validation["aphi_transformed_rmse"],
            "val_pabs_transformed_rmse": validation["pabs_transformed_rmse"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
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
                f"[seed={seed}] epoch={epoch:03d} train_flux={row['train_flux_relative_l2_pct']:.3f}% "
                f"val_flux={score:.3f}% best={best:.3f}% fields=({row['val_aphi_transformed_rmse']:.3f},"
                f"{row['val_pabs_transformed_rmse']:.3f}) elapsed={time.time()-started:.1f}s",
                flush=True,
            )
        if stalled >= int(patience):
            break
    _write_csv(run_dir / "history.csv", history)
    print(f"[seed={seed}] complete best_epoch={best_epoch} best_val={best:.3f}%", flush=True)


def _restore(path: Path, device: torch.device) -> tuple[LocalFieldOperator, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = LocalFieldOperator(int(payload["condition_dim"])).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def _state_from_payload(payload: dict[str, Any], cache: dict[str, np.ndarray]) -> dict[str, Any]:
    normalization = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    condition_raw = v25._condition_features(cache["pp"], cache["pp0"], cache["counts"])
    condition = (condition_raw - normalization["condition_mean"]) / normalization["condition_std"]
    vacuum = np.arcsinh(
        np.asarray(cache["vacuum_fields"], dtype=np.float32) / normalization["vacuum_scale"][None, :, None, None]
    ).astype(np.float32)
    aphi = np.arcsinh(
        np.asarray(cache["aphi_fields"], dtype=np.float32) / normalization["aphi_scale"][None, :, None, None]
    ).astype(np.float32)
    pabs = np.arcsinh(
        np.asarray(cache["pabs_fields"], dtype=np.float32) / normalization["pabs_scale"][None, :, None, None]
    ).astype(np.float32)
    return {
        **normalization,
        "condition": condition.astype(np.float32), "vacuum": vacuum, "aphi": aphi, "pabs": pabs,
        "profile": _prepare_state(cache)["profile"], "splits": np.asarray(cache["splits"]).astype(str),
    }


def _internal(seeds: list[int], cache: dict[str, np.ndarray], device: torch.device) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        model, payload = _restore(RUN_ROOT / f"seed_{seed}/best.pt", device)
        state = _state_from_payload(payload, cache)
        tensors = _tensors(cache, state, device)
        for split_name in ("val", "test"):
            indices = np.flatnonzero(state["splits"] == split_name)
            metrics = _split_metrics(_predict(model, indices, tensors, 64), indices, cache, state)
            rows.append({"seed": seed, "split": split_name, **metrics})
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    _write_csv(REPORT_ROOT / "internal_metrics.csv", rows)
    return rows


def _external_raw_inputs(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, float]]]]:
    row = next(item for item in v25._rows(v25.DATASET / "index_ignited.csv") if item["case_id"] == v25.ANCHOR_CASE)
    with np.load(v25.DATASET / row["structure_npz"], allow_pickle=False) as stored:
        base = np.asarray(stored["part_mask_stack"], dtype=np.float32)
        r = np.asarray(stored["r_coords"], dtype=np.float32)
        z = np.asarray(stored["z_coords"], dtype=np.float32)
        stored_sdfs = [np.asarray(stored[f"sdf_coil_{slot + 1:02d}"], dtype=np.float32) for slot in range(6)]
    active = v3._active_part_indices(base)
    middle = active[1]
    dr = float(np.median(np.diff(r)))
    layout_path = ROOT / f"data/outputs_icp_stage4_enriched_360/structure/coil_layout/{v25.ANCHOR_CASE}__coil_layout.csv"
    coils_all: list[np.ndarray] = []
    vacuum_all: list[np.ndarray] = []
    layouts: list[list[dict[str, float]]] = []
    counts: list[int] = []
    for shift_cm in (-2.5, 0.0, 2.5):
        pixels = int(round(shift_cm / dr))
        stack = base.copy()
        stack[middle] = v7._shift_mask(base[middle], column_shift=pixels)
        v7._check_no_overlap(stack, active, f"v29 external shift {shift_cm}")
        sdf_maps = part_sdf_maps_from_stack(stack, slot_count=6) if shift_cm != 0.0 else {
            f"sdf_coil_{slot + 1:02d}": stored_sdfs[slot] for slot in range(6)
        }
        per_coil = np.zeros((6, 2, GRID_H, GRID_W), dtype=np.float32)
        for slot in range(6):
            per_coil[slot, 0] = v25._pool(np.tanh(sdf_maps[f"sdf_coil_{slot + 1:02d}"] / 40.0))
            per_coil[slot, 1] = v25._pool(stack[slot])
        layout = v25._active_coils(layout_path, shift_cm)
        vacuum_dict = coil_layout_vacuum_field(
            r_coords=r, z_coords=z, coils=layout, length_unit_to_m=1.0e-2, quadrature_order=1,
        )
        vacuum = np.stack([
            v25._pool(vacuum_dict[key])
            for key in ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit")
        ])
        coils_all.append(per_coil)
        vacuum_all.append(vacuum)
        layouts.append(layout)
        counts.append(len(active))
    condition_raw = v25._condition_features(
        np.full(3, float(row["pp"])), np.full(3, float(row["pp0"])), np.asarray(counts)
    )
    condition = (condition_raw - state["condition_mean"]) / state["condition_std"]
    vacuum = np.arcsinh(
        np.asarray(vacuum_all, dtype=np.float32) / state["vacuum_scale"][None, :, None, None]
    ).astype(np.float32)
    return np.asarray(coils_all), np.asarray(counts), condition.astype(np.float32), vacuum, layouts


@torch.no_grad()
def _external_predict(checkpoint: Path, device: torch.device) -> tuple[np.ndarray, list[list[dict[str, float]]]]:
    model, payload = _restore(checkpoint, device)
    state = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    coils, counts, condition, vacuum, layouts = _external_raw_inputs(state)
    output = model(
        torch.from_numpy(coils).to(device), torch.from_numpy(counts).to(device),
        torch.from_numpy(condition).to(device), torch.from_numpy(vacuum).to(device),
    )
    profile = output["profile"].cpu().numpy()
    _, _, flux = v25._decode_profile(profile, condition, state)
    return flux, layouts


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.dot(first.ravel(), second.ravel()) / max(denominator, 1.0e-30))


def _response_metrics(prediction: np.ndarray, truth: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, case in ((0, "left"), (2, "right")):
        pred_delta = prediction[index] - prediction[1]
        truth_delta = truth[index] - truth[1]
        rows.append({
            "case": case,
            "response_norm_ratio_pred_over_comsol": float(np.linalg.norm(pred_delta) / max(np.linalg.norm(truth_delta), 1.0e-30)),
            "response_direction_cosine": _cosine(pred_delta, truth_delta),
        })
    rows.append({
        "case": "left_vs_right",
        "response_norm_ratio_pred_over_comsol": float(
            (np.linalg.norm(prediction[0] - prediction[1]) / max(np.linalg.norm(prediction[2] - prediction[1]), 1.0e-30))
            / max(np.linalg.norm(truth[0] - truth[1]) / max(np.linalg.norm(truth[2] - truth[1]), 1.0e-30), 1.0e-30)
        ),
        "response_direction_cosine": _cosine(prediction[0] - prediction[1], prediction[2] - prediction[1]),
    })
    return rows


def _draw_layout(axis: plt.Axes, layout: list[dict[str, float]]) -> None:
    for coil in layout:
        axis.add_patch(Rectangle(
            (coil["r_center"] - coil["width"] / 2.0, coil["z_center"] - coil["height"] / 2.0),
            coil["width"], coil["height"], facecolor="#E69F00", edgecolor="#7A4A00", linewidth=1.1,
        ))
    axis.set_xlim(0.0, 30.0)
    z_values = [coil["z_center"] for coil in layout]
    axis.set_ylim(min(z_values) - 1.6, max(z_values) + 1.6)
    axis.set_yticks([])
    axis.set_xlabel("coil radial position r (cm)", fontsize=8)
    axis.tick_params(axis="x", labelsize=7, length=2)
    axis.spines[["top", "right", "left"]].set_visible(False)


def _save_profile_figure(radius: np.ndarray, truth: np.ndarray, dimension: np.ndarray, sdf: np.ndarray, r2: np.ndarray, local: np.ndarray, layouts: list[list[dict[str, float]]], errors: dict[tuple[str, str], float]) -> None:
    fig = plt.figure(figsize=(15.4, 6.7))
    grid = fig.add_gridspec(2, 3, height_ratios=(0.62, 3.2), hspace=0.16, wspace=0.23)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.88, bottom=0.12)
    fig.suptitle("Bohm-flux profiles for unseen coil-position changes", fontsize=17, weight="bold", y=0.965)
    fig.text(0.5, 0.918, "No shifted-geometry COMSOL labels were used for training or model selection.", ha="center", color="#667085", fontsize=10)
    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        _draw_layout(layout_axis, layouts[index])
        layout_axis.set_title(title, fontsize=11.5, weight="bold", pad=4)
        axis = fig.add_subplot(grid[1, index])
        axis.plot(radius, truth[index], color="#111827", linewidth=2.8, label="COMSOL")
        axis.plot(radius, dimension, color="#9CA3AF", linewidth=1.7, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, sdf[index], color="#CC79A7", linewidth=1.6, linestyle=":", label="SDF-UNO v14")
        axis.plot(radius, r2[index], color="#8A6A13", linewidth=1.7, linestyle="-.", label="R2 v25")
        axis.plot(radius, local[index], color="#2F6BFF", linewidth=2.5, label="Local-field SDF v29")
        axis.text(
            0.025, 0.04,
            f"relative L2: local SDF {errors[(case, 'Local-field SDF v29')]:.2f}% | R2 {errors[(case, 'R2 v25')]:.2f}%",
            transform=axis.transAxes, fontsize=8.5, color="#344054",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#D0D5DD", "alpha": 0.94},
        )
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = fig.axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005), ncol=5, frameon=False, fontsize=9)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_local_field_comsol_comparison.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_error_figure(rows: list[dict[str, Any]]) -> None:
    models = ("Dimension-UNO", "SDF-UNO v14", "R2 v25", "Strict v27", "Local-field SDF v29")
    colors = ("#9CA3AF", "#CC79A7", "#8A6A13", "#D55E00", "#2F6BFF")
    values = np.asarray([[next(row["relative_l2_error_pct"] for row in rows if row["case"] == case and row["model"] == model) for model in models] for case in CASES])
    x = np.arange(len(CASES))
    width = 0.16
    fig, axis = plt.subplots(figsize=(10.8, 5.2))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.82, bottom=0.18)
    fig.suptitle("External COMSOL Bohm-profile error", fontsize=16, weight="bold", y=0.96)
    fig.text(0.5, 0.895, "relative L2 error (%); lower is better", ha="center", color="#667085", fontsize=10)
    for index, (model, color) in enumerate(zip(models, colors, strict=True)):
        bars = axis.bar(x + (index - 2) * width, values[:, index], width, label=model, color=color, edgecolor="white")
        axis.bar_label(bars, fmt="%.1f", fontsize=7.8, padding=2)
    axis.set_xticks(x, ("left shift", "equal spacing", "right shift"))
    axis.set_ylabel("relative L2 error (%)")
    axis.set_ylim(0.0, max(15.0, float(values.max()) * 1.18))
    axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5, frameon=False, fontsize=8.5)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"01_external_error_comparison.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_response_figure(response_rows: list[dict[str, Any]]) -> None:
    shift_rows = [row for row in response_rows if row["case"] in ("left", "right")]
    x = np.arange(2)
    ratios = [row["response_norm_ratio_pred_over_comsol"] for row in shift_rows]
    cosines = [row["response_direction_cosine"] for row in shift_rows]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.77, bottom=0.19, wspace=0.28)
    fig.suptitle("Does the predicted profile change by the correct amount and direction?", fontsize=15.5, weight="bold", y=0.96)
    for axis, values, title, ylabel, target in (
        (axes[0], ratios, "Change magnitude", "predicted / COMSOL change norm", 1.0),
        (axes[1], cosines, "Change direction", "cosine similarity to COMSOL", 1.0),
    ):
        bars = axis.bar(x, values, color=("#2F6BFF", "#76A5FF"), width=0.58, edgecolor="#1E429F")
        axis.axhline(target, color="#111827", linestyle="--", linewidth=1.2, label="ideal = 1")
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
        axis.set_xticks(x, ("left shift", "right shift"))
        axis.set_title(title, weight="bold")
        axis.set_ylabel(ylabel)
        axis.set_ylim(min(-0.1, min(values) - 0.15), max(1.15, max(values) + 0.15))
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"02_external_response_fidelity.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_learning_figure(seeds: list[int]) -> None:
    fig, axis = plt.subplots(figsize=(8.8, 4.8))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.82, bottom=0.16)
    fig.suptitle("Structure-holdout validation during training", fontsize=15.5, weight="bold", y=0.96)
    fig.text(0.5, 0.89, "Bohm-profile relative L2 error (%); external left/right cases are not used", ha="center", color="#667085", fontsize=9.5)
    colors = ("#2F6BFF", "#D55E00", "#6B7F2A")
    for seed, color in zip(seeds, colors, strict=True):
        rows = v25._rows(RUN_ROOT / f"seed_{seed}/history.csv")
        axis.plot([float(row["epoch"]) for row in rows], [float(row["val_flux_relative_l2_pct"]) for row in rows], color=color, linewidth=1.7, label=f"seed {seed}")
    axis.set_xlabel("epoch")
    axis.set_ylabel("validation relative L2 error (%)")
    axis.grid(color="#E5E7EB", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"03_internal_learning_curves.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _external(seeds: list[int], device: torch.device) -> None:
    with np.load(LOCKED_SOURCE, allow_pickle=False) as locked:
        radius = np.asarray(locked["radial_centers"], dtype=np.float64)
        truth = np.asarray(locked["comsol_wafer_profiles"], dtype=np.float64)
        dimension = np.asarray(locked["dimension_wafer_profile"], dtype=np.float64)
        sdf = np.asarray(locked["sdf_wafer_profiles"], dtype=np.float64)
    with np.load(V25_ARRAYS, allow_pickle=False) as previous:
        r2 = np.asarray(previous["r2_em_causal"], dtype=np.float64)
    with np.load(V27_ARRAYS, allow_pickle=False) as previous:
        strict = np.asarray(previous["strict_causal_oof"], dtype=np.float64)
    per_seed: list[np.ndarray] = []
    layouts: list[list[dict[str, float]]] | None = None
    for seed in seeds:
        prediction, layouts = _external_predict(RUN_ROOT / f"seed_{seed}/best.pt", device)
        per_seed.append(prediction)
    local = np.mean(np.asarray(per_seed), axis=0)
    models = {
        "Dimension-UNO": np.repeat(dimension[None], 3, axis=0),
        "SDF-UNO v14": sdf,
        "R2 v25": r2,
        "Strict v27": strict,
        "Local-field SDF v29": local,
    }
    rows: list[dict[str, Any]] = []
    error_lookup: dict[tuple[str, str], float] = {}
    for case_index, case in enumerate(CASES):
        for model_name, prediction in models.items():
            error = float(v25._relative_l2_each(prediction[case_index:case_index + 1], truth[case_index:case_index + 1])[0])
            rows.append({"case": case, "model": model_name, "relative_l2_error_pct": error})
            error_lookup[(case, model_name)] = error
    response_rows = _response_metrics(local, truth)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    _write_csv(REPORT_ROOT / "external_metrics.csv", rows)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response_rows)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz", radial_centers=radius, comsol=truth, dimension=dimension,
        sdf_v14=sdf, r2_v25=r2, strict_v27=strict, local_field_v29=local, per_seed=np.asarray(per_seed),
    )
    assert layouts is not None
    _save_profile_figure(radius, truth, dimension, sdf, r2, local, layouts, error_lookup)
    _save_error_figure(rows)
    _save_response_figure(response_rows)
    _save_learning_figure(seeds)

    internal_rows = list(csv.DictReader((REPORT_ROOT / "internal_metrics.csv").open("r", encoding="utf-8")))
    summary = {
        "schema": "icp_local_field_operator_v29_evaluation",
        "data": {"labelled_cases": 359, "new_comsol_teacher_cases": 0, "selection_uses_external": False},
        "architecture": {
            "spatial_per_coil_encoder": True, "global_sdf_pooling": False,
            "full_field_grid": [GRID_H, GRID_W], "pca_field_bottleneck": False,
            "plasma_inputs": ["complex_aphi", "pabs", "vacuum_field", "spatial_coil_features"],
        },
        "internal": internal_rows,
        "external": rows,
        "response": response_rows,
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    local_errors = {case: error_lookup[(case, "Local-field SDF v29")] for case in CASES}
    print("[external] Local-field SDF v29 errors " + ", ".join(f"{case}={value:.3f}%" for case, value in local_errors.items()), flush=True)
    print("[external] response " + json.dumps(response_rows, ensure_ascii=False), flush=True)


def main() -> None:
    args = _args()
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    device = _device()
    print(f"[device] {torch.cuda.get_device_name(device)}", flush=True)
    if not CACHE_PATH.is_file():
        raise FileNotFoundError(f"Run v25 cache stage first: {CACHE_PATH}")
    with np.load(CACHE_PATH, allow_pickle=False) as pack:
        cache = {key: np.asarray(pack[key]) for key in pack.files}
    state = _prepare_state(cache)
    if args.stage == "smoke":
        _train_seed(seeds[0], cache, state, 3, 3, min(8, args.batch_size), args.learning_rate, device)
        _internal([seeds[0]], cache, device)
        return
    if args.stage in ("train", "all"):
        for seed in seeds:
            _train_seed(seed, cache, state, args.epochs, args.patience, args.batch_size, args.learning_rate, device)
    if args.stage in ("internal", "all"):
        _internal(seeds, cache, device)
    if args.stage in ("external", "all"):
        _external(seeds, device)


if __name__ == "__main__":
    main()
