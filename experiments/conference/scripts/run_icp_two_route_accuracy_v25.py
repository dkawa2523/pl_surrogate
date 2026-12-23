#!/usr/bin/env python3
"""Train and evaluate two isolated, no-new-COMSOL ICP accuracy routes.

R1 is a per-coil set-SDF condition/geometry-residual model.  R2 is a
vacuum-referenced causal latent model:

    per-coil SDF + vacuum field -> complex Aphi -> P_abs -> effective ni/Te
    -> deterministic Bohm flux.

The source dataset, production model code, and locked external COMSOL cases
are never modified.  Model selection uses only the existing structure split.
The locked left/anchor/right COMSOL profiles are opened only by ``evaluate``.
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
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3  # noqa: E402
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7  # noqa: E402
from experiments.icp_stage4.axisymmetric_vacuum_field import coil_layout_vacuum_field  # noqa: E402
from plasma_surrogate.preprocessing.spatial_features import part_sdf_maps_from_stack  # noqa: E402


DATASET = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_vacuum_field_v1"
LOCKED_SOURCE = ROOT / "reports/icp_conference_materials/uno_structure_target_retrained_v14/raw_comparison"
RUN_ROOT = ROOT / "runs/icp_two_route_accuracy_v25"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_two_route_accuracy_v25"
CACHE_PATH = RUN_ROOT / "feature_cache_v1.npz"
ANCHOR_CASE = "case_g023_op03"
BLOCK = 10
GRID_H = 440 // BLOCK
GRID_W = 600 // BLOCK
RADIAL_BINS = 20
WAFER_LAYERS = 10
E_CHARGE = 1.602176634e-19
ARGON_ION_MASS = 39.948 * 1.66053906660e-27
CASES = ("left", "anchor", "right")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("cache", "smoke", "train", "evaluate", "all"), default="all")
    parser.add_argument("--epochs", type=int, default=260)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", default="1237")
    parser.add_argument("--force-cache", action="store_true")
    return parser.parse_args()


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _pool(field: np.ndarray) -> np.ndarray:
    values = np.asarray(field, dtype=np.float32)
    if values.shape != (440, 600):
        raise ValueError(f"expected 440x600 field, got {values.shape}")
    return values.reshape(GRID_H, BLOCK, GRID_W, BLOCK).mean(axis=(1, 3), dtype=np.float32)


def _wafer_selector(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    active = np.asarray(mask, dtype=bool)
    first = np.asarray(
        [np.flatnonzero(active[:, col])[0] if np.any(active[:, col]) else -1 for col in range(active.shape[1])]
    )
    global_first = int(np.min(first[first >= 0]))
    columns = first > global_first
    rows = np.unique(first[columns])
    if rows.size != 1:
        raise ValueError(f"wafer surface is not a single row: {rows.tolist()}")
    row0 = int(rows[0])
    selector = np.zeros_like(active)
    selector[row0 : row0 + WAFER_LAYERS, columns] = active[row0 : row0 + WAFER_LAYERS, columns]
    return selector, columns, first


def _radial_profile(
    field: np.ndarray,
    selector: np.ndarray,
    columns: np.ndarray,
    radius: np.ndarray,
    edges: np.ndarray,
) -> np.ndarray:
    counts = np.sum(selector[:, columns], axis=0)
    column_values = np.sum(np.where(selector, field, 0.0), axis=0)[columns] / np.maximum(counts, 1)
    selected_radius = radius[columns]
    indices = np.clip(np.digitize(selected_radius, edges[1:-1]), 0, edges.size - 2)
    result = np.empty(edges.size - 1, dtype=np.float64)
    for index in range(result.size):
        choose = indices == index
        weights = selected_radius[choose]
        result[index] = np.sum(weights * column_values[choose]) / np.sum(weights)
    return result


def _condition_features(pp: np.ndarray, pp0: np.ndarray, count: np.ndarray) -> np.ndarray:
    x = np.log(np.maximum(np.asarray(pp, dtype=np.float64), 1.0e-12))
    y = np.log(np.maximum(np.asarray(pp0, dtype=np.float64), 1.0e-12))
    c = np.asarray(count, dtype=np.float64) / 6.0
    return np.column_stack([x, y, c, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3])


def _ridge(x: np.ndarray, y: np.ndarray, penalty: float = 1.0e-3) -> np.ndarray:
    design = np.column_stack([np.ones(x.shape[0]), x])
    gram = design.T @ design
    regularizer = float(penalty) * np.eye(gram.shape[0])
    regularizer[0, 0] = 0.0
    return np.linalg.solve(gram + regularizer, design.T @ y)


def _ridge_predict(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(x.shape[0]), x]) @ weights


def _relative_l2_each(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    prediction64 = np.asarray(prediction, dtype=np.float64)
    truth64 = np.asarray(truth, dtype=np.float64)
    return 100.0 * np.linalg.norm(prediction64 - truth64, axis=1) / np.maximum(
        np.linalg.norm(truth64, axis=1), 1.0e-30
    )


def _build_cache(force: bool = False) -> Path:
    if CACHE_PATH.is_file() and not force:
        print(f"[cache] reuse {CACHE_PATH}", flush=True)
        return CACHE_PATH
    if not DATASET.is_dir():
        raise FileNotFoundError(DATASET)
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    rows = _rows(DATASET / "index_ignited.csv")
    with np.load(DATASET / rows[0]["structure_npz"], allow_pickle=False) as structure:
        plasma_mask = np.asarray(structure["mask_plasma"], dtype=bool)
        radius = np.asarray(structure["r_coords"], dtype=np.float64)
    selector, columns, _ = _wafer_selector(plasma_mask)
    selected_radius = radius[columns]
    edges = np.sqrt(np.linspace(selected_radius.min() ** 2, selected_radius.max() ** 2, RADIAL_BINS + 1))

    case_ids: list[str] = []
    groups: list[str] = []
    splits: list[str] = []
    pp: list[float] = []
    pp0: list[float] = []
    counts: list[int] = []
    coil_inputs: list[np.ndarray] = []
    vacuum_fields: list[np.ndarray] = []
    aphi_fields: list[np.ndarray] = []
    pabs_fields: list[np.ndarray] = []
    ni_profiles: list[np.ndarray] = []
    te_effective_profiles: list[np.ndarray] = []
    flux_profiles: list[np.ndarray] = []

    for number, row in enumerate(rows, start=1):
        count = int(round(float(row["nncoil"])))
        with np.load(DATASET / row["structure_npz"], allow_pickle=False) as structure:
            stack = np.asarray(structure["part_mask_stack"], dtype=np.float32)
            per_coil = np.zeros((6, 2, GRID_H, GRID_W), dtype=np.float32)
            for slot in range(6):
                sdf = np.asarray(structure[f"sdf_coil_{slot + 1:02d}"], dtype=np.float32)
                mask = stack[slot] if slot < stack.shape[0] else np.zeros_like(sdf)
                per_coil[slot, 0] = _pool(np.tanh(sdf / 40.0))
                per_coil[slot, 1] = _pool(mask)
            vacuum = np.stack(
                [
                    _pool(np.asarray(structure[key], dtype=np.float32))
                    for key in ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit")
                ]
            )
        with np.load(DATASET / row["fields_npz"], allow_pickle=False) as fields:
            ni = np.asarray(fields["ni"], dtype=np.float64)
            te = np.asarray(fields["Te"], dtype=np.float64)
            aphi = np.stack([_pool(fields["Aphi_real"]), _pool(fields["Aphi_imag"])])
            pabs = _pool(fields["P_abs"])[None]
        flux = np.maximum(ni, 1.0e8) * np.sqrt(np.maximum(te, 0.05) * E_CHARGE / ARGON_ION_MASS)
        ni_profile = _radial_profile(ni, selector, columns, radius, edges)
        flux_profile = _radial_profile(flux, selector, columns, radius, edges)
        te_effective = np.square(flux_profile / np.maximum(ni_profile, 1.0e8)) * ARGON_ION_MASS / E_CHARGE

        case_ids.append(row["case_id"])
        groups.append(row["base_case_id"])
        splits.append(row["source_split"].strip().lower())
        pp.append(float(row["pp"]))
        pp0.append(float(row["pp0"]))
        counts.append(count)
        coil_inputs.append(per_coil)
        vacuum_fields.append(vacuum)
        aphi_fields.append(aphi)
        pabs_fields.append(pabs)
        ni_profiles.append(ni_profile)
        te_effective_profiles.append(te_effective)
        flux_profiles.append(flux_profile)
        if number % 40 == 0 or number == len(rows):
            print(f"[cache] {number}/{len(rows)}", flush=True)

    np.savez_compressed(
        CACHE_PATH,
        case_ids=np.asarray(case_ids),
        groups=np.asarray(groups),
        splits=np.asarray(splits),
        pp=np.asarray(pp, dtype=np.float32),
        pp0=np.asarray(pp0, dtype=np.float32),
        counts=np.asarray(counts, dtype=np.int64),
        coil_inputs=np.asarray(coil_inputs, dtype=np.float32),
        vacuum_fields=np.asarray(vacuum_fields, dtype=np.float32),
        aphi_fields=np.asarray(aphi_fields, dtype=np.float32),
        pabs_fields=np.asarray(pabs_fields, dtype=np.float32),
        ni_profiles=np.asarray(ni_profiles, dtype=np.float32),
        te_effective_profiles=np.asarray(te_effective_profiles, dtype=np.float32),
        flux_profiles=np.asarray(flux_profiles, dtype=np.float32),
        radial_edges=edges.astype(np.float32),
        radial_centers=np.sqrt(0.5 * (edges[:-1] ** 2 + edges[1:] ** 2)).astype(np.float32),
    )
    print(f"[cache] wrote {CACHE_PATH}", flush=True)
    return CACHE_PATH


class PCAState:
    def __init__(self, mean: np.ndarray, components: np.ndarray, score_mean: np.ndarray, score_std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.components = np.asarray(components, dtype=np.float32)
        self.score_mean = np.asarray(score_mean, dtype=np.float32)
        self.score_std = np.asarray(score_std, dtype=np.float32)

    @classmethod
    def fit(cls, data: np.ndarray, components: int, device: torch.device) -> "PCAState":
        values = np.asarray(data, dtype=np.float32)
        mean = values.mean(axis=0)
        centered = torch.from_numpy(values - mean).to(device)
        q = min(int(components) + 8, centered.shape[0] - 1, centered.shape[1])
        _, _, vectors = torch.pca_lowrank(centered, q=q, center=False, niter=5)
        basis = vectors[:, : int(components)].T.detach().cpu().numpy()
        scores = (values - mean) @ basis.T
        score_mean = scores.mean(axis=0)
        score_std = scores.std(axis=0)
        score_std[score_std < 1.0e-6] = 1.0
        return cls(mean, basis, score_mean, score_std)

    def transform(self, data: np.ndarray) -> np.ndarray:
        scores = (np.asarray(data, dtype=np.float32) - self.mean) @ self.components.T
        return (scores - self.score_mean) / self.score_std

    def inverse(self, standardized: np.ndarray) -> np.ndarray:
        scores = np.asarray(standardized) * self.score_std + self.score_mean
        return scores @ self.components + self.mean

    def payload(self) -> dict[str, np.ndarray]:
        return {
            "mean": self.mean,
            "components": self.components,
            "score_mean": self.score_mean,
            "score_std": self.score_std,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PCAState":
        return cls(payload["mean"], payload["components"], payload["score_mean"], payload["score_std"])


class CoilSetEncoder(nn.Module):
    def __init__(self, latent: int = 96):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Linear(48 * 2 * 3, latent),
            nn.LayerNorm(latent),
            nn.GELU(),
        )
        self.combine = nn.Sequential(nn.Linear(2 * latent + 1, latent), nn.GELU(), nn.LayerNorm(latent))

    def forward(self, coils: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        batch, slots = coils.shape[:2]
        encoded = self.encoder(coils.reshape(batch * slots, 2, GRID_H, GRID_W)).reshape(batch, slots, -1)
        active = (torch.arange(slots, device=coils.device)[None] < counts[:, None]).float()
        mean = (encoded * active[:, :, None]).sum(dim=1) / active.sum(dim=1, keepdim=True).clamp_min(1.0)
        masked = encoded.masked_fill(active[:, :, None] < 0.5, -1.0e4)
        maximum = masked.max(dim=1).values
        return self.combine(torch.cat([mean, maximum, counts[:, None].float() / 6.0], dim=1))


class R1SetSDF(nn.Module):
    def __init__(self, condition_dim: int, output_dim: int = 40):
        super().__init__()
        self.coils = CoilSetEncoder(96)
        self.conditions = nn.Sequential(nn.Linear(condition_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(160, 192), nn.GELU(), nn.Dropout(0.08), nn.Linear(192, 128), nn.GELU(), nn.Linear(128, output_dim)
        )

    def forward(self, coils: torch.Tensor, counts: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.coils(coils, counts), self.conditions(condition)], dim=1))


class R2Causal(nn.Module):
    def __init__(
        self,
        condition_dim: int,
        vacuum_dim: int,
        aphi_dim: int,
        pabs_dim: int,
        aphi_ridge: np.ndarray,
        pabs_ridge: np.ndarray,
    ):
        super().__init__()
        self.coils = CoilSetEncoder(96)
        self.conditions = nn.Sequential(nn.Linear(condition_dim, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.vacuum = nn.Sequential(nn.Linear(vacuum_dim, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU())
        common_dim = 96 + 64 + 96
        self.aphi_residual = nn.Sequential(
            nn.Linear(common_dim, 192), nn.GELU(), nn.Dropout(0.08), nn.Linear(192, aphi_dim)
        )
        self.pabs_residual = nn.Sequential(
            nn.Linear(common_dim + aphi_dim, 192), nn.GELU(), nn.Dropout(0.08), nn.Linear(192, pabs_dim)
        )
        self.profile = nn.Sequential(
            nn.Linear(common_dim + aphi_dim + pabs_dim, 256),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(256, 160),
            nn.GELU(),
            nn.Linear(160, 40),
        )
        self.register_buffer("aphi_ridge", torch.as_tensor(aphi_ridge, dtype=torch.float32))
        self.register_buffer("pabs_ridge", torch.as_tensor(pabs_ridge, dtype=torch.float32))

    @staticmethod
    def _linear_ridge(features: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        ones = torch.ones((features.shape[0], 1), device=features.device, dtype=features.dtype)
        return torch.cat([ones, features], dim=1) @ weights

    def forward(
        self,
        coils: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
        vacuum: torch.Tensor,
        aphi_truth: torch.Tensor | None = None,
        pabs_truth: torch.Tensor | None = None,
        teacher_fraction: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        common = torch.cat([self.coils(coils, counts), self.conditions(condition), self.vacuum(vacuum)], dim=1)
        aphi_base = self._linear_ridge(torch.cat([vacuum, condition], dim=1), self.aphi_ridge)
        aphi_delta = self.aphi_residual(common)
        aphi = aphi_base + aphi_delta
        if aphi_truth is not None:
            aphi_used = float(teacher_fraction) * aphi_truth + (1.0 - float(teacher_fraction)) * aphi
        else:
            aphi_used = aphi
        pabs_base = self._linear_ridge(torch.cat([aphi_used, condition], dim=1), self.pabs_ridge)
        pabs_delta = self.pabs_residual(torch.cat([common, aphi_used], dim=1))
        pabs = pabs_base + pabs_delta
        if pabs_truth is not None:
            pabs_used = float(teacher_fraction) * pabs_truth + (1.0 - float(teacher_fraction)) * pabs
        else:
            pabs_used = pabs
        profile = self.profile(torch.cat([common, aphi_used, pabs_used], dim=1))
        return {
            "profile": profile,
            "aphi": aphi,
            "pabs": pabs,
            "aphi_delta": aphi_delta,
            "pabs_delta": pabs_delta,
        }


def _device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the two-route experiment")
    return torch.device("cuda")


def _prepare_training_state(cache: dict[str, np.ndarray], device: torch.device) -> dict[str, Any]:
    split = np.asarray(cache["splits"]).astype(str)
    train = split == "train"
    condition_raw = _condition_features(cache["pp"], cache["pp0"], cache["counts"])
    condition_mean = condition_raw[train].mean(axis=0)
    condition_std = condition_raw[train].std(axis=0)
    condition_std[condition_std < 1.0e-8] = 1.0
    condition = (condition_raw - condition_mean) / condition_std

    vacuum_raw = np.asarray(cache["vacuum_fields"], dtype=np.float32)
    vacuum_scale = np.quantile(np.abs(vacuum_raw[train]), 0.90, axis=(0, 2, 3))
    vacuum_scale[vacuum_scale < 1.0e-12] = 1.0
    vacuum_transformed = np.arcsinh(vacuum_raw / vacuum_scale[None, :, None, None]).reshape(len(split), -1)
    vacuum_pca = PCAState.fit(vacuum_transformed[train], 32, device)
    vacuum = vacuum_pca.transform(vacuum_transformed)

    aphi_raw = np.asarray(cache["aphi_fields"], dtype=np.float32)
    aphi_scale = np.quantile(np.abs(aphi_raw[train]), 0.90, axis=(0, 2, 3))
    aphi_scale[aphi_scale < 1.0e-12] = 1.0
    aphi_transformed = np.arcsinh(aphi_raw / aphi_scale[None, :, None, None]).reshape(len(split), -1)
    aphi_pca = PCAState.fit(aphi_transformed[train], 32, device)
    aphi = aphi_pca.transform(aphi_transformed)

    pabs_raw = np.asarray(cache["pabs_fields"], dtype=np.float32)
    pabs_scale = np.quantile(np.abs(pabs_raw[train]), 0.90, axis=(0, 2, 3))
    pabs_scale[pabs_scale < 1.0e-12] = 1.0
    pabs_transformed = np.arcsinh(pabs_raw / pabs_scale[None, :, None, None]).reshape(len(split), -1)
    pabs_pca = PCAState.fit(pabs_transformed[train], 24, device)
    pabs = pabs_pca.transform(pabs_transformed)

    log_ni = np.log(np.maximum(cache["ni_profiles"], 1.0e8))
    log_te = np.log(np.maximum(cache["te_effective_profiles"], 0.01))
    condition_baseline_ni = _ridge(condition[train], log_ni[train], 1.0e-2)
    condition_baseline_te = _ridge(condition[train], log_te[train], 1.0e-2)
    ni_base = _ridge_predict(condition, condition_baseline_ni)
    te_base = _ridge_predict(condition, condition_baseline_te)
    ni_residual = log_ni - ni_base
    te_residual = log_te - te_base
    ni_residual_std = ni_residual[train].std(axis=0)
    te_residual_std = te_residual[train].std(axis=0)
    ni_residual_std[ni_residual_std < 1.0e-4] = 1.0
    te_residual_std[te_residual_std < 1.0e-4] = 1.0
    profile = np.concatenate(
        [ni_residual / ni_residual_std, te_residual / te_residual_std], axis=1
    ).astype(np.float32)

    aphi_ridge = _ridge(np.concatenate([vacuum[train], condition[train]], axis=1), aphi[train], 1.0e-2)
    pabs_ridge = _ridge(np.concatenate([aphi[train], condition[train]], axis=1), pabs[train], 1.0e-2)
    return {
        "condition": condition.astype(np.float32),
        "vacuum": vacuum.astype(np.float32),
        "aphi": aphi.astype(np.float32),
        "pabs": pabs.astype(np.float32),
        "profile": profile,
        "split": split,
        "condition_mean": condition_mean.astype(np.float32),
        "condition_std": condition_std.astype(np.float32),
        "vacuum_scale": vacuum_scale.astype(np.float32),
        "vacuum_pca": vacuum_pca,
        "aphi_scale": aphi_scale.astype(np.float32),
        "aphi_pca": aphi_pca,
        "pabs_scale": pabs_scale.astype(np.float32),
        "pabs_pca": pabs_pca,
        "condition_baseline_ni": condition_baseline_ni.astype(np.float32),
        "condition_baseline_te": condition_baseline_te.astype(np.float32),
        "ni_residual_std": ni_residual_std.astype(np.float32),
        "te_residual_std": te_residual_std.astype(np.float32),
        "aphi_ridge": aphi_ridge.astype(np.float32),
        "pabs_ridge": pabs_ridge.astype(np.float32),
    }


def _decode_profile(
    profile: np.ndarray,
    condition: np.ndarray,
    state: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(profile, dtype=np.float64)
    ni_base = _ridge_predict(condition, state["condition_baseline_ni"])
    te_base = _ridge_predict(condition, state["condition_baseline_te"])
    log_ni = ni_base + values[:, :RADIAL_BINS] * state["ni_residual_std"]
    log_te = te_base + values[:, RADIAL_BINS:] * state["te_residual_std"]
    ni = np.exp(log_ni)
    te = np.exp(log_te)
    flux = ni * np.sqrt(te * E_CHARGE / ARGON_ION_MASS)
    return ni, te, flux


def _data_loader(indices: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        TensorDataset(torch.as_tensor(indices, dtype=torch.long)),
        batch_size=min(int(batch_size), int(indices.size)),
        shuffle=shuffle,
        drop_last=False,
    )


@torch.no_grad()
def _predict_indices(
    route: str,
    model: nn.Module,
    indices: np.ndarray,
    tensors: dict[str, torch.Tensor],
    batch_size: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    profiles: list[np.ndarray] = []
    extras: dict[str, list[np.ndarray]] = {"aphi": [], "pabs": []}
    for (idx_cpu,) in _data_loader(indices, batch_size, False):
        idx = idx_cpu.to(tensors["coils"].device)
        if route == "r1":
            output = model(tensors["coils"][idx], tensors["counts"][idx], tensors["condition"][idx])
            profiles.append(output.detach().cpu().numpy())
        else:
            output = model(
                tensors["coils"][idx],
                tensors["counts"][idx],
                tensors["condition"][idx],
                tensors["vacuum"][idx],
            )
            profiles.append(output["profile"].detach().cpu().numpy())
            extras["aphi"].append(output["aphi"].detach().cpu().numpy())
            extras["pabs"].append(output["pabs"].detach().cpu().numpy())
    return np.concatenate(profiles), {
        key: np.concatenate(value) if value else np.empty((len(indices), 0)) for key, value in extras.items()
    }


def _validation_score(
    route: str,
    model: nn.Module,
    indices: np.ndarray,
    tensors: dict[str, torch.Tensor],
    state: dict[str, Any],
    truth_flux: np.ndarray,
    batch_size: int,
) -> float:
    profiles, _ = _predict_indices(route, model, indices, tensors, batch_size)
    _, _, flux = _decode_profile(profiles, state["condition"][indices], state)
    return float(np.mean(_relative_l2_each(flux, truth_flux[indices])))


def _checkpoint_payload(
    route: str,
    seed: int,
    model: nn.Module,
    state: dict[str, Any],
    best_epoch: int,
    best_val: float,
    history: list[dict[str, float]],
) -> dict[str, Any]:
    keys = (
        "condition_mean", "condition_std", "vacuum_scale", "aphi_scale", "pabs_scale",
        "condition_baseline_ni", "condition_baseline_te", "ni_residual_std", "te_residual_std",
        "aphi_ridge", "pabs_ridge",
    )
    return {
        "schema": "icp_two_route_accuracy_v25",
        "route": route,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_mean_relative_l2_pct": best_val,
        "model_state": model.state_dict(),
        "arrays": {key: state[key] for key in keys},
        "vacuum_pca": state["vacuum_pca"].payload(),
        "aphi_pca": state["aphi_pca"].payload(),
        "pabs_pca": state["pabs_pca"].payload(),
        "history": history,
        "model_dims": {
            "condition": int(state["condition"].shape[1]),
            "vacuum": int(state["vacuum"].shape[1]),
            "aphi": int(state["aphi"].shape[1]),
            "pabs": int(state["pabs"].shape[1]),
        },
    }


def _train_route(
    route: str,
    seed: int,
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    epochs: int,
    patience: int,
    batch_size: int,
    device: torch.device,
) -> Path:
    _seed(seed)
    split = state["split"]
    train_idx = np.flatnonzero(split == "train")
    val_idx = np.flatnonzero(split == "val")
    tensors = {
        "coils": torch.from_numpy(np.asarray(cache["coil_inputs"], dtype=np.float32)).to(device),
        "counts": torch.from_numpy(np.asarray(cache["counts"], dtype=np.int64)).to(device),
        "condition": torch.from_numpy(state["condition"]).to(device),
        "vacuum": torch.from_numpy(state["vacuum"]).to(device),
        "aphi": torch.from_numpy(state["aphi"]).to(device),
        "pabs": torch.from_numpy(state["pabs"]).to(device),
        "profile": torch.from_numpy(state["profile"]).to(device),
    }
    if route == "r1":
        model: nn.Module = R1SetSDF(state["condition"].shape[1]).to(device)
    else:
        model = R2Causal(
            state["condition"].shape[1],
            state["vacuum"].shape[1],
            state["aphi"].shape[1],
            state["pabs"].shape[1],
            state["aphi_ridge"],
            state["pabs_ridge"],
        ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=5.0e-5)
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict[str, float]] = []
    truth_flux = np.asarray(cache["flux_profiles"], dtype=np.float64)
    profile_std_t = tensors["profile"]

    for epoch in range(1, int(epochs) + 1):
        model.train()
        running = 0.0
        seen = 0
        teacher = max(0.0, 1.0 - epoch / max(1.0, 0.62 * epochs)) if route == "r2" else 0.0
        for (idx_cpu,) in _data_loader(train_idx, batch_size, True):
            idx = idx_cpu.to(device)
            optimizer.zero_grad(set_to_none=True)
            if route == "r1":
                predicted = model(tensors["coils"][idx], tensors["counts"][idx], tensors["condition"][idx])
                profile_loss = nn.functional.smooth_l1_loss(predicted, profile_std_t[idx], beta=0.35)
                loss = profile_loss
            else:
                output = model(
                    tensors["coils"][idx], tensors["counts"][idx], tensors["condition"][idx], tensors["vacuum"][idx],
                    aphi_truth=tensors["aphi"][idx], pabs_truth=tensors["pabs"][idx], teacher_fraction=teacher,
                )
                profile_loss = nn.functional.smooth_l1_loss(output["profile"], profile_std_t[idx], beta=0.35)
                aphi_loss = nn.functional.mse_loss(output["aphi"], tensors["aphi"][idx])
                pabs_loss = nn.functional.mse_loss(output["pabs"], tensors["pabs"][idx])
                residual_guard = 0.002 * (output["aphi_delta"].square().mean() + output["pabs_delta"].square().mean())
                loss = profile_loss + 0.18 * aphi_loss + 0.28 * pabs_loss + residual_guard
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            running += float(loss.detach()) * len(idx)
            seen += len(idx)
        scheduler.step()
        val = _validation_score(route, model, val_idx, tensors, state, truth_flux, batch_size)
        history.append({"epoch": float(epoch), "train_loss": running / max(seen, 1), "val_flux_rel_l2_pct": val, "teacher_fraction": teacher})
        if val < best_val - 1.0e-4:
            best_val = val
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or val <= best_val:
            print(f"[{route} seed={seed}] epoch={epoch:03d} loss={running/max(seen,1):.5f} val={val:.3f}% tf={teacher:.2f}", flush=True)
        if stale >= int(patience):
            print(f"[{route} seed={seed}] early stop at epoch {epoch}", flush=True)
            break
    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    model.load_state_dict(best_state)
    route_dir = RUN_ROOT / route / f"seed_{seed}"
    route_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = route_dir / "best.pt"
    torch.save(_checkpoint_payload(route, seed, model, state, best_epoch, best_val, history), checkpoint)
    with (route_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    return checkpoint


def _restore_state(payload: dict[str, Any]) -> dict[str, Any]:
    state = dict(payload["arrays"])
    state["vacuum_pca"] = PCAState.from_payload(payload["vacuum_pca"])
    state["aphi_pca"] = PCAState.from_payload(payload["aphi_pca"])
    state["pabs_pca"] = PCAState.from_payload(payload["pabs_pca"])
    return state


def _load_model(checkpoint: Path, device: torch.device) -> tuple[str, nn.Module, dict[str, Any], dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    route = str(payload["route"])
    state = _restore_state(payload)
    dims = payload["model_dims"]
    if route == "r1":
        model: nn.Module = R1SetSDF(int(dims["condition"])).to(device)
    else:
        model = R2Causal(
            int(dims["condition"]), int(dims["vacuum"]), int(dims["aphi"]), int(dims["pabs"]),
            state["aphi_ridge"], state["pabs_ridge"],
        ).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return route, model, state, payload


def _evaluate_internal(checkpoint: Path, cache: dict[str, np.ndarray], device: torch.device) -> dict[str, Any]:
    route, model, stored, payload = _load_model(checkpoint, device)
    condition_raw = _condition_features(cache["pp"], cache["pp0"], cache["counts"])
    condition = (condition_raw - stored["condition_mean"]) / stored["condition_std"]
    vacuum_raw = np.asarray(cache["vacuum_fields"], dtype=np.float32)
    vacuum_transformed = np.arcsinh(vacuum_raw / stored["vacuum_scale"][None, :, None, None]).reshape(len(condition), -1)
    vacuum = stored["vacuum_pca"].transform(vacuum_transformed)
    tensors = {
        "coils": torch.from_numpy(np.asarray(cache["coil_inputs"], dtype=np.float32)).to(device),
        "counts": torch.from_numpy(np.asarray(cache["counts"], dtype=np.int64)).to(device),
        "condition": torch.from_numpy(condition.astype(np.float32)).to(device),
        "vacuum": torch.from_numpy(vacuum.astype(np.float32)).to(device),
    }
    state = dict(stored, condition=condition.astype(np.float32))
    results: dict[str, Any] = {"route": route, "seed": int(payload["seed"]), "best_epoch": int(payload["best_epoch"])}
    for split_name in ("val", "test"):
        idx = np.flatnonzero(np.asarray(cache["splits"]).astype(str) == split_name)
        profiles, extras = _predict_indices(route, model, idx, tensors, 64)
        _, _, flux = _decode_profile(profiles, condition[idx], state)
        errors = _relative_l2_each(flux, np.asarray(cache["flux_profiles"])[idx])
        part: dict[str, Any] = {
            "case_count": int(len(idx)),
            "mean_flux_relative_l2_pct": float(np.mean(errors)),
            "median_flux_relative_l2_pct": float(np.median(errors)),
            "p90_flux_relative_l2_pct": float(np.quantile(errors, 0.9)),
        }
        if route == "r2":
            aphi_raw = np.asarray(cache["aphi_fields"], dtype=np.float32)
            aphi_transformed = np.arcsinh(aphi_raw / stored["aphi_scale"][None, :, None, None]).reshape(len(condition), -1)
            aphi_truth = stored["aphi_pca"].transform(aphi_transformed)[idx]
            pabs_raw = np.asarray(cache["pabs_fields"], dtype=np.float32)
            pabs_transformed = np.arcsinh(pabs_raw / stored["pabs_scale"][None, :, None, None]).reshape(len(condition), -1)
            pabs_truth = stored["pabs_pca"].transform(pabs_transformed)[idx]
            part["aphi_latent_rmse"] = float(np.sqrt(np.mean(np.square(extras["aphi"] - aphi_truth))))
            part["pabs_latent_rmse"] = float(np.sqrt(np.mean(np.square(extras["pabs"] - pabs_truth))))
        results[split_name] = part
    return results


def _active_coils(layout_path: Path, middle_shift_cm: float) -> list[dict[str, float]]:
    rows = _rows(layout_path)
    coils: list[dict[str, float]] = []
    active_rows = [row for row in rows if int(float(row.get("active", 0) or 0)) == 1]
    for index, row in enumerate(active_rows):
        coil = {key: float(row[key]) for key in ("r_center", "z_center", "width", "height")}
        if index == len(active_rows) // 2:
            coil["r_center"] += float(middle_shift_cm)
        coils.append(coil)
    return coils


def _external_inputs(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    row = next(item for item in _rows(DATASET / "index_ignited.csv") if item["case_id"] == ANCHOR_CASE)
    with np.load(DATASET / row["structure_npz"], allow_pickle=False) as stored_structure:
        base = np.asarray(stored_structure["part_mask_stack"], dtype=np.float32)
        r = np.asarray(stored_structure["r_coords"], dtype=np.float32)
        z = np.asarray(stored_structure["z_coords"], dtype=np.float32)
        stored_sdfs = [np.asarray(stored_structure[f"sdf_coil_{slot + 1:02d}"], dtype=np.float32) for slot in range(6)]
    active = v3._active_part_indices(base)
    middle = active[1]
    dr = float(np.median(np.diff(r)))
    shifts = (-2.5, 0.0, 2.5)
    coils_all: list[np.ndarray] = []
    vacuum_all: list[np.ndarray] = []
    counts: list[int] = []
    layout = ROOT / f"data/outputs_icp_stage4_enriched_360/structure/coil_layout/{ANCHOR_CASE}__coil_layout.csv"
    for shift_cm in shifts:
        pixels = int(round(shift_cm / dr))
        stack = np.asarray(base, dtype=np.float32).copy()
        stack[middle] = v7._shift_mask(base[middle], column_shift=pixels)
        v7._check_no_overlap(stack, active, f"external shift {shift_cm}")
        sdf_maps = part_sdf_maps_from_stack(stack, slot_count=6) if shift_cm != 0.0 else {
            f"sdf_coil_{slot + 1:02d}": stored_sdfs[slot] for slot in range(6)
        }
        per_coil = np.zeros((6, 2, GRID_H, GRID_W), dtype=np.float32)
        for slot in range(6):
            per_coil[slot, 0] = _pool(np.tanh(sdf_maps[f"sdf_coil_{slot + 1:02d}"] / 40.0))
            per_coil[slot, 1] = _pool(stack[slot])
        vacuum_dict = coil_layout_vacuum_field(
            r_coords=np.asarray(r, dtype=np.float32),
            z_coords=np.asarray(z, dtype=np.float32),
            coils=_active_coils(layout, shift_cm),
            length_unit_to_m=1.0e-2,
            quadrature_order=1,
        )
        vacuum_all.append(
            np.stack([_pool(vacuum_dict[key]) for key in ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit")])
        )
        coils_all.append(per_coil)
        counts.append(len(active))
    condition_raw = _condition_features(
        np.full(3, float(row["pp"])), np.full(3, float(row["pp0"])), np.asarray(counts)
    )
    condition = (condition_raw - state["condition_mean"]) / state["condition_std"]
    vacuum_raw = np.asarray(vacuum_all, dtype=np.float32)
    vacuum_transformed = np.arcsinh(vacuum_raw / state["vacuum_scale"][None, :, None, None]).reshape(3, -1)
    vacuum = state["vacuum_pca"].transform(vacuum_transformed)
    diagnostics = {"pixel_shift_for_2p5cm": float(round(2.5 / dr)), "grid_dr_cm": dr}
    return np.asarray(coils_all), np.asarray(counts), condition.astype(np.float32), vacuum.astype(np.float32), diagnostics


def _external_predict(checkpoint: Path, device: torch.device) -> tuple[np.ndarray, dict[str, Any]]:
    route, model, state, payload = _load_model(checkpoint, device)
    coils, counts, condition, vacuum, diagnostics = _external_inputs(state)
    with torch.no_grad():
        coils_t = torch.from_numpy(coils).to(device)
        counts_t = torch.from_numpy(counts).to(device)
        condition_t = torch.from_numpy(condition).to(device)
        if route == "r1":
            profile = model(coils_t, counts_t, condition_t).cpu().numpy()
        else:
            profile = model(coils_t, counts_t, condition_t, torch.from_numpy(vacuum).to(device))["profile"].cpu().numpy()
    _, _, flux = _decode_profile(profile, condition, state)
    return flux, {"route": route, "seed": int(payload["seed"]), **diagnostics}


def _save_figure(
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    v14_sdf: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    out_dir: Path,
) -> None:
    colors = {"COMSOL": "#171A1F", "Dimension-UNO": "#0072B2", "SDF v14": "#A0A7B4", "R1 set-SDF": "#D55E00", "R2 EM-causal": "#6B7F2A"}
    styles = {"COMSOL": "-", "Dimension-UNO": ":", "SDF v14": "--", "R1 set-SDF": "-.", "R2 EM-causal": "-"}
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.76, bottom=0.18, wspace=0.12)
    fig.text(0.045, 0.965, "Bohm flux: locked COMSOL comparison of the two accuracy routes", fontsize=18, weight="bold", va="top")
    fig.text(0.045, 0.915, "Same operating point and 20 equal-area radial bins; the external three structures were not used for training or model selection.", fontsize=10, color="#667085", va="top")
    case_titles = ("Middle coil shifted left 2.5 cm", "Original equal spacing", "Middle coil shifted right 2.5 cm")
    for index, axis in enumerate(axes):
        series = {
            "COMSOL": truth[index],
            "Dimension-UNO": dimension,
            "SDF v14": v14_sdf[index],
            "R1 set-SDF": r1[index],
            "R2 EM-causal": r2[index],
        }
        for name, values in series.items():
            axis.plot(radius, values / 1.0e20, label=name, color=colors[name], linestyle=styles[name], linewidth=2.6 if name in {"COMSOL", "R2 EM-causal"} else 2.0)
        axis.set_title(case_titles[index], fontsize=10.5, weight="bold")
        axis.set_xlabel("Wafer radius r (cm)")
        axis.grid(axis="y", color="#D8DEE9", linewidth=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        errors = {name: float(_relative_l2_each(values[None], truth[index][None])[0]) for name, values in series.items() if name != "COMSOL"}
        axis.text(0.03, 0.04, "Relative L2\n" + "\n".join([f"{name}: {value:.2f}%" for name, value in errors.items()]), transform=axis.transAxes, fontsize=7.8, va="bottom", bbox={"facecolor": "white", "edgecolor": "#D8DEE9", "alpha": 0.93})
    axes[0].set_ylabel(r"Bohm ion flux ($10^{20}$ m$^{-2}$ s$^{-1}$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.85), ncol=5, frameon=False, fontsize=9)
    for suffix, kwargs in (("png", {"dpi": 240}), ("svg", {}), ("pdf", {})):
        fig.savefig(out_dir / f"00_bohm_flux_two_route_comsol_comparison.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_error_bars(metric_rows: list[dict[str, Any]], out_dir: Path) -> None:
    model_order = ("Dimension-UNO", "SDF v14", "R1 set-SDF", "R2 EM-causal")
    colors = ("#0072B2", "#A0A7B4", "#D55E00", "#6B7F2A")
    x = np.arange(len(CASES), dtype=np.float64)
    width = 0.19
    fig, axis = plt.subplots(figsize=(10.8, 5.2))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.78, bottom=0.16)
    fig.text(0.05, 0.965, "External COMSOL Bohm-profile error by coil layout", fontsize=17, weight="bold", va="top")
    fig.text(0.05, 0.905, "Lower is better; identical vertical scale for all models and structures.", color="#667085", fontsize=9.5, va="top")
    for model_index, (model, color) in enumerate(zip(model_order, colors, strict=True)):
        values = [
            float(next(row["relative_l2_error_pct"] for row in metric_rows if row["case"] == case and row["model"] == model))
            for case in CASES
        ]
        positions = x + (model_index - 1.5) * width
        bars = axis.bar(positions, values, width=width, color=color, edgecolor="#172033", linewidth=0.6, label=model)
        axis.bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=2, fontsize=8)
    axis.set_xticks(x, ("Left shift", "Equal spacing", "Right shift"))
    axis.set_ylabel("Bohm-profile relative L2 error (%)")
    axis.set_ylim(0.0, 1.18 * max(float(row["relative_l2_error_pct"]) for row in metric_rows))
    axis.grid(axis="y", color="#D8DEE9", linewidth=0.75)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.09), fontsize=8.5)
    for suffix, kwargs in (("png", {"dpi": 240}), ("svg", {}), ("pdf", {})):
        fig.savefig(out_dir / f"01_external_error_by_structure.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_learning_curves(seeds: list[int], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.76, bottom=0.16, wspace=0.22)
    fig.text(0.045, 0.965, "Validation-selected learning curves", fontsize=17, weight="bold", va="top")
    fig.text(0.045, 0.905, "Existing 36-case structure-holdout validation only; lower Bohm-profile relative L2 is better.", color="#667085", fontsize=9.5, va="top")
    for axis, route, title, color in zip(axes, ("r1", "r2"), ("R1 per-coil set-SDF", "R2 vacuum-referenced EM causal"), ("#D55E00", "#6B7F2A"), strict=True):
        for line_index, seed in enumerate(seeds):
            payload = torch.load(RUN_ROOT / route / f"seed_{seed}" / "best.pt", map_location="cpu", weights_only=False)
            history = payload["history"]
            epochs = np.asarray([row["epoch"] for row in history], dtype=np.float64)
            values = np.asarray([row["val_flux_rel_l2_pct"] for row in history], dtype=np.float64)
            axis.plot(epochs, values, color=color, alpha=0.38 + 0.18 * line_index, linewidth=1.5, label=f"seed {seed}")
            best_epoch = int(payload["best_epoch"])
            best_value = float(payload["best_validation_mean_relative_l2_pct"])
            axis.scatter([best_epoch], [best_value], color=color, edgecolor="#172033", s=34, zorder=4)
        axis.set_title(title, fontsize=11, weight="bold")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Validation relative L2 (%)")
        axis.grid(color="#D8DEE9", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=8)
    for suffix, kwargs in (("png", {"dpi": 240}), ("svg", {}), ("pdf", {})):
        fig.savefig(out_dir / f"02_validation_learning_curves.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _evaluate_all(seeds: list[int], cache: dict[str, np.ndarray], device: torch.device) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    internal: list[dict[str, Any]] = []
    external_by_route: dict[str, list[np.ndarray]] = {"r1": [], "r2": []}
    inference_meta: list[dict[str, Any]] = []
    for route in ("r1", "r2"):
        for seed in seeds:
            checkpoint = RUN_ROOT / route / f"seed_{seed}" / "best.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            internal.append(_evaluate_internal(checkpoint, cache, device))
            prediction, meta = _external_predict(checkpoint, device)
            external_by_route[route].append(prediction)
            inference_meta.append(meta)

    r1 = np.mean(np.stack(external_by_route["r1"]), axis=0)
    r2 = np.mean(np.stack(external_by_route["r2"]), axis=0)
    with np.load(LOCKED_SOURCE / "comparison_arrays.npz", allow_pickle=False) as pack:
        radius = np.asarray(pack["radial_centers"], dtype=np.float64)
        truth = np.asarray(pack["comsol_wafer_profiles"], dtype=np.float64)
        dimension = np.asarray(pack["dimension_wafer_profile"], dtype=np.float64)
        v14_sdf = np.asarray(pack["sdf_wafer_profiles"], dtype=np.float64)
    _save_figure(radius, truth, dimension, v14_sdf, r1, r2, REPORT_ROOT)
    _save_learning_curves(seeds, REPORT_ROOT)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz", radial_centers=radius, comsol=truth, dimension=dimension,
        sdf_v14=v14_sdf, r1_set_sdf=r1, r2_em_causal=r2,
    )
    metric_rows: list[dict[str, Any]] = []
    models = {"Dimension-UNO": np.repeat(dimension[None], 3, axis=0), "SDF v14": v14_sdf, "R1 set-SDF": r1, "R2 EM-causal": r2}
    for case_index, case in enumerate(CASES):
        for model_name, values in models.items():
            metric_rows.append({"case": case, "model": model_name, "relative_l2_error_pct": float(_relative_l2_each(values[case_index][None], truth[case_index][None])[0])})
    _save_error_bars(metric_rows, REPORT_ROOT)
    response_rows: list[dict[str, Any]] = []
    for model_name, values in models.items():
        for case_index, case in ((0, "left"), (2, "right")):
            truth_delta = truth[case_index] - truth[1]
            predicted_delta = values[case_index] - values[1]
            denominator = max(float(np.linalg.norm(truth_delta)), 1.0e-30)
            pred_norm = float(np.linalg.norm(predicted_delta))
            cosine = float(
                np.dot(predicted_delta, truth_delta)
                / max(pred_norm * float(np.linalg.norm(truth_delta)), 1.0e-30)
            )
            response_rows.append(
                {
                    "case": case,
                    "model": model_name,
                    "change_relative_l2_error_pct": 100.0 * float(np.linalg.norm(predicted_delta - truth_delta)) / denominator,
                    "predicted_to_comsol_change_norm_ratio": pred_norm / denominator,
                    "change_cosine": cosine,
                }
            )
    with (REPORT_ROOT / "external_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    with (REPORT_ROOT / "external_response_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(response_rows[0]))
        writer.writeheader()
        writer.writerows(response_rows)
    summary = {
        "schema": "icp_two_route_accuracy_v25_evaluation",
        "training_cases_added": 0,
        "selection_split": "existing structure-holdout validation only",
        "external_comsol_used_for_selection": False,
        "seeds": seeds,
        "internal": internal,
        "external": metric_rows,
        "external_response": response_rows,
        "inference_geometry_diagnostics": inference_meta,
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    r2_external = {row["case"]: row["relative_l2_error_pct"] for row in metric_rows if row["model"] == "R2 EM-causal"}
    r1_external = {row["case"]: row["relative_l2_error_pct"] for row in metric_rows if row["model"] == "R1 set-SDF"}
    r2_internal_test = [item["test"]["mean_flux_relative_l2_pct"] for item in internal if item["route"] == "r2"]
    readme = f"""# Two-route ICP accuracy experiment v25

No COMSOL training cases were added. Both routes used the existing 287/36/36 structure split and seeds {', '.join(str(seed) for seed in seeds)}.

## Result

- R1 set-SDF external error: left {r1_external['left']:.2f}%, equal {r1_external['anchor']:.2f}%, right {r1_external['right']:.2f}%.
- R2 EM-causal external error: left {r2_external['left']:.2f}%, equal {r2_external['anchor']:.2f}%, right {r2_external['right']:.2f}%.
- R2 mean internal test error across seeds: {float(np.mean(r2_internal_test)):.2f}%.
- R2 fixes the left/right response direction, but response amplitude remains attenuated; it does not yet pass the predeclared all-three-structures criterion.

## Files

- `00_bohm_flux_two_route_comsol_comparison.svg`: COMSOL and all model profiles.
- `01_external_error_by_structure.svg`: direct error comparison.
- `02_validation_learning_curves.svg`: validation-only model selection.
- `external_metrics.csv`: absolute profile errors.
- `external_response_metrics.csv`: shift-minus-anchor response diagnostics.
- `evaluation_summary.json`: complete numeric summary.
"""
    (REPORT_ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    args = _args()
    seeds = [int(value.strip()) for value in str(args.seeds).split(",") if value.strip()]
    _build_cache(force=bool(args.force_cache))
    if args.stage == "cache":
        return
    with np.load(CACHE_PATH, allow_pickle=False) as pack:
        cache = {key: np.asarray(pack[key]) for key in pack.files}
    device = _device()
    epochs = 3 if args.stage == "smoke" else int(args.epochs)
    patience = 3 if args.stage == "smoke" else int(args.patience)
    if args.stage in {"smoke", "train", "all"}:
        started = time.perf_counter()
        _seed(20250825)
        state = _prepare_training_state(cache, device)
        for seed in seeds:
            for route in ("r1", "r2"):
                _train_route(route, seed, cache, state, epochs, patience, int(args.batch_size), device)
        print(f"[train] total seconds={time.perf_counter() - started:.1f}", flush=True)
    if args.stage in {"evaluate", "all"}:
        _evaluate_all(seeds, cache, device)


if __name__ == "__main__":
    main()
