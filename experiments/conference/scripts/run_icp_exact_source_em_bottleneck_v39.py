#!/usr/bin/env python3
"""Train isolated v39A/B ICP operators with an identifiable EM source path.

This experiment never modifies ``src/`` and uses exactly the existing 359
labelled COMSOL cases.  The three height-gradient COMSOL cases are opened only
after checkpoints have been selected on the structure-group validation split.

v39A
    Replaces the learned v29 Aphi skip with a complex, analytic-source
    decomposition while retaining the v29 downstream SDF/vacuum pathways.

v39B
    Uses the same EM decomposition, but Pabs and plasma heads receive geometry
    only through predicted complex Aphi and its spatial derivatives.  Raw SDF
    and analytic vacuum fields cannot bypass the EM bottleneck downstream.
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
from experiments.conference.scripts import run_icp_response_preserving_operator_v35 as v35  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


RUN_ROOT = ROOT / "runs/icp_exact_source_em_bottleneck_v39"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_exact_source_em_bottleneck_v39"
HEIGHT_TRUTH = ROOT / "reports/icp_conference_materials/uno_local_field_height_gradient_levels_v34/comparison_arrays.npz"
V38_ARRAYS = ROOT / "reports/icp_conference_materials/uno_shared_coil_lowrank_v38/comparison_arrays.npz"
SEEDS = (411, 823, 1237)
VARIANTS = ("A", "B")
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
    parser.add_argument("--stage", choices=("smoke", "train", "internal", "external", "all"), default="all")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--epochs", type=int, default=130)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--em-warmup-epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--base-learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--new-learning-rate", type=float, default=7.0e-4)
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


def _prepare_state(cache: dict[str, np.ndarray], per_coil_raw: np.ndarray) -> dict[str, Any]:
    state = v35._prepare_state(cache, per_coil_raw)
    train = np.asarray(state["splits"]).astype(str) == "train"
    vacuum_basis = np.asarray(cache["vacuum_fields"], dtype=np.float32)[:, 0] / float(state["vacuum_scale"][0])
    aphi_linear = np.asarray(cache["aphi_fields"], dtype=np.float32) / np.asarray(state["aphi_scale"], dtype=np.float32)[None, :, None, None]
    denominator = np.sum(np.square(vacuum_basis), axis=(1, 2)).clip(min=1.0e-12)
    alpha = np.sum(aphi_linear * vacuum_basis[:, None], axis=(2, 3)) / denominator[:, None]
    residual = aphi_linear - alpha[:, :, None, None] * vacuum_basis[:, None]

    alpha_mean = alpha[train].mean(axis=0).astype(np.float32)
    alpha_std = alpha[train].std(axis=0).astype(np.float32)
    alpha_std[alpha_std < 1.0e-5] = 1.0
    residual_scale = np.quantile(np.abs(residual[train]), 0.90, axis=(0, 2, 3)).astype(np.float32)
    residual_scale[residual_scale < 1.0e-5] = 1.0

    state.update(
        {
            "vacuum_basis": vacuum_basis.astype(np.float32),
            "aphi_linear": aphi_linear.astype(np.float32),
            "alpha": alpha.astype(np.float32),
            "alpha_mean": alpha_mean,
            "alpha_std": alpha_std,
            "alpha_z": ((alpha - alpha_mean[None]) / alpha_std[None]).astype(np.float32),
            "aphi_residual": residual.astype(np.float32),
            "aphi_residual_scale": residual_scale,
            "aphi_residual_z": (residual / residual_scale[None, :, None, None]).astype(np.float32),
        }
    )
    return state


def _state_from_payload(
    payload: dict[str, Any], cache: dict[str, np.ndarray], per_coil_raw: np.ndarray
) -> dict[str, Any]:
    state = v35._state_from_payload(payload, cache, per_coil_raw)
    normalization = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    vacuum_basis = np.asarray(cache["vacuum_fields"], dtype=np.float32)[:, 0] / float(normalization["vacuum_scale"][0])
    aphi_linear = np.asarray(cache["aphi_fields"], dtype=np.float32) / normalization["aphi_scale"][None, :, None, None]
    denominator = np.sum(np.square(vacuum_basis), axis=(1, 2)).clip(min=1.0e-12)
    alpha = np.sum(aphi_linear * vacuum_basis[:, None], axis=(2, 3)) / denominator[:, None]
    residual = aphi_linear - alpha[:, :, None, None] * vacuum_basis[:, None]
    state.update(
        {
            "vacuum_basis": vacuum_basis.astype(np.float32),
            "aphi_linear": aphi_linear.astype(np.float32),
            "alpha": alpha.astype(np.float32),
            "alpha_z": ((alpha - normalization["alpha_mean"][None]) / normalization["alpha_std"][None]).astype(np.float32),
            "aphi_residual": residual.astype(np.float32),
            "aphi_residual_z": (residual / normalization["aphi_residual_scale"][None, :, None, None]).astype(np.float32),
        }
    )
    return state


class AnalyticPerCoilEncoder(nn.Module):
    """Shared source-field encoder with permutation-invariant aggregation."""

    def __init__(self, width: int = 16):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
        )

    def forward(self, fields: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        batch, slots, _, height, width = fields.shape
        encoded = self.shared(fields.reshape(batch * slots, 3, height, width)).reshape(
            batch, slots, -1, height, width
        )
        active = (torch.arange(slots, device=fields.device)[None] < counts[:, None]).to(encoded.dtype)
        active5 = active[:, :, None, None, None]
        summed = (encoded * active5).sum(dim=1) / active.sum(dim=1)[:, None, None, None].sqrt().clamp_min(1.0)
        maximum = encoded.masked_fill(active5 < 0.5, -1.0e4).max(dim=1).values
        return torch.cat([summed, maximum], dim=1)


class ExactSourceComplexEM(nn.Module):
    """Complex Aphi = analytic source drive + source-orthogonal residual."""

    def __init__(
        self,
        condition_dim: int,
        alpha_mean: np.ndarray,
        alpha_std: np.ndarray,
        residual_scale: np.ndarray,
        width: int = 64,
    ):
        super().__init__()
        self.coils = AnalyticPerCoilEncoder(16)
        self.condition = nn.Sequential(nn.Linear(condition_dim, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
        self.alpha = nn.Sequential(nn.Linear(16 + 32, 48), nn.GELU(), nn.Linear(48, 2))
        residual_channels = 32 + 4 + 2 + 16 + 2
        self.residual_stem = nn.Sequential(
            nn.Conv2d(residual_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU()
        )
        self.residual_blocks = nn.Sequential(
            v29.ResidualBlock(width, 1),
            v29.ResidualBlock(width, 2),
            v29.ResidualBlock(width, 4),
            v29.ResidualBlock(width, 2),
        )
        self.residual_output = nn.Conv2d(width, 2, 1)
        self.register_buffer("alpha_mean", torch.as_tensor(alpha_mean, dtype=torch.float32))
        self.register_buffer("alpha_std", torch.as_tensor(alpha_std, dtype=torch.float32))
        self.register_buffer("residual_scale", torch.as_tensor(residual_scale, dtype=torch.float32))

    @staticmethod
    def _coordinates(batch: int, height: int, width: int, reference: torch.Tensor) -> torch.Tensor:
        return v29.LocalFieldOperator._coordinates(batch, height, width, reference)

    @staticmethod
    def _orthogonalize(residual: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
        denominator = torch.sum(torch.square(basis), dim=(2, 3), keepdim=True).clamp_min(1.0e-8)
        projection = torch.sum(residual * basis, dim=(2, 3), keepdim=True) / denominator
        return residual - projection * basis

    def forward(
        self,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
        vacuum: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, _, height, width = vacuum.shape
        coordinates = self._coordinates(batch, height, width, vacuum)
        condition_vector = self.condition(condition)
        condition_map = condition_vector[:, :, None, None].expand(-1, -1, height, width)
        source_features = self.coils(per_coil_vacuum, counts)
        pooled_source = F.adaptive_avg_pool2d(source_features, 1).flatten(1)
        alpha_z = self.alpha(torch.cat([condition_vector, pooled_source], dim=1))
        alpha = self.alpha_mean[None] + alpha_z * self.alpha_std[None]

        # The inverse asinh recovers vacuum Aphi in the train-normalized linear scale.
        basis = torch.sinh(vacuum[:, 0:1])
        drive = alpha[:, :, None, None] * basis
        residual_features = self.residual_blocks(
            self.residual_stem(
                torch.cat([source_features, vacuum, drive, condition_map, coordinates], dim=1)
            )
        )
        residual_z_raw = self.residual_output(residual_features)
        residual_linear_raw = residual_z_raw * self.residual_scale[None, :, None, None]
        residual_linear = self._orthogonalize(residual_linear_raw, basis)
        residual_z = residual_linear / self.residual_scale[None, :, None, None]
        aphi_linear = drive + residual_linear
        aphi = torch.asinh(aphi_linear)
        return {
            "aphi": aphi,
            "aphi_linear": aphi_linear,
            "alpha": alpha,
            "alpha_z": alpha_z,
            "aphi_residual_z": residual_z,
            "em_features": residual_features,
        }


def _aphi_derived(aphi: torch.Tensor) -> torch.Tensor:
    magnitude = torch.log1p(torch.square(aphi).sum(dim=1, keepdim=True))
    grad_r = F.pad(aphi[..., 1:] - aphi[..., :-1], (0, 1, 0, 0))
    grad_z = F.pad(aphi[..., 1:, :] - aphi[..., :-1, :], (0, 0, 0, 1))
    return torch.cat([aphi, magnitude, grad_r, grad_z], dim=1)


class ExactSourceOperatorA(nn.Module):
    """Exact-source EM stage with the original v29 downstream pathways."""

    variant = "A"

    def __init__(self, condition_dim: int, state: dict[str, Any], width: int = 64):
        super().__init__()
        self.base = v29.LocalFieldOperator(condition_dim, width)
        self.em = ExactSourceComplexEM(
            condition_dim, state["alpha_mean"], state["alpha_std"], state["aphi_residual_scale"], width
        )

    def forward(
        self,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
        vacuum: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, _, height, width = vacuum.shape
        coordinates = self.base._coordinates(batch, height, width, vacuum)
        condition_map = self.base.condition(condition)[:, :, None, None].expand(-1, -1, height, width)
        coil_field = self.base.coils(coils, counts)
        common = self.base.common_blocks(
            self.base.common_stem(torch.cat([coil_field, vacuum, coordinates, condition_map], dim=1))
        )
        output = self.em(per_coil_vacuum, counts, condition, vacuum)
        aphi = output["aphi"]
        aphi_magnitude = torch.log1p(torch.square(aphi).sum(dim=1, keepdim=True))
        pabs_features = self.base.pabs_blocks(
            self.base.pabs_stem(torch.cat([common, vacuum, aphi, aphi_magnitude], dim=1))
        )
        pabs = self.base.pabs_output(pabs_features)
        plasma = self.base.plasma_blocks(
            self.base.plasma_stem(torch.cat([common, pabs_features, vacuum, aphi, pabs], dim=1))
        )
        output.update({"pabs": pabs, "profile": self.base.profile(plasma)})
        return output


class ExactSourceOperatorB(nn.Module):
    """Strict Aphi bottleneck: no raw-SDF or vacuum bypass after the EM stage."""

    variant = "B"

    def __init__(self, condition_dim: int, state: dict[str, Any], width: int = 64):
        super().__init__()
        self.em = ExactSourceComplexEM(
            condition_dim, state["alpha_mean"], state["alpha_std"], state["aphi_residual_scale"], width
        )
        self.condition = nn.Sequential(nn.Linear(condition_dim, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
        pabs_channels = 7 + 16 + 2
        self.pabs_stem = nn.Sequential(
            nn.Conv2d(pabs_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU()
        )
        self.pabs_blocks = nn.Sequential(
            v29.ResidualBlock(width, 1), v29.ResidualBlock(width, 4), v29.ResidualBlock(width, 2)
        )
        self.pabs_output = nn.Conv2d(width, 1, 1)
        plasma_channels = width + 7 + 1 + 16 + 2
        self.plasma_stem = nn.Sequential(
            nn.Conv2d(plasma_channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU()
        )
        self.plasma_blocks = nn.Sequential(
            v29.ResidualBlock(width, 1), v29.ResidualBlock(width, 2), v29.ResidualBlock(width, 4)
        )
        self.profile = v29.RadialProfileHead(width)

    def forward(
        self,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
        vacuum: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        del coils
        batch, _, height, width = vacuum.shape
        coordinates = v29.LocalFieldOperator._coordinates(batch, height, width, vacuum)
        condition_map = self.condition(condition)[:, :, None, None].expand(-1, -1, height, width)
        output = self.em(per_coil_vacuum, counts, condition, vacuum)
        aphi_features = _aphi_derived(output["aphi"])
        pabs_features = self.pabs_blocks(
            self.pabs_stem(torch.cat([aphi_features, condition_map, coordinates], dim=1))
        )
        pabs = self.pabs_output(pabs_features)
        plasma = self.plasma_blocks(
            self.plasma_stem(
                torch.cat([pabs_features, aphi_features, pabs, condition_map, coordinates], dim=1)
            )
        )
        output.update({"pabs": pabs, "profile": self.profile(plasma)})
        return output


def _model(variant: str, condition_dim: int, state: dict[str, Any]) -> nn.Module:
    if variant == "A":
        return ExactSourceOperatorA(condition_dim, state)
    if variant == "B":
        return ExactSourceOperatorB(condition_dim, state)
    raise ValueError(f"unknown variant: {variant}")


def _initialize_a(model: ExactSourceOperatorA, seed: int, device: torch.device) -> None:
    baseline, _ = v29._restore(v29.RUN_ROOT / f"seed_{seed}/best.pt", device)
    model.base.load_state_dict(baseline.state_dict())
    for parameter in model.base.aphi_skip.parameters():
        parameter.requires_grad_(False)
    for parameter in model.base.aphi_residual.parameters():
        parameter.requires_grad_(False)
    print(f"[A seed={seed}] initialized downstream from v29", flush=True)


def _initialize_b(model: ExactSourceOperatorB, a_model: ExactSourceOperatorA) -> None:
    model.em.load_state_dict(a_model.em.state_dict())
    model.condition.load_state_dict(a_model.base.condition.state_dict())
    model.pabs_blocks.load_state_dict(a_model.base.pabs_blocks.state_dict())
    model.pabs_output.load_state_dict(a_model.base.pabs_output.state_dict())
    model.plasma_blocks.load_state_dict(a_model.base.plasma_blocks.state_dict())
    model.profile.load_state_dict(a_model.base.profile.state_dict())

    with torch.no_grad():
        source = a_model.base.pabs_stem[0].weight
        target = model.pabs_stem[0].weight
        target.zero_()
        target[:, 0:2].copy_(source[:, 68:70])
        target[:, 2:3].copy_(source[:, 70:71])
        model.pabs_stem[0].bias.copy_(a_model.base.pabs_stem[0].bias)

        source = a_model.base.plasma_stem[0].weight
        target = model.plasma_stem[0].weight
        target.zero_()
        target[:, 0:64].copy_(source[:, 64:128])
        target[:, 64:66].copy_(source[:, 132:134])
        target[:, 71:72].copy_(source[:, 134:135])
        model.plasma_stem[0].bias.copy_(a_model.base.plasma_stem[0].bias)
    print("[B] initialized EM and compatible downstream tensors from selected A", flush=True)


def _tensors(cache: dict[str, np.ndarray], state: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    tensors = v35._tensors(cache, state, device)
    for key in ("vacuum_basis", "aphi_linear", "alpha_z", "aphi_residual_z"):
        tensors[key] = torch.from_numpy(np.asarray(state[key], dtype=np.float32)).to(device)
    return tensors


def _forward(model: nn.Module, indices: torch.Tensor, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return model(
        tensors["coils"][indices],
        tensors["per_coil_vacuum"][indices],
        tensors["counts"][indices],
        tensors["condition"][indices],
        tensors["vacuum"][indices],
    )


def _flux_relative_loss(
    profile: torch.Tensor, indices: torch.Tensor, tensors: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    flux = v29._flux_from_profile(profile, indices, tensors)
    truth = tensors["truth_flux"][indices]
    relative = torch.linalg.vector_norm((flux - truth) / 1.0e20, dim=1) / torch.linalg.vector_norm(
        truth / 1.0e20, dim=1
    ).clamp_min(1.0e-12)
    return torch.mean(torch.square(relative)), relative


def _absolute_loss(
    output: dict[str, torch.Tensor], indices: torch.Tensor, tensors: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, dict[str, float]]:
    aphi = v29._field_loss(output["aphi"], tensors["aphi"][indices])
    pabs = v29._field_loss(output["pabs"], tensors["pabs"][indices])
    profile = F.smooth_l1_loss(output["profile"], tensors["profile"][indices], beta=0.30)
    flux_loss, flux_relative = _flux_relative_loss(output["profile"], indices, tensors)
    alpha = F.smooth_l1_loss(output["alpha_z"], tensors["alpha_z"][indices], beta=0.30)
    residual = F.smooth_l1_loss(output["aphi_residual_z"], tensors["aphi_residual_z"][indices], beta=0.30)
    linear_relative = torch.linalg.vector_norm(
        (output["aphi_linear"] - tensors["aphi_linear"][indices]).flatten(1), dim=1
    ) / torch.linalg.vector_norm(tensors["aphi_linear"][indices].flatten(1), dim=1).clamp_min(1.0e-6)
    linear = torch.mean(torch.square(linear_relative))
    total = aphi + 0.55 * pabs + profile + flux_loss + 0.20 * alpha + 0.25 * residual + 0.25 * linear
    return total, {
        "aphi": float(aphi.detach()),
        "pabs": float(pabs.detach()),
        "profile": float(profile.detach()),
        "alpha": float(alpha.detach()),
        "residual": float(residual.detach()),
        "linear": float(linear.detach()),
        "flux_relative_l2_pct": float(flux_relative.mean().detach() * 100.0),
    }


def _response_vector_loss(
    first: torch.Tensor, second: torch.Tensor, truth_first: torch.Tensor, truth_second: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    predicted_delta = (first - second).flatten(1)
    truth_delta = (truth_first - truth_second).flatten(1)
    predicted_norm = torch.linalg.vector_norm(predicted_delta, dim=1).clamp_min(1.0e-6)
    truth_norm = torch.linalg.vector_norm(truth_delta, dim=1).clamp_min(1.0e-6)
    cosine = torch.sum(predicted_delta * truth_delta, dim=1) / (predicted_norm * truth_norm)
    relative = torch.linalg.vector_norm(predicted_delta - truth_delta, dim=1) / truth_norm
    direction = torch.mean(1.0 - cosine)
    amplitude = F.smooth_l1_loss(torch.log(predicted_norm), torch.log(truth_norm), beta=0.25)
    vector = F.smooth_l1_loss(relative, torch.zeros_like(relative), beta=0.30)
    return direction + amplitude + 0.50 * vector, {
        "gain": predicted_norm / truth_norm,
        "cosine": cosine,
        "relative": relative,
    }


def _pair_loss(
    first: dict[str, torch.Tensor],
    second: dict[str, torch.Tensor],
    first_indices: torch.Tensor,
    second_indices: torch.Tensor,
    tensors: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    em, em_parts = _response_vector_loss(
        first["aphi_linear"], second["aphi_linear"],
        tensors["aphi_linear"][first_indices], tensors["aphi_linear"][second_indices],
    )
    pabs, _ = _response_vector_loss(
        first["pabs"], second["pabs"], tensors["pabs"][first_indices], tensors["pabs"][second_indices]
    )
    flux, flux_parts = _response_vector_loss(
        v35._log_flux_residual(first["profile"], tensors),
        v35._log_flux_residual(second["profile"], tensors),
        v35._log_flux_residual(tensors["profile"][first_indices], tensors),
        v35._log_flux_residual(tensors["profile"][second_indices], tensors),
    )
    total = em + 0.25 * pabs + 0.50 * flux
    return total, {
        "em_gain": float(em_parts["gain"].mean().detach()),
        "em_cosine": float(em_parts["cosine"].mean().detach()),
        "em_relative_l2_pct": float(em_parts["relative"].mean().detach() * 100.0),
        "flux_gain": float(flux_parts["gain"].mean().detach()),
        "flux_cosine": float(flux_parts["cosine"].mean().detach()),
        "flux_relative_l2_pct": float(flux_parts["relative"].mean().detach() * 100.0),
    }


@torch.no_grad()
def _predict(
    model: nn.Module, indices: np.ndarray, tensors: dict[str, torch.Tensor], batch_size: int = 64
) -> dict[str, np.ndarray]:
    model.eval()
    collected: dict[str, list[np.ndarray]] = {
        "aphi": [], "aphi_linear": [], "pabs": [], "profile": [], "flux": [], "alpha": []
    }
    device = next(model.parameters()).device
    for (batch_indices,) in v29._loader(np.asarray(indices), batch_size, False):
        idx = batch_indices.to(device)
        output = _forward(model, idx, tensors)
        collected["aphi"].append(output["aphi"].cpu().numpy())
        collected["aphi_linear"].append(output["aphi_linear"].cpu().numpy())
        collected["pabs"].append(output["pabs"].cpu().numpy())
        collected["profile"].append(output["profile"].cpu().numpy())
        collected["flux"].append(v29._flux_from_profile(output["profile"], idx, tensors).cpu().numpy())
        collected["alpha"].append(output["alpha"].cpu().numpy())
    return {key: np.concatenate(values) for key, values in collected.items()}


def _numpy_pair_metrics(
    prediction: np.ndarray, truth: np.ndarray, indices: np.ndarray, pairs: np.ndarray
) -> dict[str, float]:
    lookup = {int(index): row for row, index in enumerate(np.asarray(indices))}
    available = [pair for pair in np.asarray(pairs) if int(pair[0]) in lookup and int(pair[1]) in lookup]
    if not available:
        return {"pair_count": 0, "relative_l2_pct": math.nan, "response_gain": math.nan, "direction_cosine": math.nan}
    pred_delta = np.asarray(
        [prediction[lookup[int(first)]] - prediction[lookup[int(second)]] for first, second in available], dtype=np.float64
    ).reshape(len(available), -1)
    truth_delta = np.asarray(
        [truth[int(first)] - truth[int(second)] for first, second in available], dtype=np.float64
    ).reshape(len(available), -1)
    pred_norm = np.linalg.norm(pred_delta, axis=1)
    truth_norm = np.maximum(np.linalg.norm(truth_delta, axis=1), 1.0e-12)
    relative = np.linalg.norm(pred_delta - truth_delta, axis=1) / truth_norm
    cosine = np.sum(pred_delta * truth_delta, axis=1) / np.maximum(pred_norm * truth_norm, 1.0e-12)
    return {
        "pair_count": int(len(available)),
        "relative_l2_pct": float(100.0 * np.mean(relative)),
        "response_gain": float(np.mean(pred_norm / truth_norm)),
        "direction_cosine": float(np.mean(cosine)),
    }


def _split_metrics(
    predicted: dict[str, np.ndarray],
    indices: np.ndarray,
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    pairs: np.ndarray,
) -> dict[str, float]:
    values = v29._split_metrics(predicted, indices, cache, state)
    em = _numpy_pair_metrics(predicted["aphi_linear"], state["aphi_linear"], indices, pairs)
    flux_truth = np.log(np.maximum(np.asarray(cache["flux_profiles"], dtype=np.float64), 1.0e-30))
    flux_prediction = np.log(np.maximum(predicted["flux"], 1.0e-30))
    flux = _numpy_pair_metrics(flux_prediction, flux_truth, indices, pairs)
    values.update({f"em_pair_{key}": value for key, value in em.items()})
    values.update({f"flux_pair_{key}": value for key, value in flux.items()})
    alpha_truth = state["alpha"][indices]
    values["alpha_rmse"] = float(np.sqrt(np.mean(np.square(predicted["alpha"] - alpha_truth))))
    return values


def _normalization_payload(state: dict[str, Any]) -> dict[str, np.ndarray]:
    keys = (
        "condition_mean", "condition_std", "vacuum_scale", "aphi_scale", "pabs_scale",
        "condition_baseline_ni", "condition_baseline_te", "ni_residual_std", "te_residual_std",
        "per_coil_vacuum_scale", "alpha_mean", "alpha_std", "aphi_residual_scale",
    )
    return {key: np.asarray(state[key]) for key in keys}


def _checkpoint_payload(
    model: nn.Module, variant: str, state: dict[str, Any], seed: int, epoch: int, metrics: dict[str, float]
) -> dict[str, Any]:
    return {
        "schema": "icp_exact_source_em_bottleneck_v39",
        "variant": variant,
        "seed": int(seed),
        "best_epoch": int(epoch),
        "validation": metrics,
        "model_state": copy.deepcopy(model.state_dict()),
        "normalization": _normalization_payload(state),
        "condition_dim": int(state["condition"].shape[1]),
        "selection_uses_external_height_cases": False,
        "new_comsol_teacher_cases": 0,
    }


def _run_dir(variant: str, seed: int, smoke: bool = False) -> Path:
    root = RUN_ROOT / "_smoke" if smoke else RUN_ROOT
    return root / f"v39{variant}" / f"seed_{seed}"


def _checkpoint_path(variant: str, seed: int, smoke: bool = False) -> Path:
    return _run_dir(variant, seed, smoke) / "best.pt"


def _restore(
    path: Path, device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state_stub = {**{key: np.asarray(value) for key, value in payload["normalization"].items()}}
    model = _model(str(payload["variant"]), int(payload["condition_dim"]), state_stub).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def _sample_pair_batch(
    pairs: np.ndarray, size: int, rng: np.random.Generator, cursor: int
) -> tuple[np.ndarray, int]:
    if cursor + size > len(pairs):
        cursor = 0
    batch = pairs[cursor : cursor + size]
    if len(batch) < size:
        extra = pairs[rng.integers(0, len(pairs), size=size - len(batch))]
        batch = np.concatenate([batch, extra], axis=0)
    return batch, cursor + size


def _em_warmup(
    model: ExactSourceOperatorA,
    train: np.ndarray,
    train_pairs: np.ndarray,
    tensors: dict[str, torch.Tensor],
    seed: int,
    epochs: int,
    batch_size: int,
    pair_batch_size: int,
    learning_rate: float,
) -> None:
    if epochs <= 0:
        return
    optimizer = torch.optim.AdamW(model.em.parameters(), lr=learning_rate, weight_decay=2.0e-4)
    device = next(model.parameters()).device
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        rng = np.random.default_rng(seed * 1000 + epoch)
        shuffled = train_pairs[rng.permutation(len(train_pairs))]
        cursor = 0
        losses: list[float] = []
        for (batch_indices,) in v29._loader(train, batch_size, True):
            idx = batch_indices.to(device)
            pair_batch, cursor = _sample_pair_batch(shuffled, pair_batch_size, rng, cursor)
            first_idx = torch.as_tensor(pair_batch[:, 0], dtype=torch.long, device=device)
            second_idx = torch.as_tensor(pair_batch[:, 1], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            output = model.em(
                tensors["per_coil_vacuum"][idx], tensors["counts"][idx], tensors["condition"][idx], tensors["vacuum"][idx]
            )
            aphi = v29._field_loss(output["aphi"], tensors["aphi"][idx])
            alpha = F.smooth_l1_loss(output["alpha_z"], tensors["alpha_z"][idx], beta=0.30)
            residual = F.smooth_l1_loss(output["aphi_residual_z"], tensors["aphi_residual_z"][idx], beta=0.30)
            linear_relative = torch.linalg.vector_norm(
                (output["aphi_linear"] - tensors["aphi_linear"][idx]).flatten(1), dim=1
            ) / torch.linalg.vector_norm(tensors["aphi_linear"][idx].flatten(1), dim=1).clamp_min(1.0e-6)
            first = model.em(
                tensors["per_coil_vacuum"][first_idx], tensors["counts"][first_idx],
                tensors["condition"][first_idx], tensors["vacuum"][first_idx],
            )
            second = model.em(
                tensors["per_coil_vacuum"][second_idx], tensors["counts"][second_idx],
                tensors["condition"][second_idx], tensors["vacuum"][second_idx],
            )
            pair, _ = _response_vector_loss(
                first["aphi_linear"], second["aphi_linear"],
                tensors["aphi_linear"][first_idx], tensors["aphi_linear"][second_idx],
            )
            absolute = aphi + 0.20 * alpha + 0.25 * residual + 0.25 * torch.mean(torch.square(linear_relative))
            scale = torch.clamp(absolute.detach() / pair.detach().clamp_min(1.0e-6), 0.15, 2.0)
            loss = absolute + min(1.0, epoch / 6.0) * scale * pair
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.em.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch == 1 or epoch % 6 == 0 or epoch == epochs:
            print(
                f"[A seed={seed}] EM warmup {epoch:02d}/{epochs} loss={np.mean(losses):.4f} "
                f"elapsed={time.time()-started:.1f}s",
                flush=True,
            )


def _train_seed(
    variant: str,
    seed: int,
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    epochs: int,
    patience: int,
    em_warmup_epochs: int,
    batch_size: int,
    pair_batch_size: int,
    base_learning_rate: float,
    new_learning_rate: float,
    device: torch.device,
    smoke: bool = False,
) -> None:
    _seed(seed)
    run_dir = _run_dir(variant, seed, smoke)
    run_dir.mkdir(parents=True, exist_ok=True)
    tensors = _tensors(cache, state, device)
    train = np.flatnonzero(state["splits"] == "train")
    val = np.flatnonzero(state["splits"] == "val")
    train_pairs = v35._make_pairs(train, cache, state)
    val_pairs = v35._make_pairs(val, cache, state)
    model = _model(variant, state["condition"].shape[1], state).to(device)

    if variant == "A":
        assert isinstance(model, ExactSourceOperatorA)
        _initialize_a(model, seed, device)
        _em_warmup(
            model, train, train_pairs, tensors, seed, em_warmup_epochs,
            batch_size, pair_batch_size, new_learning_rate,
        )
        em_parameters = list(model.em.parameters())
        em_ids = {id(parameter) for parameter in em_parameters}
        base_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad and id(parameter) not in em_ids
        ]
    else:
        a_model, _ = _restore(_checkpoint_path("A", seed, smoke), device)
        assert isinstance(model, ExactSourceOperatorB)
        assert isinstance(a_model, ExactSourceOperatorA)
        _initialize_b(model, a_model)
        del a_model
        em_parameters = list(model.em.parameters())
        em_ids = {id(parameter) for parameter in em_parameters}
        base_parameters = [parameter for parameter in model.parameters() if id(parameter) not in em_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": base_parameters, "lr": float(base_learning_rate)},
            {"params": em_parameters, "lr": float(new_learning_rate)},
        ],
        weight_decay=2.0e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs)), eta_min=3.0e-5
    )
    best = math.inf
    best_epoch = 0
    stalled = 0
    history: list[dict[str, Any]] = []
    started = time.time()

    for epoch in range(1, int(epochs) + 1):
        model.train()
        rng = np.random.default_rng(seed * 10000 + epoch)
        shuffled_pairs = train_pairs[rng.permutation(len(train_pairs))]
        pair_cursor = 0
        absolute_values: list[float] = []
        pair_values: list[float] = []
        flux_values: list[float] = []
        em_gains: list[float] = []
        for (batch_indices,) in v29._loader(train, batch_size, True):
            idx = batch_indices.to(device)
            pair_batch, pair_cursor = _sample_pair_batch(shuffled_pairs, pair_batch_size, rng, pair_cursor)
            first_idx = torch.as_tensor(pair_batch[:, 0], dtype=torch.long, device=device)
            second_idx = torch.as_tensor(pair_batch[:, 1], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            output = _forward(model, idx, tensors)
            absolute, absolute_parts = _absolute_loss(output, idx, tensors)
            first = _forward(model, first_idx, tensors)
            second = _forward(model, second_idx, tensors)
            pair, pair_parts = _pair_loss(first, second, first_idx, second_idx, tensors)
            scale = torch.clamp(absolute.detach() / pair.detach().clamp_min(1.0e-6), 0.15, 2.0)
            ramp = min(1.0, epoch / 12.0)
            loss = absolute + ramp * scale * pair
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            absolute_values.append(float(absolute.detach()))
            pair_values.append(float(pair.detach()))
            flux_values.append(absolute_parts["flux_relative_l2_pct"])
            em_gains.append(pair_parts["em_gain"])
        scheduler.step()

        predicted = _predict(model, val, tensors)
        validation = _split_metrics(predicted, val, cache, state, val_pairs)
        score = float(
            validation["mean_flux_relative_l2_pct"]
            + 2.0 * validation["aphi_transformed_rmse"]
            + 0.03 * validation["flux_pair_relative_l2_pct"]
            + 0.01 * validation["em_pair_relative_l2_pct"]
        )
        row = {
            "epoch": epoch,
            "train_absolute_loss": float(np.mean(absolute_values)),
            "train_pair_loss": float(np.mean(pair_values)),
            "train_flux_relative_l2_pct": float(np.mean(flux_values)),
            "train_em_pair_gain": float(np.mean(em_gains)),
            "val_flux_relative_l2_pct": validation["mean_flux_relative_l2_pct"],
            "val_aphi_transformed_rmse": validation["aphi_transformed_rmse"],
            "val_pabs_transformed_rmse": validation["pabs_transformed_rmse"],
            "val_em_pair_relative_l2_pct": validation["em_pair_relative_l2_pct"],
            "val_em_pair_response_gain": validation["em_pair_response_gain"],
            "val_em_pair_direction_cosine": validation["em_pair_direction_cosine"],
            "val_flux_pair_relative_l2_pct": validation["flux_pair_relative_l2_pct"],
            "val_flux_pair_response_gain": validation["flux_pair_response_gain"],
            "val_flux_pair_direction_cosine": validation["flux_pair_direction_cosine"],
            "selection_score": score,
            "base_learning_rate": float(optimizer.param_groups[0]["lr"]),
            "em_learning_rate": float(optimizer.param_groups[1]["lr"]),
        }
        history.append(row)
        if score < best - 1.0e-4:
            best = score
            best_epoch = epoch
            stalled = 0
            torch.save(_checkpoint_payload(model, variant, state, seed, epoch, validation), run_dir / "best.pt")
        else:
            stalled += 1
        if epoch == 1 or epoch % 10 == 0 or stalled >= patience:
            print(
                f"[v39{variant} seed={seed}] epoch={epoch:03d} val_flux={validation['mean_flux_relative_l2_pct']:.3f}% "
                f"EMpair={validation['em_pair_response_gain']:.3f}/{validation['em_pair_direction_cosine']:.3f} "
                f"FluxPair={validation['flux_pair_response_gain']:.3f}/{validation['flux_pair_direction_cosine']:.3f} "
                f"best={best:.3f} elapsed={time.time()-started:.1f}s",
                flush=True,
            )
        if stalled >= int(patience):
            break
    _write_csv(run_dir / "history.csv", history)
    print(f"[v39{variant} seed={seed}] complete epoch={best_epoch} score={best:.3f}", flush=True)


def _internal(
    variants: list[str], seeds: list[int], cache: dict[str, np.ndarray], per_coil_raw: np.ndarray, device: torch.device
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in variants:
        for seed in seeds:
            model, payload = _restore(_checkpoint_path(variant, seed), device)
            state = _state_from_payload(payload, cache, per_coil_raw)
            tensors = _tensors(cache, state, device)
            for split_name in ("val", "test"):
                indices = np.flatnonzero(state["splits"] == split_name)
                pairs = v35._make_pairs(indices, cache, state)
                metrics = _split_metrics(_predict(model, indices, tensors), indices, cache, state, pairs)
                rows.append({"variant": f"v39{variant}", "seed": seed, "split": split_name, **metrics})
            del model, tensors
            gc.collect()
            torch.cuda.empty_cache()
    _write_csv(REPORT_ROOT / "internal_metrics.csv", rows)
    return rows


@torch.no_grad()
def _external_predict(
    checkpoint: Path, device: torch.device
) -> tuple[np.ndarray, list[list[dict[str, float]]]]:
    model, payload = _restore(checkpoint, device)
    state = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    coils, counts, condition, vacuum, layouts, _ = height_v34._raw_inputs(state)
    per_coil = v35._external_per_coil_vacuum(
        layouts, np.asarray(state["per_coil_vacuum_scale"], dtype=np.float32)
    )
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
    return v35._response_metrics(prediction, truth, model)


def _draw_layout(axis: plt.Axes, coils: list[dict[str, float]]) -> None:
    for index, coil in enumerate(coils, start=1):
        axis.add_patch(
            Rectangle(
                (float(coil["r_center"]) - float(coil["width"]) / 2.0,
                 float(coil["z_center"]) - float(coil["height"]) / 2.0),
                float(coil["width"]), float(coil["height"]),
                facecolor="#DCE8FF", edgecolor="#1D4ED8", linewidth=1.4,
            )
        )
        axis.text(float(coil["r_center"]), float(coil["z_center"]), str(index), ha="center", va="center", fontsize=8, weight="bold")
    z_values = [float(coil["z_center"]) for coil in coils]
    axis.set_xlim(6.5, 19.0)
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
    a_prediction: np.ndarray,
    b_prediction: np.ndarray,
    layouts: list[list[dict[str, float]]],
    errors: list[dict[str, Any]],
    response: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(16.6, 7.25))
    grid = fig.add_gridspec(2, 3, height_ratios=(0.62, 3.25), hspace=0.15, wspace=0.20)
    all_values = np.concatenate([truth.ravel(), dimension.ravel(), v38_prediction.ravel(), a_prediction.ravel(), b_prediction.ravel()])
    y_min, y_max = float(np.min(all_values)) * 0.94, float(np.max(all_values)) * 1.05
    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        _draw_layout(layout_axis, layouts[index])
        layout_axis.set_title(title, fontsize=11.2, weight="bold", pad=3)
        axis = fig.add_subplot(grid[1, index])
        axis.plot(radius, truth[index], color="#111827", linewidth=2.9, label="COMSOL")
        axis.plot(radius, dimension, color="#9CA3AF", linewidth=1.6, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, v38_prediction[index], color="#CC79A7", linewidth=1.6, linestyle=":", marker="o", markersize=2.5, markevery=3, label="SDF v38")
        axis.plot(radius, a_prediction[index], color="#D97706", linewidth=2.0, linestyle="-.", marker="^", markersize=2.8, markevery=3, label="v39A")
        axis.plot(radius, b_prediction[index], color="#2563EB", linewidth=2.6, marker="s", markersize=2.8, markevery=3, label="v39B")
        note = (
            f"relative L2: v38 {_lookup(errors, case, 'SDF v38', 'relative_l2_error_pct'):.2f}% | "
            f"A {_lookup(errors, case, 'v39A', 'relative_l2_error_pct'):.2f}% | "
            f"B {_lookup(errors, case, 'v39B', 'relative_l2_error_pct'):.2f}%"
        )
        if case != "anchor":
            note += (
                f"\nresponse gain: v38 {_lookup(response, case, 'SDF v38', 'response_norm_ratio_pred_over_comsol'):.2f} | "
                f"A {_lookup(response, case, 'v39A', 'response_norm_ratio_pred_over_comsol'):.2f} | "
                f"B {_lookup(response, case, 'v39B', 'response_norm_ratio_pred_over_comsol'):.2f}  (ideal 1.00)"
            )
        axis.text(
            0.02, 0.025, note, transform=axis.transAxes, fontsize=8.0, color="#334155",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.95},
        )
        axis.set_xlim(float(radius[0]) - 0.8, float(radius[-1]) + 0.8)
        axis.set_ylim(y_min, y_max)
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Bohm-flux profiles for unseen per-coil height changes", fontsize=19, weight="bold", y=0.997)
    fig.text(
        0.5, 0.932,
        "Three-seed ensembles; height-gradient COMSOL is used only after validation-based checkpoint selection",
        ha="center", fontsize=10, color="#64748B",
    )
    handles, labels = fig.axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.004), fontsize=9.3)
    fig.subplots_adjust(bottom=0.105, top=0.885, left=0.055, right=0.985)
    for suffix, kwargs in (("png", {"dpi": 210}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_exact_source_v39ab_comparison.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_external_metric_figure(errors: list[dict[str, Any]], response: list[dict[str, Any]]) -> None:
    error_models = ("Dimension-UNO", "SDF v38", "v39A", "v39B")
    response_models = ("SDF v38", "v39A", "v39B")
    colors = {"Dimension-UNO": "#9CA3AF", "SDF v38": "#CC79A7", "v39A": "#D97706", "v39B": "#2563EB"}
    hatches = {"Dimension-UNO": "//", "SDF v38": "..", "v39A": "xx", "v39B": ""}
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))
    x = np.arange(3)
    width = 0.20
    for model_index, model in enumerate(error_models):
        values = [_lookup(errors, case, model, "relative_l2_error_pct") for case in CASES]
        bars = axes[0].bar(
            x + (model_index - 1.5) * width, values, width, color=colors[model], hatch=hatches[model],
            edgecolor="#334155", linewidth=0.7, label=model,
        )
        axes[0].bar_label(bars, fmt="%.2f", fontsize=7.2, padding=2)
    axes[0].set_xticks(x, ("equal", "mild", "strong"))
    axes[0].set_ylabel("relative L2 error (%)")
    axes[0].set_title("Absolute Bohm-profile error", weight="bold")
    axes[0].set_ylim(bottom=0.0)

    x2 = np.arange(2)
    width2 = 0.24
    for model_index, model in enumerate(response_models):
        values = [_lookup(response, case, model, "response_norm_ratio_pred_over_comsol") for case in CASES[1:]]
        bars = axes[1].bar(
            x2 + (model_index - 1) * width2, values, width2, color=colors[model], hatch=hatches[model],
            edgecolor="#334155", linewidth=0.7, label=model,
        )
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8.0, padding=2)
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(x2, ("mild", "strong"))
    axes[1].set_ylabel("predicted / COMSOL change norm")
    axes[1].set_title("Height-response gain", weight="bold")
    axes[1].set_ylim(0.0, max(1.15, axes[1].get_ylim()[1]))

    for model_index, model in enumerate(response_models):
        values = [_lookup(response, case, model, "response_direction_cosine") for case in CASES[1:]]
        positions = x2 + (model_index - 1) * 0.10
        marker = ("o", "^", "s")[model_index]
        axes[2].scatter(positions, values, s=78, color=colors[model], edgecolor="#334155", marker=marker, label=model)
        for position, value in zip(positions, values, strict=True):
            axes[2].text(position, value - 0.014, f"{value:.3f}", ha="center", fontsize=7.8)
    axes[2].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[2].set_xticks(x2, ("mild", "strong"))
    axes[2].set_ylabel("cosine of predicted and COMSOL change")
    axes[2].set_title("Height-response direction", weight="bold")
    values = [float(row["response_direction_cosine"]) for row in response]
    axes[2].set_ylim(min(0.75, min(values) - 0.04), 1.025)

    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.3, loc="upper left")
    axes[1].legend(frameon=False, fontsize=8.3, loc="upper left")
    axes[2].legend(frameon=False, fontsize=8.3, loc="lower right")
    fig.suptitle("External height-gradient evaluation", fontsize=18, weight="bold", y=0.99)
    fig.text(0.5, 0.91, "All axes are direct physical-profile comparisons; ideal gain and direction cosine are 1.00", ha="center", color="#64748B")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for suffix, kwargs in (("png", {"dpi": 210}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"01_external_metrics_exact_source_v39ab.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _save_internal_figure(internal: list[dict[str, Any]], seeds: list[int]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    x = np.arange(len(seeds))
    width = 0.34
    colors = {"v39A": "#D97706", "v39B": "#2563EB"}
    hatches = {"v39A": "xx", "v39B": ""}
    for variant_index, variant in enumerate(("v39A", "v39B")):
        rows = [row for row in internal if row["variant"] == variant and row["split"] == "test"]
        flux = [next(float(row["mean_flux_relative_l2_pct"]) for row in rows if int(row["seed"]) == seed) for seed in seeds]
        bars = axes[0].bar(x + (variant_index - 0.5) * width, flux, width, color=colors[variant], hatch=hatches[variant], edgecolor="#334155", linewidth=0.7, label=variant)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=8.0, padding=2)
    axes[0].set_xticks(x, [str(seed) for seed in seeds])
    axes[0].set_xlabel("seed")
    axes[0].set_ylabel("test relative L2 error (%)")
    axes[0].set_title("Bohm-profile holdout error", weight="bold")
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(frameon=False)

    positions = np.arange(2)
    for metric_index, (key, title, ylabel) in enumerate(
        (
            ("em_pair_response_gain", "Complex Aphi pair response", "predicted / true change norm"),
            ("flux_pair_response_gain", "Bohm pair response", "predicted / true change norm"),
        ),
        start=1,
    ):
        for variant_index, variant in enumerate(("v39A", "v39B")):
            values = [
                float(row[key]) for row in internal
                if row["variant"] == variant and row["split"] in ("val", "test")
            ]
            axis_x = variant_index
            scatter_x = np.full(len(values), axis_x, dtype=float) + np.linspace(-0.055, 0.055, len(values))
            axes[metric_index].scatter(scatter_x, values, color=colors[variant], marker="^" if variant == "v39A" else "s", s=58, edgecolor="#334155")
            axes[metric_index].plot([axis_x - 0.16, axis_x + 0.16], [np.median(values)] * 2, color="#111827", linewidth=1.5)
        axes[metric_index].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
        axes[metric_index].set_xticks(positions, ("v39A", "v39B"))
        axes[metric_index].set_ylabel(ylabel)
        axes[metric_index].set_title(title, weight="bold")
    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Internal structure-group holdout evaluation", fontsize=18, weight="bold", y=0.99)
    fig.text(0.5, 0.91, "Six points per variant combine 3 seeds × validation/test; external height cases are excluded", ha="center", color="#64748B")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for suffix, kwargs in (("png", {"dpi": 210}), ("svg", {})):
        fig.savefig(REPORT_ROOT / f"02_internal_metrics_exact_source_v39ab.{suffix}", facecolor="white", **kwargs)
    plt.close(fig)


def _external(
    variants: list[str], seeds: list[int], internal: list[dict[str, Any]], device: torch.device
) -> dict[str, Any]:
    if not HEIGHT_TRUTH.is_file() or not V38_ARRAYS.is_file():
        raise FileNotFoundError(f"fixed comparison arrays missing: {HEIGHT_TRUTH}, {V38_ARRAYS}")
    with np.load(HEIGHT_TRUTH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=np.float64)
        truth = np.asarray(stored["comsol"], dtype=np.float64)
        dimension_single = np.asarray(stored["dimension"], dtype=np.float64)
        v29_prediction = np.asarray(stored["local_field_v29"], dtype=np.float64)
        names = tuple(np.asarray(stored["case_names"]).astype(str).tolist())
    with np.load(V38_ARRAYS, allow_pickle=False) as stored:
        v38_prediction = np.asarray(stored["shared_coil_v38"], dtype=np.float64)
    if names != CASES:
        raise RuntimeError(f"height case order mismatch: {names} vs {CASES}")
    dimension = np.repeat(dimension_single[None], len(CASES), axis=0)

    ensemble: dict[str, np.ndarray] = {}
    per_seed: dict[str, np.ndarray] = {}
    layouts: list[list[dict[str, float]]] | None = None
    seed_rows: list[dict[str, Any]] = []
    for variant in variants:
        values: list[np.ndarray] = []
        for seed in seeds:
            prediction, layouts = _external_predict(_checkpoint_path(variant, seed), device)
            prediction = np.asarray(prediction, dtype=np.float64)
            values.append(prediction)
            for case_index, case in enumerate(CASES):
                seed_rows.append(
                    {"variant": f"v39{variant}", "seed": seed, "case": case, "relative_l2_error_pct": _relative_l2(prediction[case_index], truth[case_index])}
                )
        per_seed[variant] = np.asarray(values)
        ensemble[variant] = per_seed[variant].mean(axis=0)
    if layouts is None:
        raise RuntimeError("external layouts were not generated")

    models = {"Dimension-UNO": dimension, "SDF v29": v29_prediction, "SDF v38": v38_prediction}
    if "A" in ensemble:
        models["v39A"] = ensemble["A"]
    if "B" in ensemble:
        models["v39B"] = ensemble["B"]
    errors: list[dict[str, Any]] = []
    response: list[dict[str, Any]] = []
    for model_name, prediction in models.items():
        for case_index, case in enumerate(CASES):
            errors.append({"case": case, "model": model_name, "relative_l2_error_pct": _relative_l2(prediction[case_index], truth[case_index])})
        if model_name != "Dimension-UNO":
            response.extend(_response_metrics(prediction, truth, model_name))

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    _write_csv(REPORT_ROOT / "external_profile_errors.csv", errors)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response)
    _write_csv(REPORT_ROOT / "external_seed_metrics.csv", seed_rows)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz",
        radial_centers=radius,
        comsol=truth,
        dimension=dimension_single,
        local_field_v29=v29_prediction,
        shared_coil_v38=v38_prediction,
        v39a=ensemble.get("A", np.empty((0,))),
        v39b=ensemble.get("B", np.empty((0,))),
        v39a_per_seed=per_seed.get("A", np.empty((0,))),
        v39b_per_seed=per_seed.get("B", np.empty((0,))),
        case_names=np.asarray(CASES),
    )
    if "A" in ensemble and "B" in ensemble:
        _save_main_figure(radius, truth, dimension_single, v38_prediction, ensemble["A"], ensemble["B"], layouts, errors, response)
        _save_external_metric_figure(errors, response)
        _save_internal_figure(internal, seeds)

    summary = {
        "schema": "icp_exact_source_em_bottleneck_v39_evaluation",
        "data_guardrails": {
            "labelled_cases": 359,
            "new_comsol_teacher_cases": 0,
            "external_height_cases_used_for_checkpoint_selection": False,
            "ensemble_seeds": seeds,
        },
        "architecture": {
            "v39A": "analytic source complex Aphi plus orthogonal residual; v29 downstream retained",
            "v39B": "same EM stage; downstream receives predicted Aphi, Aphi gradients, condition and coordinates only",
            "raw_sdf_or_vacuum_downstream_bypass_in_v39B": False,
            "physical_equation_residual_loss": False,
        },
        "internal": internal,
        "external_profile_errors": errors,
        "external_response": response,
        "external_seed_metrics": seed_rows,
        "artifacts": [
            str(REPORT_ROOT / "00_bohm_flux_exact_source_v39ab_comparison.png"),
            str(REPORT_ROOT / "00_bohm_flux_exact_source_v39ab_comparison.svg"),
            str(REPORT_ROOT / "01_external_metrics_exact_source_v39ab.png"),
            str(REPORT_ROOT / "02_internal_metrics_exact_source_v39ab.png"),
        ],
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"external_profile_errors": errors, "external_response": response}, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> None:
    args = _args()
    variants = [value.strip().upper() for value in args.variants.split(",") if value.strip()]
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if any(variant not in VARIANTS for variant in variants):
        raise ValueError(f"variants must be drawn from {VARIANTS}: {variants}")
    device = v29._device()
    print(f"[device] {torch.cuda.get_device_name(device)}", flush=True)
    with np.load(v29.CACHE_PATH, allow_pickle=False) as stored:
        cache = {key: np.asarray(stored[key]) for key in stored.files}
    per_coil_raw = v35._build_per_coil_vacuum_cache(cache)
    state = _prepare_state(cache, per_coil_raw)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.stage == "smoke":
        for variant in variants:
            _train_seed(
                variant, seeds[0], cache, state, 2, 2, 1 if variant == "A" else 0,
                min(8, args.batch_size), min(3, args.pair_batch_size),
                args.base_learning_rate, args.new_learning_rate, device, smoke=True,
            )
        return

    if args.stage in ("train", "all"):
        for variant in variants:
            for seed in seeds:
                _train_seed(
                    variant, seed, cache, state, args.epochs, args.patience,
                    args.em_warmup_epochs if variant == "A" else 0,
                    args.batch_size, args.pair_batch_size,
                    args.base_learning_rate, args.new_learning_rate, device,
                )
                gc.collect()
                torch.cuda.empty_cache()

    internal: list[dict[str, Any]]
    if args.stage in ("internal", "all"):
        internal = _internal(variants, seeds, cache, per_coil_raw, device)
    else:
        path = REPORT_ROOT / "internal_metrics.csv"
        internal = list(csv.DictReader(path.open("r", encoding="utf-8", newline=""))) if path.is_file() else []
    if args.stage in ("external", "all"):
        if not internal:
            internal = _internal(variants, seeds, cache, per_coil_raw, device)
        _external(variants, seeds, internal, device)


if __name__ == "__main__":
    main()
