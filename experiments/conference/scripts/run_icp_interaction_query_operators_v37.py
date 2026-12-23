#!/usr/bin/env python3
"""Compare two geometry-general SDF operators on unseen coil-height gradients.

This isolated conference experiment implements two non-naive architectural
changes without adding COMSOL teacher cases:

1. ``interaction``: a field-stage permutation-invariant Set Operator with
   explicit pairwise coil interactions before Aphi/Pabs/plasma prediction.
2. ``wafer_query``: a continuous wafer-query head that attends to every coil
   using query-relative coordinates, per-coil SDF features, and analytic
   per-coil vacuum fields.

Both variants use the existing 359 labelled cases, the fixed structure-group
split, the same v29 initial checkpoints, and the same paired response loss as
v35.  The external height-gradient COMSOL cases are opened only by the
evaluation stage and never influence gradients, early stopping, or model
selection.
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

from experiments.conference.scripts import prepare_icp_uno_gradient_geometry_inference_v32 as height_v34  # noqa: E402
from experiments.conference.scripts import run_icp_additive_response_operator_v36 as v36  # noqa: E402
from experiments.conference.scripts import run_icp_local_field_operator_v29 as v29  # noqa: E402
from experiments.conference.scripts import run_icp_response_preserving_operator_v35 as v35  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


RUN_ROOT = ROOT / "runs/icp_interaction_query_operators_v37"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_interaction_query_operators_v37"
VARIANTS = ("interaction", "wafer_query")
VARIANT_LABELS = {
    "interaction": "Interaction Set SDF v37-I",
    "wafer_query": "Wafer-query SDF v37-Q",
}
SEEDS = v35.SEEDS
CASES = v35.CASES
CASE_TITLES = v35.CASE_TITLES
RADIAL_BINS = v35.RADIAL_BINS
HEIGHT_TRUTH = v35.HEIGHT_TRUTH


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "evaluate", "all"), default="all")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=18)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--base-learning-rate", type=float, default=2.0e-4)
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


class InteractionAwarePerCoilEncoder(nn.Module):
    """Set encoder with explicit first- and second-order coil terms.

    The first 32 output channels are initialized to the v29 sum/max path.  The
    pairwise path starts at zero through ``fusion`` so the experiment begins at
    the same functional baseline and learns only supported interaction terms.
    """

    def __init__(self, context_channels: int, width: int = 16):
        super().__init__()
        self.width = int(width)
        self.shared = nn.Sequential(
            nn.Conv2d(9, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(4, width),
            nn.GELU(),
        )
        self.pair = nn.Sequential(
            nn.Conv2d(3 * width, width, 1),
            nn.GroupNorm(4, width),
            nn.GELU(),
            v29.ResidualBlock(width, 2),
        )
        self.context_gate = nn.Sequential(
            nn.Conv2d(width + context_channels, width, 1),
            nn.GELU(),
            nn.Conv2d(width, width, 1),
            nn.Sigmoid(),
        )
        self.fusion = nn.Conv2d(3 * width, 2 * width, 1)
        with torch.no_grad():
            self.fusion.weight.zero_()
            self.fusion.bias.zero_()
            for channel in range(2 * width):
                self.fusion.weight[channel, channel, 0, 0] = 1.0

    def new_parameters(self) -> list[nn.Parameter]:
        return list(self.pair.parameters()) + list(self.context_gate.parameters()) + list(self.fusion.parameters())

    def forward(
        self,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        batch, slots, _, height, width = coils.shape
        geometry = v35.QueryAwarePerCoilEncoder._geometry_channels(coils, per_coil_vacuum)
        encoded = self.shared(geometry.reshape(batch * slots, 9, height, width)).reshape(
            batch, slots, self.width, height, width
        )
        active = (torch.arange(slots, device=coils.device)[None] < counts[:, None]).to(encoded.dtype)
        active5 = active[:, :, None, None, None]
        summed = (encoded * active5).sum(dim=1) / active.sum(dim=1)[:, None, None, None].sqrt().clamp_min(1.0)
        maximum = encoded.masked_fill(active5 < 0.5, -1.0e4).max(dim=1).values

        pair_features: list[torch.Tensor] = []
        pair_masks: list[torch.Tensor] = []
        for first in range(slots):
            for second in range(first + 1, slots):
                lhs = encoded[:, first]
                rhs = encoded[:, second]
                pair_features.append(torch.cat([lhs + rhs, torch.abs(lhs - rhs), lhs * rhs], dim=1))
                pair_masks.append(active[:, first] * active[:, second])
        stacked = torch.stack(
            [self.pair(values) for values in pair_features], dim=1
        )
        masks = torch.stack(pair_masks, dim=1)[:, :, None, None, None]
        pair_count = masks.sum(dim=1).clamp_min(1.0)
        pairwise = (stacked * masks).sum(dim=1) / pair_count.sqrt()
        pairwise = pairwise * self.context_gate(torch.cat([pairwise, context], dim=1))
        return self.fusion(torch.cat([summed, maximum, pairwise], dim=1))


class InteractionAwareFieldOperator(v35.ResponsePreservingOperator):
    """v29/v35 field pipeline with explicit coil interactions upstream."""

    def __init__(self, condition_dim: int):
        super().__init__(condition_dim)
        self.coils = InteractionAwarePerCoilEncoder(context_channels=4 + 2 + 16, width=16)

    def new_parameters(self) -> list[nn.Parameter]:
        return self.coils.new_parameters()


class ContinuousWaferQueryHead(nn.Module):
    """Continuous radial query decoder with coil-relative geometry context."""

    def __init__(self, condition_dim: int, field_channels: int = 64, token_width: int = 24, hidden: int = 48):
        super().__init__()
        self.token_width = int(token_width)
        self.hidden = int(hidden)
        self.token_encoder = nn.Sequential(
            nn.Conv2d(9, token_width, 3, padding=1),
            nn.GroupNorm(6, token_width),
            nn.GELU(),
            v29.ResidualBlock(token_width, 2),
        )
        # global mean + boundary-weighted mean + 8 explicit geometry/field statistics
        self.token_projection = nn.Sequential(
            nn.Linear(2 * token_width + 8, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.condition = nn.Sequential(nn.Linear(condition_dim, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU())
        self.query_projection = nn.Sequential(nn.Linear(6 + 16, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        # token + dr,dz,dr^2,dz^2,inverse-distance + sampled Aphi/Br/Bz
        coil_query_dim = hidden + 5 + 3
        self.key = nn.Sequential(nn.Linear(coil_query_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.value = nn.Sequential(nn.Linear(coil_query_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.axial_weights = nn.Conv2d(field_channels, 1, 1)
        self.field_projection = nn.Sequential(nn.Linear(field_channels, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.decoder = nn.Sequential(
            nn.Linear(3 * hidden, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    @staticmethod
    def _geometry_stats(coils: torch.Tensor, per_coil_vacuum: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, slots, _, height, width = coils.shape
        mask = coils[:, :, 1].clamp_min(0.0)
        mass = mask.sum(dim=(2, 3)).clamp_min(1.0e-6)
        r = torch.linspace(-1.0, 1.0, width, device=coils.device, dtype=coils.dtype)
        z = torch.linspace(-1.0, 1.0, height, device=coils.device, dtype=coils.dtype)
        rr = r[None, None, None, :]
        zz = z[None, None, :, None]
        center_r = (mask * rr).sum(dim=(2, 3)) / mass
        center_z = (mask * zz).sum(dim=(2, 3)) / mass
        std_r = torch.sqrt(((mask * torch.square(rr - center_r[:, :, None, None])).sum(dim=(2, 3)) / mass).clamp_min(1.0e-8))
        std_z = torch.sqrt(((mask * torch.square(zz - center_z[:, :, None, None])).sum(dim=(2, 3)) / mass).clamp_min(1.0e-8))
        area = torch.log1p(mass / float(height * width))
        field_rms = torch.sqrt(torch.mean(torch.square(per_coil_vacuum), dim=(3, 4)).clamp_min(1.0e-10))
        stats = torch.cat(
            [
                center_r[:, :, None],
                center_z[:, :, None],
                std_r[:, :, None],
                std_z[:, :, None],
                area[:, :, None],
                field_rms,
            ],
            dim=2,
        )
        return stats, center_r, center_z

    def forward(
        self,
        field: torch.Tensor,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        batch, slots, _, height, width = coils.shape
        geometry = v35.QueryAwarePerCoilEncoder._geometry_channels(coils, per_coil_vacuum)
        encoded = self.token_encoder(geometry.reshape(batch * slots, 9, height, width)).reshape(
            batch, slots, self.token_width, height, width
        )
        boundary = torch.exp(-torch.abs(coils[:, :, 0:1]) / 0.20)
        global_mean = encoded.mean(dim=(3, 4))
        boundary_mean = (encoded * boundary).sum(dim=(3, 4)) / boundary.sum(dim=(3, 4)).clamp_min(1.0e-6)
        stats, center_r, center_z = self._geometry_stats(coils, per_coil_vacuum)
        token = self.token_projection(torch.cat([global_mean, boundary_mean, stats], dim=2))

        query_r = torch.linspace(-1.0, 1.0, RADIAL_BINS, device=coils.device, dtype=coils.dtype)
        query_features = torch.stack(
            [
                query_r,
                torch.square(query_r),
                torch.sin(math.pi * query_r),
                torch.cos(math.pi * query_r),
                torch.sin(2.0 * math.pi * query_r),
                torch.cos(2.0 * math.pi * query_r),
            ],
            dim=1,
        )[None].expand(batch, -1, -1)
        condition_features = self.condition(condition)[:, None].expand(-1, RADIAL_BINS, -1)
        query = self.query_projection(torch.cat([query_features, condition_features], dim=2))

        dr = query_r[None, None, :] - center_r[:, :, None]
        # The wafer is the lower axial boundary of the normalized field grid.
        dz = -1.0 - center_z[:, :, None]
        inverse_distance = torch.rsqrt(torch.square(dr) + torch.square(dz) + 0.04)
        sampled = F.interpolate(
            per_coil_vacuum[:, :, :, 0, :].reshape(batch * slots, 3, width),
            size=RADIAL_BINS,
            mode="linear",
            align_corners=True,
        ).reshape(batch, slots, 3, RADIAL_BINS).permute(0, 1, 3, 2)
        token_map = token[:, :, None].expand(-1, -1, RADIAL_BINS, -1)
        relative = torch.stack([dr, dz.expand_as(dr), torch.square(dr), torch.square(dz).expand_as(dr), inverse_distance], dim=3)
        coil_query = torch.cat([token_map, relative, sampled], dim=3)
        keys = self.key(coil_query)
        values = self.value(coil_query)
        logits = torch.sum(keys * query[:, None], dim=3) / math.sqrt(float(self.hidden))
        active = torch.arange(slots, device=coils.device)[None] < counts[:, None]
        logits = logits.masked_fill(~active[:, :, None], -1.0e4)
        attention = torch.softmax(logits, dim=1)
        attended = torch.sum(values * attention[:, :, :, None], dim=1)

        axial = torch.softmax(self.axial_weights(field), dim=2)
        radial_field = (field * axial).sum(dim=2)
        radial_field = F.interpolate(radial_field, size=RADIAL_BINS, mode="linear", align_corners=True)
        radial_field = self.field_projection(radial_field.transpose(1, 2))
        correction = self.decoder(torch.cat([query, attended, radial_field], dim=2))
        return torch.cat([correction[:, :, 0], correction[:, :, 1]], dim=1)


class WaferQueryRelativeOperator(v35.ResponsePreservingOperator):
    """v35 field backbone plus a continuous query-relative correction."""

    def __init__(self, condition_dim: int):
        super().__init__(condition_dim)
        self.query_head = ContinuousWaferQueryHead(condition_dim)

    def new_parameters(self) -> list[nn.Parameter]:
        return (
            list(self.coils.attention.parameters())
            + list(self.coils.fusion.parameters())
            + list(self.query_head.parameters())
        )

    def forward(
        self,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
        vacuum: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        output = super().forward(coils, per_coil_vacuum, counts, condition, vacuum)
        query_correction = self.query_head(output["common"], coils, per_coil_vacuum, counts, condition)
        return {**output, "profile": output["profile"] + query_correction, "query_correction": query_correction}


def _build_model(variant: str, condition_dim: int) -> nn.Module:
    if variant == "interaction":
        return InteractionAwareFieldOperator(condition_dim)
    if variant == "wafer_query":
        return WaferQueryRelativeOperator(condition_dim)
    raise ValueError(f"unknown variant: {variant}")


def _checkpoint_payload(
    model: nn.Module,
    variant: str,
    state: dict[str, Any],
    seed: int,
    epoch: int,
    metrics: dict[str, Any],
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
        "schema": "icp_interaction_query_operators_v37",
        "variant": variant,
        "seed": int(seed),
        "best_epoch": int(epoch),
        "validation": metrics,
        "condition_dim": int(state["condition"].shape[1]),
        "normalization": {key: np.asarray(state[key]) for key in array_keys},
        "model_state": copy.deepcopy(model.state_dict()),
        "selection_uses_external_height_cases": False,
    }


def _restore(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = _build_model(str(payload["variant"]), int(payload["condition_dim"])).to(device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def _train_seed(
    variant: str,
    seed: int,
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    _seed(seed)
    run_dir = RUN_ROOT / variant / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tensors = v35._tensors(cache, state, device)
    train = np.flatnonzero(state["splits"] == "train")
    val = np.flatnonzero(state["splits"] == "val")
    train_pairs = v35._make_pairs(train, cache, state)
    val_pairs = v35._make_pairs(val, cache, state)
    model = _build_model(variant, state["condition"].shape[1]).to(device)
    v35._initialize_from_v29(model, v29.RUN_ROOT / f"seed_{seed}/best.pt", device)

    new_parameters = list(model.new_parameters())
    new_ids = {id(parameter) for parameter in new_parameters}
    base_parameters = [parameter for parameter in model.parameters() if id(parameter) not in new_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": base_parameters, "lr": float(args.base_learning_rate)},
            {"params": new_parameters, "lr": float(args.new_learning_rate)},
        ],
        weight_decay=2.0e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(args.epochs)), eta_min=3.0e-5
    )
    best = math.inf
    best_epoch = 0
    stalled = 0
    history: list[dict[str, Any]] = []
    started = time.time()

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        absolute_losses: list[float] = []
        response_losses: list[float] = []
        response_gains: list[float] = []
        rng = np.random.default_rng(seed * 3100 + epoch)
        shuffled_pairs = train_pairs[rng.permutation(len(train_pairs))]
        pair_cursor = 0
        for (batch_indices,) in v29._loader(train, int(args.batch_size), True):
            idx = batch_indices.to(device)
            if pair_cursor + int(args.pair_batch_size) > len(shuffled_pairs):
                shuffled_pairs = train_pairs[rng.permutation(len(train_pairs))]
                pair_cursor = 0
            pair_batch = shuffled_pairs[pair_cursor : pair_cursor + int(args.pair_batch_size)]
            pair_cursor += int(args.pair_batch_size)
            first_idx = torch.as_tensor(pair_batch[:, 0], dtype=torch.long, device=device)
            second_idx = torch.as_tensor(pair_batch[:, 1], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            output = v35._forward(model, idx, tensors)
            absolute, _ = v29._losses(output, idx, tensors)
            first = v35._forward(model, first_idx, tensors)
            second = v35._forward(model, second_idx, tensors)
            response, response_parts = v35._response_loss(first, second, first_idx, second_idx, tensors)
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

        predicted = v35._predict(model, val, tensors, 64)
        validation = v35._split_metrics(predicted, val, cache, state, val_pairs)
        selection_score = float(validation["mean_flux_relative_l2_pct"] + 0.08 * validation["pair_relative_l2_pct"])
        row = {
            "epoch": epoch,
            "train_absolute_loss": float(np.mean(absolute_losses)),
            "train_response_loss": float(np.mean(response_losses)),
            "train_pair_gain": float(np.mean(response_gains)),
            "val_flux_relative_l2_pct": validation["mean_flux_relative_l2_pct"],
            "val_pair_relative_l2_pct": validation["pair_relative_l2_pct"],
            "val_pair_response_gain": validation["pair_response_gain"],
            "val_pair_direction_cosine": validation["pair_direction_cosine"],
            "selection_score": selection_score,
            "base_learning_rate": float(optimizer.param_groups[0]["lr"]),
            "new_learning_rate": float(optimizer.param_groups[1]["lr"]),
        }
        history.append(row)
        if selection_score < best - 1.0e-4:
            best = selection_score
            best_epoch = epoch
            stalled = 0
            torch.save(
                _checkpoint_payload(model, variant, state, seed, epoch, validation),
                run_dir / "best.pt",
            )
        else:
            stalled += 1
        if epoch == 1 or epoch % 10 == 0 or stalled >= int(args.patience):
            print(
                f"[{variant} seed={seed}] epoch={epoch:03d} "
                f"val={validation['mean_flux_relative_l2_pct']:.3f}% "
                f"pair={validation['pair_relative_l2_pct']:.2f}% "
                f"gain={validation['pair_response_gain']:.3f} "
                f"cos={validation['pair_direction_cosine']:.3f} "
                f"best={best:.3f} elapsed={time.time()-started:.1f}s",
                flush=True,
            )
        if stalled >= int(args.patience):
            break
    _write_csv(run_dir / "history.csv", history)
    print(f"[{variant} seed={seed}] complete best_epoch={best_epoch} score={best:.3f}", flush=True)


def _smoke(
    variants: list[str],
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    per_coil_raw: np.ndarray,
    device: torch.device,
) -> None:
    tensors = v35._tensors(cache, state, device)
    train = np.flatnonzero(state["splits"] == "train")[:4]
    idx = torch.as_tensor(train, dtype=torch.long, device=device)
    for variant in variants:
        model = _build_model(variant, state["condition"].shape[1]).to(device)
        v35._initialize_from_v29(model, v29.RUN_ROOT / f"seed_{SEEDS[0]}/best.pt", device)
        model.train()
        output = v35._forward(model, idx, tensors)
        loss, _ = v29._losses(output, idx, tensors)
        loss.backward()
        finite = all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
        print(
            f"[smoke {variant}] loss={float(loss.detach()):.6f} profile={tuple(output['profile'].shape)} "
            f"finite_gradients={finite}",
            flush=True,
        )
        if not finite or output["profile"].shape != (len(train), 2 * RADIAL_BINS):
            raise RuntimeError(f"smoke failed for {variant}")
        del model
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
def _external_predict(path: Path, device: torch.device) -> tuple[np.ndarray, list[list[dict[str, float]]]]:
    model, payload = _restore(path, device)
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


def _external_metrics(prediction: np.ndarray, truth: np.ndarray, model: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    errors = [
        {
            "case": case,
            "model": model,
            "relative_l2_error_pct": v35._relative_l2(prediction[index], truth[index]),
        }
        for index, case in enumerate(CASES)
    ]
    return errors, v35._response_metrics(prediction, truth, model)


def _save_main_figure(
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    v36_prediction: np.ndarray,
    interaction: np.ndarray,
    wafer_query: np.ndarray,
    layouts: list[list[dict[str, float]]],
    errors: list[dict[str, Any]],
    response: list[dict[str, Any]],
) -> None:
    fig = plt.figure(figsize=(21.5, 9.7))
    grid = fig.add_gridspec(2, 3, height_ratios=(0.72, 2.65), hspace=0.08, wspace=0.22)
    profile_axes: list[plt.Axes] = []
    all_values = np.concatenate([truth.ravel(), dimension.ravel(), v36_prediction.ravel(), interaction.ravel(), wafer_query.ravel()])
    y_min = float(np.min(all_values) - 0.05 * np.ptp(all_values))
    y_max = float(np.max(all_values) + 0.05 * np.ptp(all_values))

    def error(case: str, model: str) -> float:
        return next(float(row["relative_l2_error_pct"]) for row in errors if row["case"] == case and row["model"] == model)

    def gain(case: str, model: str) -> float:
        return next(float(row["response_norm_ratio_pred_over_comsol"]) for row in response if row["case"] == case and row["model"] == model)

    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        v35._draw_layout(layout_axis, layouts[index])
        layout_axis.set_title(title, fontsize=13.5, weight="bold", pad=6)
        axis = fig.add_subplot(grid[1, index])
        profile_axes.append(axis)
        axis.plot(radius, truth[index], color="#111827", linewidth=2.7, label="COMSOL", zorder=6)
        axis.plot(radius, dimension[index], color="#9CA3AF", linewidth=1.9, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, v36_prediction[index], color="#CC79A7", linewidth=2.0, linestyle=":", marker="o", markersize=3.1, label="SDF v36")
        axis.plot(radius, interaction[index], color="#2563EB", linewidth=2.4, marker="s", markersize=3.0, label="Interaction Set v37-I")
        axis.plot(radius, wafer_query[index], color="#D97706", linewidth=2.3, linestyle="-.", marker="^", markersize=3.2, label="Wafer-query v37-Q")
        axis.set_xlim(float(radius[0]) - 0.8, float(radius[-1]) + 0.8)
        axis.set_ylim(y_min, y_max)
        axis.set_xlabel("wafer radius r (cm)", fontsize=11)
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)", fontsize=11)
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        line = (
            f"relative L2: v36 {error(case, 'SDF v36'):.2f}%  |  "
            f"v37-I {error(case, VARIANT_LABELS['interaction']):.2f}%  |  "
            f"v37-Q {error(case, VARIANT_LABELS['wafer_query']):.2f}%"
        )
        if index > 0:
            line += (
                f"\nresponse gain: v36 {gain(case, 'SDF v36'):.2f}  |  "
                f"v37-I {gain(case, VARIANT_LABELS['interaction']):.2f}  |  "
                f"v37-Q {gain(case, VARIANT_LABELS['wafer_query']):.2f}  (ideal 1.00)"
            )
        axis.text(
            0.02,
            0.025,
            line,
            transform=axis.transAxes,
            fontsize=8.4,
            color="#475569",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.93},
        )
    fig.suptitle("Bohm-flux response to per-coil height gradients", fontsize=21, weight="bold", y=0.99)
    fig.text(
        0.5,
        0.955,
        "Interaction-aware field aggregation and continuous wafer-query decoding; same 359 labelled cases; height COMSOL excluded from training and selection",
        ha="center",
        fontsize=11.5,
        color="#64748B",
    )
    handles, labels = profile_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.005), fontsize=10.5)
    fig.subplots_adjust(bottom=0.09, top=0.91, left=0.055, right=0.985)
    for suffix in ("png", "svg"):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_interaction_query_v37_comparison.{suffix}", dpi=180 if suffix == "png" else None)
    plt.close(fig)


def _save_metric_figure(errors: list[dict[str, Any]], response: list[dict[str, Any]]) -> None:
    models = ["SDF v29", "SDF v36", VARIANT_LABELS["interaction"], VARIANT_LABELS["wafer_query"]]
    labels = ["v29", "v36", "v37-I\ninteraction", "v37-Q\nwafer query"]
    colors = ["#94A3B8", "#CC79A7", "#2563EB", "#D97706"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    case_titles = {"anchor": "Equal height", "height_gradient_mild": "Mild height gradient", "height_gradient": "Strong height gradient"}
    for index, case in enumerate(CASES):
        if case == "anchor":
            values = [next(float(row["relative_l2_error_pct"]) for row in errors if row["case"] == case and row["model"] == model) for model in models]
            title = "Anchor profile error"
            ylabel = "relative L2 error (%)"
            ideal = None
        else:
            values = [next(float(row["response_norm_ratio_pred_over_comsol"]) for row in response if row["case"] == case and row["model"] == model) for model in models]
            title = f"{case_titles[case]} response gain"
            ylabel = "predicted change / COMSOL change"
            ideal = 1.0
        x = np.arange(len(models))
        axes[index].bar(x, values, color=colors, edgecolor="#334155", linewidth=0.6)
        axes[index].set_xticks(x, labels)
        axes[index].set_title(title, weight="bold")
        axes[index].set_ylabel(ylabel)
        axes[index].set_ylim(0.0, max(max(values) * 1.24, 1.08 if ideal is not None else 0.0))
        if ideal is not None:
            axes[index].axhline(ideal, color="#111827", linestyle="--", linewidth=1.2, label="COMSOL agreement")
        for xpos, value in zip(x, values, strict=True):
            axes[index].text(xpos, value + 0.025 * axes[index].get_ylim()[1], f"{value:.2f}", ha="center", fontsize=9)
        axes[index].grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axes[index].spines[["top", "right"]].set_visible(False)
    fig.suptitle("External height-response metrics", fontsize=18, weight="bold")
    fig.text(0.5, 0.93, "Three-seed ensembles; external height cases excluded from training, early stopping, and calibration", ha="center", color="#64748B")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    for suffix in ("png", "svg"):
        fig.savefig(REPORT_ROOT / f"01_external_metrics_interaction_query_v37.{suffix}", dpi=180 if suffix == "png" else None)
    plt.close(fig)


def _save_seed_figure(seed_response: list[dict[str, Any]]) -> None:
    models = [VARIANT_LABELS["interaction"], VARIANT_LABELS["wafer_query"]]
    colors = {models[0]: "#2563EB", models[1]: "#D97706"}
    markers = {models[0]: "s", models[1]: "^"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    for axis, case, title in zip(axes, CASES[1:], ("Mild height gradient", "Strong height gradient"), strict=True):
        for model in models:
            rows = sorted(
                [row for row in seed_response if row["case"] == case and row["model"] == model],
                key=lambda row: int(row["seed"]),
            )
            axis.plot(
                [str(row["seed"]) for row in rows],
                [float(row["response_gain"]) for row in rows],
                color=colors[model], marker=markers[model], linewidth=2.0, label=model,
            )
        axis.axhline(1.0, color="#111827", linestyle="--", linewidth=1.1)
        axis.set_title(title, weight="bold")
        axis.set_xlabel("training seed")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("response gain")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Seed stability of unseen height response", fontsize=17, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for suffix in ("png", "svg"):
        fig.savefig(REPORT_ROOT / f"02_seed_stability_interaction_query_v37.{suffix}", dpi=180 if suffix == "png" else None)
    plt.close(fig)


def _evaluate(
    variants: list[str],
    seeds: list[int],
    cache: dict[str, np.ndarray],
    per_coil_raw: np.ndarray,
    device: torch.device,
) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    with np.load(HEIGHT_TRUTH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=np.float64)
        truth = np.asarray(stored["comsol"], dtype=np.float64)
        dimension_single = np.asarray(stored["dimension"], dtype=np.float64)
        v29_prediction = np.asarray(stored["local_field_v29"], dtype=np.float64)
        names = tuple(np.asarray(stored["case_names"]).astype(str).tolist())
    if names != CASES:
        raise RuntimeError(f"height case mismatch: {names} vs {CASES}")
    with np.load(v36.REPORT_ROOT / "comparison_arrays.npz", allow_pickle=False) as stored:
        v36_prediction = np.asarray(stored["additive_response_v36"], dtype=np.float64)
    dimension = np.repeat(dimension_single[None], len(CASES), axis=0)

    predictions: dict[str, np.ndarray] = {}
    per_seed_predictions: dict[str, np.ndarray] = {}
    layouts: list[list[dict[str, float]]] | None = None
    internal_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    for variant in variants:
        variant_predictions: list[np.ndarray] = []
        for seed in seeds:
            checkpoint = RUN_ROOT / variant / f"seed_{seed}" / "best.pt"
            prediction, current_layouts = _external_predict(checkpoint, device)
            variant_predictions.append(prediction)
            layouts = current_layouts
            model, payload = _restore(checkpoint, device)
            state = v35._state_from_payload(payload, cache, per_coil_raw)
            tensors = v35._tensors(cache, state, device)
            for split_name in ("val", "test"):
                indices = np.flatnonzero(state["splits"] == split_name)
                pairs = v35._make_pairs(indices, cache, state)
                metrics = v35._split_metrics(v35._predict(model, indices, tensors, 64), indices, cache, state, pairs)
                internal_rows.append({"variant": variant, "seed": seed, "split": split_name, **metrics})
            for row in v35._response_metrics(prediction, truth, VARIANT_LABELS[variant]):
                seed_rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "case": row["case"],
                        "model": VARIANT_LABELS[variant],
                        "response_gain": row["response_norm_ratio_pred_over_comsol"],
                        "direction_cosine": row["response_direction_cosine"],
                    }
                )
            del model, tensors
            gc.collect()
            torch.cuda.empty_cache()
        stacked = np.stack(variant_predictions)
        per_seed_predictions[variant] = stacked
        predictions[variant] = stacked.mean(axis=0)
    if layouts is None:
        raise RuntimeError("no external layouts generated")

    errors: list[dict[str, Any]] = []
    response: list[dict[str, Any]] = []
    baseline_predictions = {
        "Dimension-UNO": dimension,
        "SDF v29": v29_prediction,
        "SDF v36": v36_prediction,
        **{VARIANT_LABELS[variant]: predictions[variant] for variant in variants},
    }
    for model, prediction in baseline_predictions.items():
        model_errors, model_response = _external_metrics(prediction, truth, model)
        errors.extend(model_errors)
        if model != "Dimension-UNO":
            response.extend(model_response)

    _write_csv(REPORT_ROOT / "external_profile_errors.csv", errors)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response)
    _write_csv(REPORT_ROOT / "external_seed_response_stability.csv", seed_rows)
    _write_csv(REPORT_ROOT / "internal_metrics.csv", internal_rows)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz",
        radial_centers=radius,
        comsol=truth,
        dimension=dimension_single,
        local_field_v29=v29_prediction,
        additive_response_v36=v36_prediction,
        interaction_v37=predictions["interaction"],
        wafer_query_v37=predictions["wafer_query"],
        interaction_per_seed=per_seed_predictions["interaction"],
        wafer_query_per_seed=per_seed_predictions["wafer_query"],
        case_names=np.asarray(CASES),
    )
    summary = {
        "schema": "icp_interaction_query_operators_v37_evaluation",
        "data": {
            "labelled_training_cases": 359,
            "new_comsol_teacher_cases": 0,
            "external_height_cases_used_for_gradient_updates": False,
            "external_height_cases_used_for_checkpoint_or_seed_selection": False,
            "external_height_cases_used_for_calibration_or_postprocessing": False,
            "seeds": seeds,
        },
        "architectures": {
            "interaction": "field-stage first-order plus explicit pairwise permutation-invariant coil terms",
            "wafer_query": "continuous radial query attention using relative coil coordinates, SDF tokens, and per-coil vacuum fields",
        },
        "external_profile_errors": errors,
        "external_response": response,
        "external_seed_response_stability": seed_rows,
        "internal": internal_rows,
    }
    (REPORT_ROOT / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_main_figure(
        radius,
        truth,
        dimension,
        v36_prediction,
        predictions["interaction"],
        predictions["wafer_query"],
        layouts,
        errors,
        response,
    )
    _save_metric_figure(errors, response)
    _save_seed_figure(seed_rows)
    (REPORT_ROOT / "CHART_CONTRACT.md").write_text(
        """# Chart contract: interaction/query v37\n\n"
        "- Question: Do field-stage pair interactions or continuous query-relative decoding recover the unseen per-coil height response?\n"
        "- Takeaway: compare profile shape, external relative-L2 error, response gain, and seed stability without using external height labels for fitting or selection.\n"
        "- Main form: three-panel line comparison with common y-scale and explicit coil layouts.\n"
        "- Supporting forms: zero-based categorical bars for error/gain and a per-seed response-gain line plot.\n"
        "- Palette: neutral COMSOL/Dimension references; pink prior SDF; blue interaction; orange wafer-query. Line style and markers supplement color.\n"
        "- Outputs: 00 main profile figure, 01 aggregate metrics, 02 seed stability, each in PNG and SVG.\n"
        """,
        encoding="utf-8",
    )


def main() -> None:
    args = _args()
    variants = [value.strip() for value in str(args.variants).split(",") if value.strip()]
    seeds = [int(value) for value in str(args.seeds).split(",") if value.strip()]
    unknown = sorted(set(variants) - set(VARIANTS))
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")
    with np.load(v29.CACHE_PATH, allow_pickle=False) as stored:
        cache = {key: np.asarray(stored[key]) for key in stored.files}
    per_coil_raw = v35._build_per_coil_vacuum_cache(cache)
    state = v35._prepare_state(cache, per_coil_raw)
    if args.stage == "smoke":
        _smoke(variants, cache, state, per_coil_raw, device)
        return
    if args.stage in ("train", "all"):
        for variant in variants:
            for seed in seeds:
                _train_seed(variant, seed, cache, state, args, device)
                gc.collect()
                torch.cuda.empty_cache()
    if args.stage in ("evaluate", "all"):
        _evaluate(variants, seeds, cache, per_coil_raw, device)


if __name__ == "__main__":
    main()
