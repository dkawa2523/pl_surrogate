#!/usr/bin/env python3
"""Add a shared per-coil response operator to the fixed v29 backbone.

The fixed v29 field pipeline supplies global nonlinear coil interactions.  A
new additive branch applies one shared local operator to every per-coil SDF and
analytic vacuum field and sums the resulting Bohm-profile corrections.  This
is the inductive bias needed to transfer common-height training variations to
unseen differential coil-height combinations without adding COMSOL labels or
using a physics-residual loss.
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
from experiments.conference.scripts import run_icp_local_field_operator_v29 as v29  # noqa: E402
from experiments.conference.scripts import run_icp_response_preserving_operator_v35 as v35  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402


RUN_ROOT = ROOT / "runs/icp_additive_response_operator_v36"
REPORT_ROOT = ROOT / "reports/icp_conference_materials/uno_additive_response_v36"
SEEDS = v35.SEEDS
CASES = v35.CASES
CASE_TITLES = v35.CASE_TITLES
RADIAL_BINS = v35.RADIAL_BINS
HEIGHT_TRUTH = v35.HEIGHT_TRUTH


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "train", "internal", "external", "all"), default="all")
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=38)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--pair-batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=9.0e-4)
    return parser.parse_args()


def _seed(value: int) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    v35._write_csv(path, rows)


class SharedPerCoilProfileHead(nn.Module):
    """Nonlinear local response map shared by every coil and summed as a set."""

    def __init__(self, condition_dim: int, width: int = 24):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(condition_dim, 32), nn.GELU(), nn.Linear(32, 12), nn.GELU())
        self.local = nn.Sequential(
            nn.Conv2d(9 + 2 + 12, width, 5, padding=2),
            nn.GroupNorm(6, width),
            nn.GELU(),
            v29.ResidualBlock(width, 1),
            v29.ResidualBlock(width, 2),
            v29.ResidualBlock(width, 4),
        )
        self.profile = v29.RadialProfileHead(width)
        nn.init.zeros_(self.profile.output.weight)
        nn.init.zeros_(self.profile.output.bias)

    @staticmethod
    def _coordinates(batch: int, height: int, width: int, reference: torch.Tensor) -> torch.Tensor:
        return v29.LocalFieldOperator._coordinates(batch, height, width, reference)

    def forward(
        self,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        batch, slots, _, height, width = coils.shape
        geometry = v35.QueryAwarePerCoilEncoder._geometry_channels(coils, per_coil_vacuum)
        coordinates = self._coordinates(batch, height, width, coils)[:, None].expand(-1, slots, -1, -1, -1)
        condition_map = self.condition(condition)[:, None, :, None, None].expand(-1, slots, -1, height, width)
        features = torch.cat([geometry, coordinates, condition_map], dim=2)
        local = self.local(features.reshape(batch * slots, -1, height, width))
        contribution = self.profile(local).reshape(batch, slots, 2 * RADIAL_BINS)
        active = (torch.arange(slots, device=coils.device)[None] < counts[:, None]).to(contribution.dtype)
        # Sum, rather than max or mean, keeps the response of each moved coil.
        return torch.sum(contribution * active[:, :, None], dim=1)


class AdditiveResponseOperator(nn.Module):
    def __init__(self, condition_dim: int):
        super().__init__()
        self.base = v35.ResponsePreservingOperator(condition_dim)
        self.additive = SharedPerCoilProfileHead(condition_dim)

    def freeze_base(self) -> None:
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.base.eval()

    def forward(
        self,
        coils: torch.Tensor,
        per_coil_vacuum: torch.Tensor,
        counts: torch.Tensor,
        condition: torch.Tensor,
        vacuum: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        base = self.base(coils, per_coil_vacuum, counts, condition, vacuum)
        correction = self.additive(coils, per_coil_vacuum, counts, condition)
        return {**base, "profile": base["profile"] + correction, "additive_profile": correction}


def _initialize(model: AdditiveResponseOperator, seed: int, device: torch.device) -> None:
    v35._initialize_from_v29(model.base, v29.RUN_ROOT / f"seed_{seed}/best.pt", device)
    # Recover the exact v29 max branch at initialization.  The additive head is
    # the only trainable change in this controlled ablation.
    with torch.no_grad():
        model.base.coils.fusion.weight.zero_()
        model.base.coils.fusion.bias.zero_()
        for channel in range(16):
            model.base.coils.fusion.weight[channel, channel, 0, 0] = 1.0
    model.freeze_base()


def _forward(model: AdditiveResponseOperator, indices: torch.Tensor, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    output = model(
        tensors["coils"][indices],
        tensors["per_coil_vacuum"][indices],
        tensors["counts"][indices],
        tensors["condition"][indices],
        tensors["vacuum"][indices],
    )
    output["task_log_variance"] = model.base.task_log_variance
    return output


def _profile_flux_loss(
    output: dict[str, torch.Tensor], indices: torch.Tensor, tensors: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, dict[str, float]]:
    profile = F.smooth_l1_loss(output["profile"], tensors["profile"][indices], beta=0.30)
    flux = v29._flux_from_profile(output["profile"], indices, tensors)
    truth = tensors["truth_flux"][indices]
    relative = torch.linalg.vector_norm((flux - truth) / 1.0e20, dim=1) / torch.linalg.vector_norm(
        truth / 1.0e20, dim=1
    ).clamp_min(1.0e-12)
    flux_loss = torch.mean(torch.square(relative))
    return profile + flux_loss, {
        "profile": float(profile.detach()),
        "flux_relative_l2_pct": float(relative.mean().detach() * 100.0),
    }


@torch.no_grad()
def _predict(
    model: AdditiveResponseOperator,
    indices: np.ndarray,
    tensors: dict[str, torch.Tensor],
    batch_size: int,
) -> dict[str, np.ndarray]:
    model.eval()
    collected: dict[str, list[np.ndarray]] = {"aphi": [], "pabs": [], "profile": [], "flux": [], "additive": []}
    device = next(model.parameters()).device
    for (batch_indices,) in v29._loader(np.asarray(indices), batch_size, False):
        idx = batch_indices.to(device)
        output = _forward(model, idx, tensors)
        collected["aphi"].append(output["aphi"].cpu().numpy())
        collected["pabs"].append(output["pabs"].cpu().numpy())
        collected["profile"].append(output["profile"].cpu().numpy())
        collected["flux"].append(v29._flux_from_profile(output["profile"], idx, tensors).cpu().numpy())
        collected["additive"].append(output["additive_profile"].cpu().numpy())
    return {key: np.concatenate(values) for key, values in collected.items()}


def _split_metrics(
    predicted: dict[str, np.ndarray],
    indices: np.ndarray,
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    pairs: np.ndarray,
) -> dict[str, float]:
    metrics = v29._split_metrics(predicted, indices, cache, state)
    metrics.update(v35._pair_metrics(predicted["profile"], indices, pairs, state))
    metrics["additive_profile_rms"] = float(np.sqrt(np.mean(np.square(predicted["additive"]))))
    return metrics


def _checkpoint_payload(
    model: AdditiveResponseOperator,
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
        "schema": "icp_additive_response_operator_v36",
        "seed": int(seed),
        "best_epoch": int(epoch),
        "validation": metrics,
        "condition_dim": int(state["condition"].shape[1]),
        "normalization": {key: np.asarray(state[key]) for key in array_keys},
        "model_state": copy.deepcopy(model.state_dict()),
        "selection_uses_external_height_cases": False,
    }


def _restore(path: Path, device: torch.device) -> tuple[AdditiveResponseOperator, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = AdditiveResponseOperator(int(payload["condition_dim"])).to(device)
    model.load_state_dict(payload["model_state"])
    model.freeze_base()
    model.eval()
    return model, payload


def _train_seed(
    seed: int,
    cache: dict[str, np.ndarray],
    state: dict[str, Any],
    epochs: int,
    patience: int,
    batch_size: int,
    pair_batch_size: int,
    learning_rate: float,
    device: torch.device,
) -> None:
    _seed(seed)
    run_dir = RUN_ROOT / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    tensors = v35._tensors(cache, state, device)
    train = np.flatnonzero(state["splits"] == "train")
    val = np.flatnonzero(state["splits"] == "val")
    train_pairs = v35._make_pairs(train, cache, state)
    val_pairs = v35._make_pairs(val, cache, state)
    model = AdditiveResponseOperator(state["condition"].shape[1]).to(device)
    _initialize(model, seed, device)
    optimizer = torch.optim.AdamW(model.additive.parameters(), lr=float(learning_rate), weight_decay=3.0e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=3.0e-5)
    best = math.inf
    best_epoch = 0
    stalled = 0
    history: list[dict[str, Any]] = []
    started = time.time()

    for epoch in range(1, int(epochs) + 1):
        model.train()
        model.base.eval()
        absolute_losses: list[float] = []
        response_losses: list[float] = []
        train_gains: list[float] = []
        rng = np.random.default_rng(seed * 2000 + epoch)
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
            absolute_output = _forward(model, idx, tensors)
            absolute, _ = _profile_flux_loss(absolute_output, idx, tensors)
            first = _forward(model, first_idx, tensors)
            second = _forward(model, second_idx, tensors)
            response, parts = v35._response_loss(first, second, first_idx, second_idx, tensors)
            scale = torch.clamp(absolute.detach() / response.detach().clamp_min(1.0e-6), 0.05, 8.0)
            ramp = min(1.0, float(epoch) / 15.0)
            loss = absolute + ramp * scale * response
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.additive.parameters(), 2.0)
            optimizer.step()
            absolute_losses.append(float(absolute.detach()))
            response_losses.append(float(response.detach()))
            train_gains.append(parts["pair_gain"])
        scheduler.step()

        predicted = _predict(model, val, tensors, 64)
        validation = _split_metrics(predicted, val, cache, state, val_pairs)
        score = float(validation["mean_flux_relative_l2_pct"] + 0.05 * validation["pair_relative_l2_pct"])
        row = {
            "epoch": epoch,
            "train_absolute_loss": float(np.mean(absolute_losses)),
            "train_response_loss": float(np.mean(response_losses)),
            "train_pair_gain": float(np.mean(train_gains)),
            "val_flux_relative_l2_pct": validation["mean_flux_relative_l2_pct"],
            "val_pair_relative_l2_pct": validation["pair_relative_l2_pct"],
            "val_pair_response_gain": validation["pair_response_gain"],
            "val_pair_direction_cosine": validation["pair_direction_cosine"],
            "val_additive_profile_rms": validation["additive_profile_rms"],
            "selection_score": score,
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
                f"[seed={seed}] epoch={epoch:03d} val={validation['mean_flux_relative_l2_pct']:.3f}% "
                f"pair={validation['pair_relative_l2_pct']:.2f}% gain={validation['pair_response_gain']:.3f} "
                f"cos={validation['pair_direction_cosine']:.3f} add={validation['additive_profile_rms']:.3f} "
                f"best={best:.3f} elapsed={time.time()-started:.1f}s",
                flush=True,
            )
        if stalled >= int(patience):
            break
    _write_csv(run_dir / "history.csv", history)
    print(f"[seed={seed}] complete best_epoch={best_epoch} selection_score={best:.3f}", flush=True)


def _internal(
    seeds: list[int], cache: dict[str, np.ndarray], per_coil_raw: np.ndarray, device: torch.device
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        model, payload = _restore(RUN_ROOT / f"seed_{seed}/best.pt", device)
        state = v35._state_from_payload(payload, cache, per_coil_raw)
        tensors = v35._tensors(cache, state, device)
        for split_name in ("val", "test"):
            indices = np.flatnonzero(state["splits"] == split_name)
            pairs = v35._make_pairs(indices, cache, state)
            metrics = _split_metrics(_predict(model, indices, tensors, 64), indices, cache, state, pairs)
            rows.append({"seed": seed, "split": split_name, **metrics})
    _write_csv(REPORT_ROOT / "internal_metrics.csv", rows)
    return rows


@torch.no_grad()
def _external_predict(checkpoint: Path, device: torch.device) -> tuple[np.ndarray, list[list[dict[str, float]]]]:
    model, payload = _restore(checkpoint, device)
    state = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    coils, counts, condition, vacuum, layouts, _ = height_v34._raw_inputs(state)
    per_coil = v35._external_per_coil_vacuum(layouts, np.asarray(state["per_coil_vacuum_scale"], dtype=np.float32))
    output = model(
        torch.from_numpy(coils).to(device),
        torch.from_numpy(per_coil).to(device),
        torch.from_numpy(counts).to(device),
        torch.from_numpy(condition).to(device),
        torch.from_numpy(vacuum).to(device),
    )
    _, _, flux = v25._decode_profile(output["profile"].cpu().numpy(), condition, state)
    return flux, layouts


def _save_main_figure(
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    fixed: np.ndarray,
    additive: np.ndarray,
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
    fig.text(0.5, 0.915, "Same 359 labelled cases; height COMSOL is excluded from training, checkpoint selection, and calibration", ha="center", color="#667085", fontsize=10)
    values = np.concatenate([truth.ravel(), dimension.ravel(), fixed.ravel(), additive.ravel()])
    y_limits = (float(values.min()) * 0.94, float(values.max()) * 1.05)
    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        v35._draw_layout(layout_axis, layouts[index])
        layout_axis.set_title(title, fontsize=11.2, weight="bold", pad=3)
        axis = fig.add_subplot(grid[1, index])
        axis.plot(radius, truth[index], color="#111827", linewidth=2.8, label="COMSOL")
        axis.plot(radius, dimension, color="#98A2B3", linewidth=1.7, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, fixed[index], color="#CC79A7", linewidth=1.8, linestyle=":", marker="o", markersize=2.7, markevery=3, label="SDF v29")
        axis.plot(radius, additive[index], color="#2F6BFF", linewidth=2.5, marker="s", markersize=3.0, markevery=3, label="Additive-response SDF v36")
        note = f"relative L2: v29 {error_lookup[(case, 'SDF v29')]:.2f}%  |  v36 {error_lookup[(case, 'SDF v36')]:.2f}%"
        if case != "anchor":
            old = response_lookup[(case, "SDF v29")]
            new = response_lookup[(case, "SDF v36")]
            note += f"\nresponse gain: v29 {float(old['response_norm_ratio_pred_over_comsol']):.2f}  |  v36 {float(new['response_norm_ratio_pred_over_comsol']):.2f}  (ideal 1.00)"
        axis.text(0.025, 0.035, note, transform=axis.transAxes, fontsize=8.4, color="#344054", bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": "#D0D5DD", "alpha": 0.95})
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        axis.set_ylim(*y_limits)
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = fig.axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=False, fontsize=9.2)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"00_bohm_flux_height_additive_v36_comparison.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_metric_figure(errors: list[dict[str, Any]], response: list[dict[str, Any]]) -> None:
    colors = {"Dimension-UNO": "#98A2B3", "SDF v29": "#CC79A7", "SDF v36": "#2F6BFF"}
    hatches = {"Dimension-UNO": "//", "SDF v29": "..", "SDF v36": ""}
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.8))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.78, bottom=0.20, wspace=0.28)
    fig.suptitle("External height-gradient evaluation metrics", fontsize=16.5, weight="bold", y=0.96)
    fig.text(0.5, 0.895, "Height COMSOL is excluded from training and calibration; ideal response gain and direction are 1", ha="center", color="#667085", fontsize=9.5)
    x = np.arange(3)
    width = 0.24
    for model_index, model in enumerate(("Dimension-UNO", "SDF v29", "SDF v36")):
        values = [next(float(row["relative_l2_error_pct"]) for row in errors if row["case"] == case and row["model"] == model) for case in CASES]
        bars = axes[0].bar(x + (model_index - 1) * width, values, width, color=colors[model], edgecolor="#475467", linewidth=0.7, hatch=hatches[model], label=model)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=7.7, padding=2)
    axes[0].set_xticks(x, ("anchor", "mild", "strong"))
    axes[0].set_ylabel("relative L2 error (%)")
    axes[0].set_title("Absolute profile error", weight="bold")
    axes[0].set_ylim(0.0, max(float(row["relative_l2_error_pct"]) for row in errors) * 1.25)
    x2 = np.arange(2)
    for model_index, model in enumerate(("SDF v29", "SDF v36")):
        gains = [next(float(row["response_norm_ratio_pred_over_comsol"]) for row in response if row["case"] == case and row["model"] == model) for case in CASES[1:]]
        bars = axes[1].bar(x2 + (model_index - 0.5) * 0.34, gains, 0.34, color=colors[model], edgecolor="#475467", linewidth=0.7, hatch=hatches[model], label=model)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2)
    axes[1].axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
    axes[1].set_xticks(x2, ("mild", "strong"))
    axes[1].set_ylabel("predicted / COMSOL response norm")
    axes[1].set_title("Response magnitude", weight="bold")
    axes[1].set_ylim(0.0, 1.18)
    for model_index, (model, marker) in enumerate((("SDF v29", "o"), ("SDF v36", "s"))):
        cosines = [next(float(row["response_direction_cosine"]) for row in response if row["case"] == case and row["model"] == model) for case in CASES[1:]]
        axes[2].plot(x2, cosines, marker=marker, linewidth=2.0, color=colors[model], label=model)
        for xpos, value in zip(x2, cosines, strict=True):
            offset = 0.006 if model_index == 0 else -0.009
            axes[2].text(xpos, value + offset, f"{value:.3f}", ha="center", fontsize=8.3, color=colors[model])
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
        fig.savefig(REPORT_ROOT / f"01_height_additive_metrics_v36.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_learning_figure(seeds: list[int]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.80, bottom=0.16, wspace=0.25)
    fig.suptitle("Structure-holdout learning diagnostics", fontsize=16, weight="bold", y=0.96)
    fig.text(0.5, 0.89, "The v29 backbone is frozen; only the shared per-coil additive response branch is trained", ha="center", color="#667085", fontsize=9.5)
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
        fig.savefig(REPORT_ROOT / f"02_internal_learning_v36.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def _save_seed_stability_figure(
    truth: np.ndarray,
    seeds: list[int],
    fixed_per_seed: np.ndarray,
    query_per_seed: np.ndarray,
    additive_per_seed: np.ndarray,
) -> list[dict[str, Any]]:
    models = ("SDF v29", "Query-aware v35", "Additive v36")
    arrays = (fixed_per_seed, query_per_seed, additive_per_seed)
    seed_colors = {411: "#2F6BFF", 823: "#D55E00", 1237: "#6B7F2A"}
    rows: list[dict[str, Any]] = []
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.79, bottom=0.20, wspace=0.16)
    fig.suptitle("Response-gain stability across training seeds", fontsize=16, weight="bold", y=0.96)
    fig.text(0.5, 0.89, "Paired seed comparison; ideal predicted / COMSOL response norm = 1", ha="center", color="#667085", fontsize=9.5)
    x = np.arange(len(models))
    for axis, case_index, title in zip(axes, (1, 2), ("Mild height gradient", "Stronger height gradient"), strict=True):
        truth_delta = truth[case_index] - truth[0]
        truth_norm = float(np.linalg.norm(truth_delta))
        ensemble_values: list[float] = []
        for seed_index, seed in enumerate(seeds):
            gains: list[float] = []
            for model, values in zip(models, arrays, strict=True):
                prediction = values[seed_index]
                delta = prediction[case_index] - prediction[0]
                norm = float(np.linalg.norm(delta))
                gain = norm / max(truth_norm, 1.0e-30)
                cosine = float(np.dot(delta, truth_delta) / max(norm * truth_norm, 1.0e-30))
                gains.append(gain)
                rows.append({"case": CASES[case_index], "seed": seed, "model": model, "response_gain": gain, "direction_cosine": cosine})
            axis.plot(x, gains, color=seed_colors[seed], marker="o", linewidth=1.5, markersize=5, label=f"seed {seed}")
        for model, values in zip(models, arrays, strict=True):
            ensemble = np.mean(values, axis=0)
            delta = ensemble[case_index] - ensemble[0]
            ensemble_values.append(float(np.linalg.norm(delta)) / max(truth_norm, 1.0e-30))
        axis.scatter(x, ensemble_values, marker="D", s=55, facecolor="white", edgecolor="#111827", linewidth=1.4, zorder=5, label="3-seed ensemble")
        axis.axhline(1.0, color="#111827", linestyle="--", linewidth=1.2)
        axis.set_xticks(x, models, rotation=8)
        axis.set_title(title, weight="bold")
        axis.set_ylim(0.25, 1.05)
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("predicted / COMSOL response norm")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4, frameon=False, fontsize=8.7)
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        fig.savefig(REPORT_ROOT / f"03_seed_response_stability_v36.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)
    return rows


def _external(seeds: list[int], device: torch.device) -> None:
    with np.load(HEIGHT_TRUTH, allow_pickle=False) as stored:
        radius = np.asarray(stored["radial_centers"], dtype=np.float64)
        truth = np.asarray(stored["comsol"], dtype=np.float64)
        dimension = np.asarray(stored["dimension"], dtype=np.float64)
        fixed = np.asarray(stored["local_field_v29"], dtype=np.float64)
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
    additive = np.mean(np.asarray(per_seed), axis=0)
    models = {
        "Dimension-UNO": np.repeat(dimension[None], len(CASES), axis=0),
        "SDF v29": fixed,
        "SDF v36": additive,
    }
    errors = [
        {"case": case, "model": model, "relative_l2_error_pct": v35._relative_l2(values[index], truth[index])}
        for index, case in enumerate(CASES)
        for model, values in models.items()
    ]
    response = v35._response_metrics(fixed, truth, "SDF v29") + v35._response_metrics(additive, truth, "SDF v36")
    seed_rows = [
        {"seed": seed, "case": case, "relative_l2_error_pct": v35._relative_l2(values[index], truth[index])}
        for seed, values in zip(seeds, per_seed, strict=True)
        for index, case in enumerate(CASES)
    ]
    with np.load(ROOT / "reports/icp_conference_materials/uno_local_field_height_gradient_levels_v34/surrogate_predictions.npz", allow_pickle=False) as stored:
        fixed_per_seed = np.asarray(stored["per_seed"], dtype=np.float64)
    with np.load(ROOT / "reports/icp_conference_materials/uno_local_field_response_v35/comparison_arrays.npz", allow_pickle=False) as stored:
        query_per_seed = np.asarray(stored["v35_per_seed"], dtype=np.float64)
    stability_rows = _save_seed_stability_figure(
        truth,
        seeds,
        fixed_per_seed,
        query_per_seed,
        np.asarray(per_seed, dtype=np.float64),
    )
    _write_csv(REPORT_ROOT / "external_profile_errors.csv", errors)
    _write_csv(REPORT_ROOT / "external_response_metrics.csv", response)
    _write_csv(REPORT_ROOT / "external_seed_metrics.csv", seed_rows)
    _write_csv(REPORT_ROOT / "external_seed_response_stability.csv", stability_rows)
    np.savez_compressed(
        REPORT_ROOT / "comparison_arrays.npz",
        radial_centers=radius,
        comsol=truth,
        dimension=dimension,
        local_field_v29=fixed,
        additive_response_v36=additive,
        v36_per_seed=np.asarray(per_seed),
        case_names=np.asarray(CASES),
    )
    assert layouts is not None
    _save_main_figure(radius, truth, dimension, fixed, additive, layouts, errors, response)
    _save_metric_figure(errors, response)
    _save_learning_figure(seeds)
    internal_rows = list(csv.DictReader((REPORT_ROOT / "internal_metrics.csv").open("r", encoding="utf-8")))
    summary = {
        "schema": "icp_additive_response_operator_v36_evaluation",
        "data": {
            "labelled_training_cases": 359,
            "new_comsol_teacher_cases": 0,
            "external_height_cases_used_for_gradient_updates": False,
            "external_height_cases_used_for_checkpoint_or_seed_selection": False,
            "external_height_cases_used_for_calibration_or_postprocessing": False,
            "external_height_cases_inspected_during_architecture_iteration": True,
            "all_training_structures_have_common_within_structure_coil_height": True,
        },
        "architecture": {
            "fixed_v29_global_backbone": True,
            "shared_per_coil_sdf_and_vacuum_response_operator": True,
            "permutation_invariant_additive_output": True,
            "paired_structural_response_loss": True,
            "physics_residual_loss": False,
        },
        "internal": internal_rows,
        "external_profile_errors": errors,
        "external_response": response,
        "external_seed_metrics": seed_rows,
        "external_seed_response_stability": stability_rows,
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
    per_coil_raw = v35._build_per_coil_vacuum_cache(cache)
    state = v35._prepare_state(cache, per_coil_raw)
    if args.stage == "smoke":
        _train_seed(seeds[0], cache, state, 3, 3, min(8, args.batch_size), min(3, args.pair_batch_size), args.learning_rate, device)
        _internal([seeds[0]], cache, per_coil_raw, device)
        return
    if args.stage in ("train", "all"):
        for seed in seeds:
            _train_seed(seed, cache, state, args.epochs, args.patience, args.batch_size, args.pair_batch_size, args.learning_rate, device)
    if args.stage in ("internal", "all"):
        _internal(seeds, cache, per_coil_raw, device)
    if args.stage in ("external", "all"):
        _external(seeds, device)


if __name__ == "__main__":
    main()
