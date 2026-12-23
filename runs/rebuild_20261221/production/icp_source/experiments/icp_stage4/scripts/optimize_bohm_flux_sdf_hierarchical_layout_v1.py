"""Hierarchical SDF optimization with coil-count-specific spacing modes.

Stage 1 searches the common regular-layout variables. Stage 2 unlocks only the
non-redundant unequal-gap modes required by each coil count. The physical
objective remains the feasible minimum of the true maximum wafer Bohm-flux
deviation; L-BFGS is used only to polish the best CMA-ES candidates.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from cmaes import CMA


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import (
    BohmMetrics,
)
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_500trials_v4 import (
    _coil_heights,
    _sdf_variable_height,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (
    DEFAULT_RUNS,
    RepresentationSurrogate,
    _fixed_seed_rows,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import (
    Bounds,
    _load_structure_cases,
    _write_csv,
)


SETTINGS = {
    2: {"population": 32, "stage1_generations": 30, "stage2_generations": 0, "restarts": 3, "polish": 8},
    3: {"population": 32, "stage1_generations": 18, "stage2_generations": 35, "restarts": 3, "polish": 8},
    4: {"population": 40, "stage1_generations": 20, "stage2_generations": 40, "restarts": 4, "polish": 8},
    5: {"population": 48, "stage1_generations": 25, "stage2_generations": 50, "restarts": 5, "polish": 8},
    6: {"population": 56, "stage1_generations": 25, "stage2_generations": 60, "restarts": 6, "polish": 8},
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path,
        default=Path("runs/icp_stage4_bohm_flux_sdf_hierarchical_layout_v1"),
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUNS["union_sdf"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[411, 823, 1237])
    parser.add_argument("--coil-counts", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    parser.add_argument("--density-threshold", type=float, default=1.0e17)
    parser.add_argument("--threshold-penalty", type=float, default=20.0)
    parser.add_argument("--trust-fraction", type=float, default=0.25)
    parser.add_argument(
        "--center-parameterization",
        choices=("spacing_modes", "direct_ordered"),
        default="spacing_modes",
    )
    parser.add_argument(
        "--max-height-offset",
        type=float,
        default=0.0,
        help=(
            "Maximum constant-slope height excursion. The default keeps all coils at "
            "the common height represented by the current training data; use a positive "
            "value only with a model trained on variable-height layouts."
        ),
    )
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=32)
    parser.add_argument(
        "--radial-binning",
        choices=("equal_area", "uniform_radius"),
        default="equal_area",
    )
    parser.add_argument("--radial-min", type=float, default=None)
    parser.add_argument("--radial-max", type=float, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _mode_basis(gap_count: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Orthonormal zero-sum basis for gap logits."""
    if gap_count <= 1:
        return torch.empty((gap_count, 0), device=device, dtype=dtype)
    raw = torch.zeros((gap_count, gap_count - 1), device=device, dtype=dtype)
    for index in range(gap_count - 1):
        raw[index, index] = 1.0
        raw[-1, index] = -1.0
    return torch.linalg.qr(raw, mode="reduced").Q


def _logit(value: float) -> float:
    clipped = float(np.clip(value, 1.0e-4, 1.0 - 1.0e-4))
    return float(np.log(clipped / (1.0 - clipped)))


def _decode_design(
    x: torch.Tensor, *, count: int, bounds: Bounds, trust_fraction: float
) -> dict[str, torch.Tensor]:
    """Decode common size/process variables plus a feasible centre and span."""
    u = torch.sigmoid(x[:, :6])
    ll = bounds.llcoil[0] + u[:, 0] * (bounds.llcoil[1] - bounds.llcoil[0])
    lower_center = bounds.rrc[0] + 0.5 * ll
    upper_center = bounds.rrce[1] - 0.5 * ll
    minimum_gap = (1.0 + bounds.min_gap_fraction) * ll
    manufacturable_minimum = float(count - 1) * minimum_gap
    regular_minimum = float(count - 1) / float(count) * (bounds.rrce[0] - bounds.rrc[1])
    regular_maximum = float(count - 1) / float(count) * (bounds.rrce[1] - bounds.rrc[0])
    alpha = float(trust_fraction)
    minimum_span = torch.maximum(
        manufacturable_minimum,
        (1.0 - alpha) * torch.full_like(ll, regular_minimum) + alpha * manufacturable_minimum,
    )
    chamber_maximum = upper_center - lower_center
    maximum_span = torch.minimum(
        chamber_maximum,
        (1.0 - alpha) * torch.full_like(ll, regular_maximum) + alpha * chamber_maximum,
    )
    maximum_span = torch.maximum(maximum_span, minimum_span + 1.0e-5)
    center_span = minimum_span + u[:, 2] * (maximum_span - minimum_span)
    regular_fraction = float(count - 1) / float(count)
    first_training_min = bounds.rrc[0] + 0.5 * ll
    first_training_max = bounds.rrc[1] + 0.5 * ll
    last_training_min = bounds.rrc[0] + regular_fraction * (bounds.rrce[0] - bounds.rrc[0]) + 0.5 * ll
    last_training_max = bounds.rrc[1] + regular_fraction * (bounds.rrce[1] - bounds.rrc[1]) + 0.5 * ll
    first_min = torch.maximum(first_training_min, last_training_min - center_span)
    first_max = torch.minimum(first_training_max, last_training_max - center_span)
    first_max = torch.maximum(first_max, first_min + 1.0e-6)
    first_center = first_min + u[:, 1] * (first_max - first_min)
    layout_midpoint = first_center + 0.5 * center_span
    zzc = bounds.zzc[0] + u[:, 3] * (bounds.zzc[1] - bounds.zzc[0])
    pp = bounds.pp[0] + u[:, 4] * (bounds.pp[1] - bounds.pp[0])
    pp0 = bounds.pp0[0] + u[:, 5] * (bounds.pp0[1] - bounds.pp0[0])
    return {
        "llcoil": ll,
        "rrc": layout_midpoint - 0.5 * center_span - 0.5 * ll,
        "rrce": layout_midpoint + 0.5 * center_span + 0.5 * ll,
        "zzc": zzc,
        "pp": pp,
        "pp0": pp0,
        "layout_midpoint": layout_midpoint,
        "center_span": center_span,
    }


def _encode_design(
    row: dict[str, Any], *, count: int, bounds: Bounds, trust_fraction: float,
    centers: np.ndarray | None = None,
) -> np.ndarray:
    ll = float(row["llcoil"])
    if centers is None:
        pitch = (float(row["rrce"]) - float(row["rrc"])) / float(count)
        centers = np.asarray(
            [float(row["rrc"]) + index * pitch + 0.5 * ll for index in range(count)], dtype=float
        )
    center_span = float(centers[-1] - centers[0])
    layout_midpoint = 0.5 * float(centers[0] + centers[-1])
    lower_center = bounds.rrc[0] + 0.5 * ll
    upper_center = bounds.rrce[1] - 0.5 * ll
    manufacturable_minimum = float(count - 1) * (1.0 + bounds.min_gap_fraction) * ll
    regular_minimum = float(count - 1) / float(count) * (bounds.rrce[0] - bounds.rrc[1])
    regular_maximum = float(count - 1) / float(count) * (bounds.rrce[1] - bounds.rrc[0])
    alpha = float(trust_fraction)
    minimum_span = max(manufacturable_minimum, (1.0 - alpha) * regular_minimum + alpha * manufacturable_minimum)
    chamber_maximum = upper_center - lower_center
    maximum_span = min(chamber_maximum, (1.0 - alpha) * regular_maximum + alpha * chamber_maximum)
    maximum_span = max(maximum_span, minimum_span + 1.0e-5)
    span_u = (center_span - minimum_span) / max(maximum_span - minimum_span, 1.0e-9)
    regular_fraction = float(count - 1) / float(count)
    first_training_min = bounds.rrc[0] + 0.5 * ll
    first_training_max = bounds.rrc[1] + 0.5 * ll
    last_training_min = bounds.rrc[0] + regular_fraction * (bounds.rrce[0] - bounds.rrc[0]) + 0.5 * ll
    last_training_max = bounds.rrc[1] + regular_fraction * (bounds.rrce[1] - bounds.rrc[1]) + 0.5 * ll
    first_min = max(first_training_min, last_training_min - center_span)
    first_max = min(first_training_max, last_training_max - center_span)
    first_max = max(first_max, first_min + 1.0e-6)
    first_u = (float(centers[0]) - first_min) / max(first_max - first_min, 1.0e-9)
    values = (
        (ll - bounds.llcoil[0]) / (bounds.llcoil[1] - bounds.llcoil[0]),
        first_u,
        span_u,
        (float(row["zzc"]) - bounds.zzc[0]) / (bounds.zzc[1] - bounds.zzc[0]),
        (float(row["pp"]) - bounds.pp[0]) / (bounds.pp[1] - bounds.pp[0]),
        (float(row["pp0"]) - bounds.pp0[0]) / (bounds.pp0[1] - bounds.pp0[0]),
    )
    return np.asarray([_logit(value) for value in values], dtype=np.float32)


def _centers(
    decoded: dict[str, torch.Tensor], modes: torch.Tensor, *, count: int, bounds: Bounds
) -> torch.Tensor:
    first = decoded["layout_midpoint"] - 0.5 * decoded["center_span"]
    gap_count = count - 1
    minimum_gap = (1.0 + bounds.min_gap_fraction) * decoded["llcoil"]
    slack = torch.clamp(decoded["center_span"] - float(gap_count) * minimum_gap, min=0.0)
    if gap_count == 1:
        weights = torch.ones((first.shape[0], 1), device=first.device, dtype=first.dtype)
    else:
        basis = _mode_basis(gap_count, device=first.device, dtype=first.dtype)
        weights = torch.softmax(modes @ basis.T, dim=1)
    gaps = minimum_gap[:, None] + slack[:, None] * weights
    result = [first]
    for index in range(gap_count):
        result.append(result[-1] + gaps[:, index])
    return torch.stack(result, dim=1)


def _decode_direct_ordered(
    x: torch.Tensor, *, count: int, bounds: Bounds
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Decode independent ordered coil centres over the full feasible chamber.

    The N unconstrained centre coordinates allocate the available radial slack
    among the left margin, N-1 extra gaps, and right margin. This spans every
    ordered layout satisfying the common-size and minimum-gap constraints.
    """

    u = torch.sigmoid(x[:, :6])
    ll = bounds.llcoil[0] + u[:, 0] * (bounds.llcoil[1] - bounds.llcoil[0])
    zzc = bounds.zzc[0] + u[:, 3] * (bounds.zzc[1] - bounds.zzc[0])
    pp = bounds.pp[0] + u[:, 4] * (bounds.pp[1] - bounds.pp[0])
    pp0 = bounds.pp0[0] + u[:, 5] * (bounds.pp0[1] - bounds.pp0[0])
    position_logits = torch.cat([x[:, 1:3], x[:, 7 : 7 + max(0, count - 2)]], dim=1)
    basis = _mode_basis(count + 1, device=x.device, dtype=x.dtype)
    shares = torch.softmax(position_logits @ basis.T, dim=1)
    lower = torch.full_like(ll, bounds.rrc[0]) + 0.5 * ll
    upper = torch.full_like(ll, bounds.rrce[1]) - 0.5 * ll
    minimum_gap = (1.0 + bounds.min_gap_fraction) * ll
    slack = torch.clamp(upper - lower - float(count - 1) * minimum_gap, min=1.0e-6)
    allocations = slack[:, None] * shares
    result = [lower + allocations[:, 0]]
    for index in range(count - 1):
        result.append(result[-1] + minimum_gap + allocations[:, index + 1])
    centers = torch.stack(result, dim=1)
    decoded = {
        "llcoil": ll,
        "rrc": centers[:, 0] - 0.5 * ll,
        "rrce": centers[:, -1] + 0.5 * ll,
        "zzc": zzc,
        "pp": pp,
        "pp0": pp0,
        "layout_midpoint": 0.5 * (centers[:, 0] + centers[:, -1]),
        "center_span": centers[:, -1] - centers[:, 0],
    }
    return decoded, centers


def _encode_direct_ordered(
    row: dict[str, Any], *, count: int, bounds: Bounds, slope: float
) -> np.ndarray:
    """Encode a feasible physical layout into direct ordered-centre logits."""

    ll = float(row["llcoil"])
    if all(f"r_center_{index + 1:02d}" in row for index in range(count)):
        centers = np.asarray(
            [float(row[f"r_center_{index + 1:02d}"]) for index in range(count)], dtype=float
        )
    else:
        pitch = (float(row["rrce"]) - float(row["rrc"])) / float(count)
        centers = np.asarray(
            [float(row["rrc"]) + index * pitch + 0.5 * ll for index in range(count)], dtype=float
        )
    lower = bounds.rrc[0] + 0.5 * ll
    upper = bounds.rrce[1] - 0.5 * ll
    minimum_gap = (1.0 + bounds.min_gap_fraction) * ll
    allocations = np.concatenate(
        ([centers[0] - lower], np.diff(centers) - minimum_gap, [upper - centers[-1]])
    )
    allocations = np.clip(allocations, 1.0e-6, None)
    shares = allocations / np.sum(allocations)
    basis = _mode_basis(count + 1, device=torch.device("cpu"), dtype=torch.float64).numpy()
    position_logits = basis.T @ np.log(shares)
    common = np.asarray(
        [
            _logit((ll - bounds.llcoil[0]) / (bounds.llcoil[1] - bounds.llcoil[0])),
            position_logits[0],
            position_logits[1],
            _logit((float(row["zzc"]) - bounds.zzc[0]) / (bounds.zzc[1] - bounds.zzc[0])),
            _logit((float(row["pp"]) - bounds.pp[0]) / (bounds.pp[1] - bounds.pp[0])),
            _logit((float(row["pp0"]) - bounds.pp0[0]) / (bounds.pp0[1] - bounds.pp0[0])),
            slope,
        ],
        dtype=np.float32,
    )
    return np.concatenate([common, position_logits[2:].astype(np.float32)])


def _split(x: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return x[:, :6], x[:, 6:7], x[:, 7 : 7 + max(0, count - 2)]


def _predict(
    surrogate: RepresentationSurrogate,
    x: torch.Tensor,
    *, count: int,
    args: argparse.Namespace,
    bounds: Bounds,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    base, slope_logits, modes = _split(x, count)
    if modes.shape[1] == 0 and count > 2:
        modes = torch.zeros((x.shape[0], count - 2), device=x.device, dtype=x.dtype)
    if str(getattr(args, "center_parameterization", "spacing_modes")) == "direct_ordered":
        decoded, centers = _decode_direct_ordered(x, count=count, bounds=bounds)
    else:
        decoded = _decode_design(
            base, count=count, bounds=bounds, trust_fraction=float(args.trust_fraction)
        )
        centers = _centers(decoded, modes, count=count, bounds=bounds)
    heights, slope = _coil_heights(
        decoded, centers, slope_logits, max_height_offset=float(args.max_height_offset)
    )
    mask, sdf = _sdf_variable_height(surrogate, decoded, centers, heights)
    source = None
    if surrogate.source_index is not None:
        source = surrogate.source_from_centers(decoded, centers=centers, heights=heights)
    fields, _, _ = surrogate.predict_from_sdf(
        decoded, count=count, mask=mask, sdf=sdf, source=source
    )
    return fields, mask, centers, heights, slope


def _smooth_max(values: dict[str, torch.Tensor], beta: float) -> torch.Tensor:
    flux = values["bin_flux"]
    deviation = torch.abs(flux / torch.clamp(values["mean_flux"][:, None], min=1.0) - 1.0)
    return (torch.logsumexp(float(beta) * deviation, dim=1) - math.log(deviation.shape[1])) / float(beta)


def _loss_rank(values: dict[str, torch.Tensor], args: argparse.Namespace, beta: float = 30.0) -> tuple[torch.Tensor, torch.Tensor]:
    deficit = torch.relu((float(args.density_threshold) - values["mean_density"]) / float(args.density_threshold))
    loss = _smooth_max(values, beta) + float(args.threshold_penalty) * deficit.square()
    rank = torch.where(values["mean_density"] >= float(args.density_threshold), values["max_deviation"], 1000.0 + deficit)
    return loss, rank


def _bounds(count: int, stage: int, *, direct_ordered: bool = False) -> np.ndarray:
    mode_count = max(0, count - 2) if (stage == 2 or direct_ordered) else 0
    result = np.tile(np.asarray([-9.0, 9.0]), (7 + mode_count, 1))
    result[6] = (-5.0, 5.0)
    if mode_count:
        result[7:] = (-5.0, 5.0)
    return result


def _evaluate(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    vectors: list[np.ndarray],
    *, count: int,
    args: argparse.Namespace,
    bounds: Bounds,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for start in range(0, len(vectors), int(args.eval_batch_size)):
        block = np.stack(vectors[start : start + int(args.eval_batch_size)]).astype(np.float32)
        x = torch.from_numpy(block).to(surrogate.device)
        with torch.no_grad():
            fields, _, centers, heights, slope = _predict(surrogate, x, count=count, args=args, bounds=bounds)
            values = metric(fields)
            loss, rank = _loss_rank(values, args)
            if str(getattr(args, "center_parameterization", "spacing_modes")) == "direct_ordered":
                decoded, _ = _decode_direct_ordered(x, count=count, bounds=bounds)
            else:
                decoded = _decode_design(
                    x[:, :6], count=count, bounds=bounds,
                    trust_fraction=float(args.trust_fraction),
                )
        for index in range(x.shape[0]):
            row: dict[str, Any] = {
                "vector": block[index].copy(),
                "loss": float(loss[index].cpu()),
                "rank": float(rank[index].cpu()),
                "bohm_max_deviation": float(values["max_deviation"][index].cpu()),
                "mean_bohm_flux": float(values["mean_flux"][index].cpu()),
                "mean_density": float(values["mean_density"][index].cpu()),
                "density_feasible": bool(values["mean_density"][index].cpu() >= float(args.density_threshold)),
                "spacing_std": float(torch.std(torch.diff(centers[index]), unbiased=False).cpu()) if count > 2 else 0.0,
                "coil_line_slope": float(slope[index].cpu()),
                "height_span": float((torch.max(heights[index]) - torch.min(heights[index])).cpu()),
            }
            for key, value in decoded.items():
                row[key] = float(value[index].cpu())
            for slot in range(6):
                row[f"r_center_{slot + 1:02d}"] = float(centers[index, slot].cpu()) if slot < count else ""
                row[f"z_center_{slot + 1:02d}"] = float(heights[index, slot].cpu()) if slot < count else ""
            for mode_index in range(max(0, count - 2)):
                row[f"spacing_mode_{mode_index + 1:02d}"] = float(x[index, 7 + mode_index].cpu()) if x.shape[1] > 7 + mode_index else 0.0
            output.append(row)
    return output


def _cma_stage(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    means: list[np.ndarray],
    *, count: int,
    stage: int,
    generations: int,
    population: int,
    seed: int,
    args: argparse.Namespace,
    bounds: Bounds,
    sigma: float,
    restart_offset: int = 0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    limits = _bounds(
        count, stage, direct_ordered=str(args.center_parameterization) == "direct_ordered"
    )
    evaluation = 0
    for local_restart, mean in enumerate(means):
        restart = restart_offset + local_restart
        optimizer = CMA(
            mean=np.clip(mean.astype(np.float64), limits[:, 0] + 1e-4, limits[:, 1] - 1e-4),
            sigma=float(sigma), bounds=limits, population_size=int(population),
            seed=int(seed) + 10000 * count + 100 * stage + restart,
        )
        for generation in range(int(generations)):
            vectors = [optimizer.ask() for _ in range(int(population))]
            evaluated = _evaluate(surrogate, metric, vectors, count=count, args=args, bounds=bounds)
            optimizer.tell([(vector, float(row["rank"])) for vector, row in zip(vectors, evaluated)])
            for row in evaluated:
                row.update({
                    "stage": stage, "restart": restart, "generation": generation,
                    "evaluation": evaluation,
                })
                evaluation += 1
                rows.append(row)
    return rows


def _late_improvement(rows: list[dict[str, Any]], generations: int) -> float:
    feasible = [row for row in rows if bool(row["density_feasible"])]
    if not feasible:
        return 0.0
    final = min(float(row["bohm_max_deviation"]) for row in feasible)
    cutoff = max(0, generations - 11)
    earlier = [row for row in feasible if int(row["generation"]) <= cutoff]
    if not earlier:
        return 0.0
    old = min(float(row["bohm_max_deviation"]) for row in earlier)
    return 100.0 * (old - final) / old


def _polish(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    candidate: dict[str, Any],
    *, count: int,
    candidate_id: int,
    args: argparse.Namespace,
    bounds: Bounds,
    smoke: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    x = torch.nn.Parameter(torch.from_numpy(np.asarray(candidate["vector"], dtype=np.float32))[None].to(surrogate.device))
    best_vector = x.detach().clone()
    best_rank = float(candidate["rank"])
    history: list[dict[str, Any]] = []
    closure_count = 0
    for beta in (30.0, 60.0):
        optimizer = torch.optim.LBFGS(
            [x], lr=0.3, max_iter=2 if smoke else 20, history_size=20,
            line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-9,
        )

        def closure() -> torch.Tensor:
            nonlocal best_vector, best_rank, closure_count
            optimizer.zero_grad(set_to_none=True)
            fields, _, _, _, _ = _predict(surrogate, x, count=count, args=args, bounds=bounds)
            values = metric(fields)
            loss, rank = _loss_rank(values, args, beta=beta)
            total = loss.mean() + 1e-4 * torch.relu(torch.abs(x) - 9.0).square().mean()
            total.backward()
            rank_value = float(rank[0].detach().cpu())
            if rank_value < best_rank:
                best_rank = rank_value
                best_vector = x.detach().clone()
            history.append({
                "candidate_id": candidate_id, "beta": beta, "closure": closure_count,
                "rank": rank_value, "loss": float(loss[0].detach().cpu()),
                "bohm_max_deviation": float(values["max_deviation"][0].detach().cpu()),
                "mean_density": float(values["mean_density"][0].detach().cpu()),
            })
            closure_count += 1
            return total

        optimizer.step(closure)
    polished = _evaluate(
        surrogate, metric, [best_vector[0].cpu().numpy()], count=count, args=args, bounds=bounds
    )[0]
    polished.update({
        "candidate_id": candidate_id,
        "cma_deviation_before_polish": candidate["bohm_max_deviation"],
    })
    # Preserve the CMA candidate if numerical reevaluation or polishing is worse.
    chosen = dict(candidate if float(candidate["rank"]) <= float(polished["rank"]) else polished)
    for key in ("stage", "restart", "generation", "evaluation"):
        chosen.pop(key, None)
    chosen["candidate_id"] = candidate_id
    chosen["cma_deviation_before_polish"] = candidate["bohm_max_deviation"]
    return chosen, history


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key != "vector"}


def _incumbent_vector(
    count: int, bounds: Bounds, max_height_offset: float, trust_fraction: float
) -> np.ndarray | None:
    """Convert the best established feasible design to the stage-1 coordinates."""
    paths = (
        Path("runs/icp_stage4_bohm_flux_sdf_focused_4_5_v1/best_by_coil_count.csv"),
        Path("runs/icp_stage4_bohm_flux_hybrid_cmaes_lbfgs_v1/union_sdf/best_by_coil_count.csv"),
    )
    row: dict[str, str] | None = None
    for path in paths:
        if not path.exists():
            continue
        matches = [item for item in _read_csv(path) if int(float(item["nncoil"])) == count]
        if matches:
            row = matches[0]
            if "llcoil" not in row and "seed" in row:
                detail = path.parent / f"coil_{count}" / f"seed_{int(float(row['seed']))}" / "final_candidates.csv"
                if detail.exists():
                    candidates = _read_csv(detail)
                    row = min(candidates, key=lambda item: float(item["rank"]))
            break
    if row is None:
        return None
    centers = np.asarray([float(row[f"r_center_{index + 1:02d}"]) for index in range(count)])
    base = _encode_design(
        row, count=count, bounds=bounds, trust_fraction=trust_fraction, centers=centers
    )
    scale = max(float(np.max(np.abs(centers - np.mean(centers)))), 1.0e-6)
    ll = float(row["llcoil"])
    reference = 14.0 + float(row["zzc"]) + 0.5 * ll
    lower = 14.0 + 0.5 * ll
    upper = 22.0 - 0.5 * ll
    cap = max(min(reference - lower, upper - reference, float(max_height_offset)), 1.0e-6)
    amplitude = float(row["coil_line_slope"]) * scale
    slope_logit = 0.0 if cap <= 0.0 else np.arctanh(np.clip(amplitude / cap, -0.999, 0.999))
    return np.concatenate([base, np.asarray([slope_logit], dtype=np.float32)])


def _save_best_profile(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    best: dict[str, Any],
    *, count: int,
    args: argparse.Namespace,
    bounds: Bounds,
    out_dir: Path,
) -> None:
    x = torch.from_numpy(np.asarray(best["vector"], dtype=np.float32))[None].to(surrogate.device)
    with torch.no_grad():
        fields, mask, centers, heights, _ = _predict(surrogate, x, count=count, args=args, bounds=bounds)
        values = metric(fields)
    profile = values["bin_flux"][0].cpu().numpy()
    normalized = profile / float(values["mean_flux"][0].cpu())
    radii = metric.radial_centers
    _write_csv(out_dir / "best_profile.csv", [
        {"radius": float(radii[i]), "bohm_flux": float(profile[i]), "normalized_bohm_flux": float(normalized[i])}
        for i in range(len(profile))
    ])
    np.save(out_dir / "best_vector.npy", np.asarray(best["vector"], dtype=np.float32))
    extent = [float(surrogate.r_np.min()), float(surrogate.r_np.max()), float(surrogate.z_np.min()), float(surrogate.z_np.max())]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
    axes[0].plot(radii, normalized, linewidth=2.2)
    axes[0].axhline(1.0, color="black", linestyle="--")
    axes[0].set(title=f"{count} coils: Dmax={float(best['bohm_max_deviation']):.4f}", xlabel="radius r", ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$")
    axes[1].imshow(mask[0].cpu(), origin="lower", extent=extent, aspect="auto", cmap="Greys")
    axes[1].plot(centers[0].cpu(), heights[0].cpu(), "o-", color="tab:red")
    axes[1].set(title="Optimized coil layout", xlabel="r", ylabel="z")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.savefig(out_dir / "best_profile_and_layout.png", dpi=190)
    plt.close(fig)


def _run_one(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    structures: dict[int, list[dict[str, Any]]],
    *, count: int,
    seed: int,
    args: argparse.Namespace,
    bounds: Bounds,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    setting = dict(SETTINGS[count])
    direct_ordered = str(args.center_parameterization) == "direct_ordered"
    if args.smoke:
        setting.update({"population": 6, "stage1_generations": 2, "stage2_generations": 2 if count > 2 else 0, "restarts": 1, "polish": 1})
    source_rows, _ = _fixed_seed_rows(structures[count], process_center=(1753.353515625, 0.017528499476611614))
    indices = np.linspace(0, len(source_rows) - 1, int(setting["restarts"]), dtype=int)
    rng = np.random.default_rng(int(seed) + 1000 * count)
    stage1_means = []
    for restart, source_index in enumerate(indices):
        slope = 0.0 if restart == 0 else float(rng.normal(0.0, 1.0))
        if direct_ordered:
            stage1_means.append(
                _encode_direct_ordered(
                    source_rows[int(source_index)], count=count, bounds=bounds, slope=slope
                )
            )
        else:
            stage1_means.append(np.concatenate([
                _encode_design(
                    source_rows[int(source_index)], count=count, bounds=bounds,
                    trust_fraction=float(args.trust_fraction),
                ), [slope]
            ]))
    stage1_generations = int(setting["stage1_generations"])
    if direct_ordered:
        stage1_generations += int(setting["stage2_generations"])
    stage1 = _cma_stage(
        surrogate, metric, stage1_means, count=count, stage=1,
        generations=stage1_generations, population=int(setting["population"]),
        seed=seed, args=args, bounds=bounds, sigma=1.6,
    )
    incumbent = None if direct_ordered else _incumbent_vector(
        count, bounds, float(args.max_height_offset), float(args.trust_fraction)
    )
    if incumbent is not None:
        incumbent_row = _evaluate(
            surrogate, metric, [incumbent], count=count, args=args, bounds=bounds
        )[0]
        incumbent_row.update({"stage": 1, "restart": -1, "generation": -1, "evaluation": -1})
        stage1.append(incumbent_row)
    search_rows = stage1
    stage2: list[dict[str, Any]] = []
    extra_restart = False
    if direct_ordered:
        # Independent-centre searches can still be improving when the fixed
        # coil-count budget ends, especially for the larger layouts. Continue
        # once from the incumbent instead of comparing under-converged counts.
        late = _late_improvement(stage1, stage1_generations)
        if not args.smoke and late > 0.5:
            best_stage1 = min(stage1, key=lambda row: float(row["rank"]))
            extra = _cma_stage(
                surrogate, metric, [np.asarray(best_stage1["vector"])],
                count=count, stage=1,
                generations=max(20, stage1_generations // 2),
                population=int(setting["population"]), seed=seed + 31,
                args=args, bounds=bounds, sigma=0.7,
                restart_offset=int(setting["restarts"]),
            )
            stage1.extend(extra)
            search_rows = stage1
            extra_restart = True
    elif count > 2:
        top = sorted(stage1, key=lambda row: float(row["rank"]))[: int(setting["restarts"])]
        stage2_means = [np.concatenate([np.asarray(row["vector"]), np.zeros(count - 2)]) for row in top]
        stage2 = _cma_stage(
            surrogate, metric, stage2_means, count=count, stage=2,
            generations=int(setting["stage2_generations"]), population=int(setting["population"]),
            seed=seed + 17, args=args, bounds=bounds, sigma=0.35,
        )
        exact_means = _evaluate(
            surrogate, metric, stage2_means, count=count, args=args, bounds=bounds
        )
        for row in exact_means:
            row.update({"stage": 2, "restart": -1, "generation": -1, "evaluation": -1})
        stage2.extend(exact_means)
        late = _late_improvement(stage2, int(setting["stage2_generations"]))
        if not args.smoke and late > 0.5:
            best_stage2 = min(stage2, key=lambda row: float(row["rank"]))
            extra = _cma_stage(
                surrogate, metric, [np.asarray(best_stage2["vector"])], count=count, stage=2,
                generations=max(20, int(setting["stage2_generations"]) // 2), population=int(setting["population"]),
                seed=seed + 31, args=args, bounds=bounds, sigma=0.7,
                restart_offset=int(setting["restarts"]),
            )
            stage2.extend(extra)
            extra_restart = True
        search_rows = stage2
    ranked = sorted(search_rows, key=lambda row: float(row["rank"]))[: int(setting["polish"])]
    polished: list[dict[str, Any]] = []
    lbfgs_history: list[dict[str, Any]] = []
    for candidate_id, candidate in enumerate(ranked):
        result, history = _polish(
            surrogate, metric, candidate, count=count, candidate_id=candidate_id,
            args=args, bounds=bounds, smoke=bool(args.smoke),
        )
        polished.append(result)
        lbfgs_history.extend(history)
    best = min(polished + ranked, key=lambda row: float(row["rank"]))
    _write_csv(out_dir / "stage1_trials.csv", [_public(row) for row in stage1])
    if stage2:
        _write_csv(out_dir / "stage2_trials.csv", [_public(row) for row in stage2])
    _write_csv(out_dir / "polished_candidates.csv", [_public(row) for row in polished])
    _write_csv(out_dir / "lbfgs_history.csv", lbfgs_history)
    _save_best_profile(surrogate, metric, best, count=count, args=args, bounds=bounds, out_dir=out_dir)
    final_generations = (
        stage1_generations
        if direct_ordered
        else int(setting["stage2_generations"] or setting["stage1_generations"])
    )
    late = _late_improvement(search_rows, final_generations)
    summary = {
        "nncoil": count, "seed": seed,
        "center_parameterization": str(args.center_parameterization),
        "spacing_mode_count": max(0, count - 2),
        "stage1_evaluations": len(stage1), "stage2_evaluations": len(stage2),
        "extra_restart": extra_restart,
        "last_10_generation_improvement_percent": late,
        "best": _public(best),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _plot_total(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    best: list[dict[str, Any]],
    coil_counts: list[int],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for count in coil_counts:
        rows = [row for row in summaries if int(row["nncoil"]) == count]
        axes[0].scatter(
            [count + 0.035 * (i - 1) for i in range(len(rows))],
            [float(row["best"]["bohm_max_deviation"]) for row in rows], label=f"{count} coils",
        )
        chosen = next(row for row in best if int(row["nncoil"]) == count)
        axes[0].scatter([count], [float(chosen["best"]["bohm_max_deviation"])], marker="*", s=170, color="black")
        profile_path = out_dir / f"coil_{count}" / f"seed_{chosen['seed']}" / "best_profile.csv"
        profile = _read_csv(profile_path)
        axes[1].plot(
            [float(row["radius"]) for row in profile],
            [float(row["normalized_bohm_flux"]) for row in profile], linewidth=2, label=f"{count} coils",
        )
    capacity_values = []
    for capacity in coil_counts:
        eligible = [
            row for row in best if int(row["nncoil"]) <= capacity
        ]
        capacity_values.append(
            min(float(row["best"]["bohm_max_deviation"]) for row in eligible)
        )
    axes[0].plot(
        coil_counts,
        capacity_values,
        "k--",
        linewidth=1.8,
        label="nested capacity best",
    )
    axes[0].set(title="Hierarchical SDF optimization", xlabel="coil count", ylabel="maximum local deviation")
    axes[0].set_xticks(coil_counts)
    axes[1].axhline(1.0, color="black", linestyle="--", label="perfectly uniform")
    axes[1].set(title="Best normalized Bohm profiles", xlabel="radius r", ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(out_dir / "hierarchical_optimization_summary.png", dpi=210)
    fig.savefig(out_dir / "hierarchical_optimization_summary.svg")
    plt.close(fig)


def main() -> int:
    args = _args()
    args.coil_counts = sorted(set(int(count) for count in args.coil_counts))
    unsupported = [count for count in args.coil_counts if count not in SETTINGS]
    if unsupported:
        raise ValueError(f"unsupported coil counts: {unsupported}; choose from {sorted(SETTINGS)}")
    if args.smoke:
        args.seeds = args.seeds[:1]
    torch.manual_seed(int(args.seeds[0]))
    np.random.seed(int(args.seeds[0]))
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.run_dir.resolve()
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset_root = Path(config["dataset"]["root"]).resolve()
    structures = _load_structure_cases(dataset_root)
    surrogate = RepresentationSurrogate(
        representation="union_sdf", run_dir=run_dir,
        dataset_root=dataset_root, protocol="structure_holdout", wafer_layers=int(args.wafer_layers),
    )
    metric = BohmMetrics(
        surrogate,
        int(args.radial_bins),
        radial_min=args.radial_min,
        radial_max=args.radial_max,
        radial_binning=str(args.radial_binning),
    )
    bounds = Bounds()
    summaries: list[dict[str, Any]] = []
    for count in args.coil_counts:
        for seed in args.seeds:
            summaries.append(_run_one(
                surrogate, metric, structures, count=count, seed=int(seed), args=args, bounds=bounds,
                out_dir=out_dir / f"coil_{count}" / f"seed_{seed}",
            ))
    best = [
        min((row for row in summaries if int(row["nncoil"]) == count), key=lambda row: float(row["best"]["rank"]))
        for count in args.coil_counts
    ]
    table = [{
        "nncoil": row["nncoil"], "seed": row["seed"],
        "bohm_max_deviation": row["best"]["bohm_max_deviation"],
        "mean_density": row["best"]["mean_density"],
        "spacing_std": row["best"]["spacing_std"],
        "coil_line_slope": row["best"]["coil_line_slope"],
        "height_span": row["best"]["height_span"],
    } for row in best]
    seed_table = [{
        "nncoil": row["nncoil"], "seed": row["seed"],
        "bohm_max_deviation": row["best"]["bohm_max_deviation"],
        "mean_density": row["best"]["mean_density"],
        "spacing_std": row["best"]["spacing_std"],
        "stage1_evaluations": row["stage1_evaluations"],
        "stage2_evaluations": row["stage2_evaluations"],
        "extra_restart": row["extra_restart"],
        "last_10_generation_improvement_percent": row["last_10_generation_improvement_percent"],
    } for row in summaries]
    nested_table = []
    for capacity in args.coil_counts:
        chosen = min(
            (row for row in best if int(row["nncoil"]) <= capacity),
            key=lambda row: float(row["best"]["rank"]),
        )
        nested_table.append({
            "maximum_coil_slots": capacity,
            "active_coil_count": int(chosen["nncoil"]),
            "bohm_max_deviation": chosen["best"]["bohm_max_deviation"],
            "mean_density": chosen["best"]["mean_density"],
            "seed": chosen["seed"],
        })
    validation_candidates = []
    for row in best:
        candidate = row["best"]
        validation_candidates.append({
            "nncoil": row["nncoil"],
            "seed": row["seed"],
            "bohm_max_deviation": candidate["bohm_max_deviation"],
            "mean_density": candidate["mean_density"],
            "llcoil": candidate["llcoil"],
            "zzc": candidate["zzc"],
            "pp": candidate["pp"],
            "pp0": candidate["pp0"],
            "coil_line_slope": candidate["coil_line_slope"],
            "height_span": candidate["height_span"],
            "spacing_std": candidate["spacing_std"],
            **{f"r_center_{i:02d}": candidate.get(f"r_center_{i:02d}", "") for i in range(1, 7)},
            **{f"z_center_{i:02d}": candidate.get(f"z_center_{i:02d}", "") for i in range(1, 7)},
            "icp_validation_status": "pending",
        })
    _write_csv(out_dir / "best_by_coil_count.csv", table)
    _write_csv(out_dir / "seed_summary.csv", seed_table)
    _write_csv(out_dir / "nested_capacity_summary.csv", nested_table)
    _write_csv(out_dir / "icp_validation_candidates.csv", validation_candidates)
    _plot_total(out_dir, summaries, best, args.coil_counts)
    direct_ordered = str(args.center_parameterization) == "direct_ordered"
    parameter_label = "optimized centers" if direct_ordered else "spacing modes"
    search_description = (
        "All selected candidates satisfy the density threshold. Each coil centre is independently "
        "variable subject only to ordering, chamber bounds, and minimum spacing; three independent "
        "seeds expose search variability."
        if direct_ordered
        else "All selected candidates satisfy the density threshold. Coil counts above two can use "
        "genuinely unequal gaps; three independent seeds are retained in the seed summary to expose "
        "search variability."
    )
    lines = [
        "# Coil-count-specific SDF optimization", "",
        f"Center parameterization: `{args.center_parameterization}`. The surrogate receives the rendered union SDF/source fields, not the center coordinates.", "",
        f"The objective is the maximum local wafer Bohm-flux deviation over r={metric.radial_range[0]:g}--{metric.radial_range[1]:g}, subject to mean density >= 1e17 m^-3.", "",
        f"| coils | {parameter_label} | seed | max deviation | mean density |", "|---:|---:|---:|---:|---:|",
    ]
    for row in best:
        lines.append(
            f"| {int(row['nncoil'])} | {int(row['nncoil']) if direct_ordered else int(row['spacing_mode_count'])} | {int(row['seed'])} | "
            f"{float(row['best']['bohm_max_deviation']):.6f} | {float(row['best']['mean_density']):.4e} |"
        )
    lines += [
        "", "## Interpretation", "",
        search_description, "",
        "The maximum-slot result is nested: a design with capacity N may activate any trained topology from 2 through N, so increasing capacity cannot make the reported optimum worse.", "",
        "Results from a different radial interval are not directly comparable because both the profile mean and maximum deviation are recomputed on the requested interval.", "",
        "These are surrogate candidates, not yet verified physical optima; high-fidelity ICP validation is required before making a physics claim.", "",
        "- [Summary figure](hierarchical_optimization_summary.png)",
        "- [Seed summary](seed_summary.csv)",
        "- [Best by coil count](best_by_coil_count.csv)",
        "- [Nested maximum-slot comparison](nested_capacity_summary.csv)",
        "- [ICP validation candidates](icp_validation_candidates.csv)", "",
        "ICP validation remains pending because no callable high-fidelity solver is present in this repository.",
    ]
    (out_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({
        "settings": SETTINGS,
        "seeds": args.seeds,
        "coil_counts": args.coil_counts,
        "center_parameterization": str(args.center_parameterization),
        "objective_radial_range": list(metric.radial_range),
        "radial_bins": int(args.radial_bins),
        "radial_binning": str(args.radial_binning),
        "best": table,
    }, indent=2), encoding="utf-8")
    print(json.dumps(table, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
