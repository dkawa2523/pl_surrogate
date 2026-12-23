"""Compare dimension and union-SDF surrogates with CMA-ES plus L-BFGS.

The scalar objective is the maximum local deviation of radially binned Bohm
flux in a wafer-near band.  Candidates must satisfy a mean-density threshold.
The dimension model searches its training-compatible regular layout.  The SDF
model additionally searches unequal radial spacing and a bounded constant-slope
coil line, matching the established SDF optimization contract.
"""

from __future__ import annotations

import argparse
import copy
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

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics
from experiments.icp_stage4.scripts.optimize_bohm_flux_representation_v1 import _allocation_logits
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_500trials_v4 import (
    _coil_heights_variable_size,
    _coil_sizes,
    _independent_centers_variable_size,
    _predict as _predict_sdf,
    _sdf_variable_height,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (
    RepresentationSurrogate,
    _fixed_seed_rows,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import (
    Bounds,
    _decode,
    _encode,
    _load_structure_cases,
    _write_csv,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/icp_stage4_bohm_flux_hybrid_cmaes_lbfgs_v1"),
    )
    parser.add_argument("--coil-counts", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument(
        "--dimension-run",
        type=Path,
        required=True,
        help="Trained dimension-model run directory.",
    )
    parser.add_argument(
        "--sdf-run",
        type=Path,
        required=True,
        help="Trained union-SDF-model run directory.",
    )
    parser.add_argument(
        "--representations", nargs="+", choices=["dimension", "union_sdf"],
        default=["dimension", "union_sdf"],
    )
    parser.add_argument("--cma-restarts", type=int, default=3)
    parser.add_argument("--cma-generations", type=int, default=25)
    parser.add_argument("--population-size", type=int, default=32)
    parser.add_argument("--cma-sigma", type=float, default=1.6)
    parser.add_argument(
        "--search-strategy",
        choices=("legacy", "sobol_bipop"),
        default="legacy",
        help="Generic global search: Sobol screening followed by a BIPOP-style CMA restart schedule.",
    )
    parser.add_argument(
        "--sobol-candidates",
        type=int,
        default=0,
        help="Number of normalized low-discrepancy candidates screened before CMA (0 disables screening).",
    )
    parser.add_argument(
        "--sobol-per-dimension",
        type=int,
        default=0,
        help="If positive, use at least this many Sobol points per design dimension.",
    )
    parser.add_argument("--lbfgs-candidates", type=int, default=4)
    parser.add_argument("--lbfgs-steps-per-stage", type=int, default=20)
    parser.add_argument("--lbfgs-lr", type=float, default=0.3)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--density-threshold", type=float, default=1.0e17)
    parser.add_argument("--threshold-penalty", type=float, default=20.0)
    parser.add_argument("--trust-fraction", type=float, default=0.25)
    parser.add_argument("--max-height-offset", type=float, default=1.5)
    parser.add_argument(
        "--min-edge-gap-size-fraction",
        type=float,
        default=None,
        help="Hard radial edge clearance as a fraction of the larger adjacent coil size.",
    )
    parser.add_argument(
        "--enable-size-slope",
        action="store_true",
        help="Allow one bounded linear coil-size trend in the SDF generator.",
    )
    parser.add_argument(
        "--coil-size-min",
        type=float,
        default=None,
        help=(
            "Override the lower bound of every coil side length. "
            "The default preserves the training-data bound."
        ),
    )
    parser.add_argument("--budget-reference-coils", type=int, default=2)
    parser.add_argument("--population-growth-per-coil", type=int, default=0)
    parser.add_argument("--generation-growth-per-coil", type=int, default=0)
    parser.add_argument("--restart-growth-per-coil", type=int, default=0)
    parser.add_argument("--lbfgs-growth-per-coil", type=int, default=0)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=32)
    parser.add_argument(
        "--radial-binning",
        choices=("equal_area", "uniform_radius"),
        default="equal_area",
    )
    parser.add_argument("--radial-min", type=float, default=None)
    parser.add_argument("--radial-max", type=float, default=None)
    parser.add_argument("--seed", type=int, default=411)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _split_vector(
    x: torch.Tensor,
    representation: str,
    count: int,
    *,
    enable_size_slope: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    base = x[:, :6]
    if representation == "dimension":
        return base, None, None, None
    allocation = x[:, 6 : 6 + count + 1]
    height_index = 6 + count + 1
    height_slope = x[:, height_index : height_index + 1]
    size_slope = x[:, height_index + 1 : height_index + 2] if enable_size_slope else None
    return base, allocation, height_slope, size_slope


def _vector_bounds(
    representation: str, count: int, *, enable_size_slope: bool
) -> np.ndarray:
    size = 6 if representation == "dimension" else 6 + count + 2 + int(enable_size_slope)
    bounds = np.tile(np.asarray([-9.0, 9.0], dtype=np.float64), (size, 1))
    if representation == "union_sdf":
        bounds[6 : 6 + count + 1] = (-8.0, 8.0)
        bounds[6 + count + 1 :] = (-5.0, 5.0)
    return bounds


def _initial_mean(
    row: dict[str, float],
    *,
    representation: str,
    count: int,
    bounds: Bounds,
    restart: int,
    rng: np.random.Generator,
    enable_size_slope: bool,
) -> np.ndarray:
    values = [_encode(row, count=count, bounds=bounds)]
    if representation == "union_sdf":
        allocation = _allocation_logits(row, count, bounds)
        if restart:
            noise = rng.normal(0.0, 1.5 + 0.5 * restart, count + 1).astype(np.float32)
            allocation = allocation + noise - np.mean(noise, dtype=np.float32)
        boundary_patterns = (
            (0.0, 0.0),
            (4.0, 0.0),
            (-4.0, 0.0),
            (0.0, 4.0),
            (0.0, -4.0),
            (4.0, 4.0),
            (-4.0, -4.0),
            (4.0, -4.0),
            (-4.0, 4.0),
        )
        height_start, size_start = boundary_patterns[
            int(restart) % len(boundary_patterns)
        ]
        values += [allocation, np.asarray([height_start], dtype=np.float32)]
        if enable_size_slope:
            values.append(np.asarray([size_start], dtype=np.float32))
    mean = np.concatenate(values).astype(np.float64)
    limits = _vector_bounds(
        representation, count, enable_size_slope=enable_size_slope
    )
    return np.clip(mean, limits[:, 0] + 1.0e-4, limits[:, 1] - 1.0e-4)


def _predict(
    surrogate: RepresentationSurrogate,
    x: torch.Tensor,
    *,
    representation: str,
    count: int,
    args: argparse.Namespace,
    bounds: Bounds,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    base, allocation, height_slope, size_slope = _split_vector(
        x,
        representation,
        count,
        enable_size_slope=bool(args.enable_size_slope),
    )
    decoded = _decode(base, count=count, bounds=bounds)
    if representation == "dimension":
        fields, mask, _ = surrogate.predict(decoded, count=count)
        span = decoded["rrce"] - decoded["rrc"]
        centers = torch.stack(
            [decoded["rrc"] + float(i) * span / float(count) + 0.5 * decoded["llcoil"] for i in range(count)],
            dim=1,
        )
        heights = (14.0 + decoded["zzc"] + 0.5 * decoded["llcoil"])[:, None].expand(-1, count)
        sizes = decoded["llcoil"][:, None].expand(-1, count)
        slope_value = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        return fields, mask, centers, heights, slope_value, sizes
    assert allocation is not None and height_slope is not None
    if size_slope is None:
        fields, mask, centers, heights, slope_value = _predict_sdf(
            surrogate,
            decoded,
            allocation,
            height_slope,
            count=count,
            args=args,
            bounds=bounds,
        )
        sizes = decoded["llcoil"][:, None].expand(-1, count)
        return fields, mask, centers, heights, slope_value, sizes
    sizes, _ = _coil_sizes(
        decoded, size_slope, count=count, bounds=bounds
    )
    centers = _independent_centers_variable_size(
        decoded,
        allocation,
        sizes,
        count=count,
        bounds=bounds,
        edge_gap_size_fraction=args.min_edge_gap_size_fraction,
    )
    heights, slope_value = _coil_heights_variable_size(
        decoded,
        centers,
        sizes,
        height_slope,
        max_height_offset=float(args.max_height_offset),
    )
    mask, sdf = _sdf_variable_height(
        surrogate, decoded, centers, heights, sizes=sizes
    )
    source = None
    if surrogate.source_index is not None:
        source = surrogate.source_from_centers(
            decoded, centers=centers, heights=heights, sizes=sizes
        )
    fields, _, _ = surrogate.predict_from_sdf(
        decoded, count=count, mask=mask, sdf=sdf, source=source
    )
    return fields, mask, centers, heights, slope_value, sizes


def _smooth_max(values: dict[str, torch.Tensor], beta: float) -> torch.Tensor:
    flux = values["bin_flux"]
    mean = values["mean_flux"][:, None]
    deviation = torch.abs(flux / torch.clamp(mean, min=1.0) - 1.0)
    return (torch.logsumexp(float(beta) * deviation, dim=1) - math.log(deviation.shape[1])) / float(beta)


def _loss_rank(values: dict[str, torch.Tensor], args: argparse.Namespace, beta: float) -> tuple[torch.Tensor, torch.Tensor]:
    deficit = torch.relu((float(args.density_threshold) - values["mean_density"]) / float(args.density_threshold))
    loss = _smooth_max(values, beta) + float(args.threshold_penalty) * deficit.square()
    rank = torch.where(
        values["mean_density"] >= float(args.density_threshold),
        values["max_deviation"],
        1000.0 + deficit,
    )
    return loss, rank


def _evaluate_numpy(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    vectors: list[np.ndarray],
    *,
    representation: str,
    count: int,
    args: argparse.Namespace,
    bounds: Bounds,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for start in range(0, len(vectors), int(args.eval_batch_size)):
        block = np.stack(vectors[start : start + int(args.eval_batch_size)]).astype(np.float32)
        x = torch.from_numpy(block).to(surrogate.device)
        with torch.no_grad():
            fields, _, centers, heights, slope, sizes = _predict(
                surrogate, x, representation=representation, count=count, args=args, bounds=bounds
            )
            values = metric(fields)
            loss, rank = _loss_rank(values, args, beta=30.0)
        decoded = _decode(x[:, :6], count=count, bounds=bounds)
        for i in range(x.shape[0]):
            row: dict[str, Any] = {
                "loss": float(loss[i].cpu()),
                "rank": float(rank[i].cpu()),
                "bohm_max_deviation": float(values["max_deviation"][i].cpu()),
                "mean_bohm_flux": float(values["mean_flux"][i].cpu()),
                "mean_density": float(values["mean_density"][i].cpu()),
                "density_feasible": bool(values["mean_density"][i].cpu() >= float(args.density_threshold)),
                "spacing_std": float(torch.std(torch.diff(centers[i]), unbiased=False).cpu()) if count > 2 else 0.0,
                "coil_line_slope": float(slope[i].cpu()),
                "height_span": float((torch.max(heights[i]) - torch.min(heights[i])).cpu()),
                "size_slope": float(
                    0.5 * (sizes[i, -1] - sizes[i, 0]).cpu()
                ),
                "size_span": float(
                    (torch.max(sizes[i]) - torch.min(sizes[i])).cpu()
                ),
                "vector": block[i].copy(),
            }
            for key, value in decoded.items():
                row[key] = float(value[i].cpu())
            for slot in range(6):
                row[f"r_center_{slot + 1:02d}"] = float(centers[i, slot].cpu()) if slot < count else ""
                row[f"z_center_{slot + 1:02d}"] = float(heights[i, slot].cpu()) if slot < count else ""
                row[f"coil_size_{slot + 1:02d}"] = float(sizes[i, slot].cpu()) if slot < count else ""
            output.append(row)
    return output


def _run_cma(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    structures: dict[int, list[dict[str, Any]]],
    *,
    representation: str,
    count: int,
    args: argparse.Namespace,
    bounds: Bounds,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, case_ids = _fixed_seed_rows(structures[count], process_center=(1753.353515625, 0.017528499476611614))
    selected = np.linspace(0, len(rows) - 1, int(args.cma_restarts), dtype=int)
    rng = np.random.default_rng(int(args.seed) + 1000 * count + (0 if representation == "dimension" else 100))
    all_results: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    evaluation = 0
    limits = _vector_bounds(
        representation, count, enable_size_slope=bool(args.enable_size_slope)
    )
    sobol_means: list[np.ndarray] = []
    sobol_count = max(
        int(args.sobol_candidates),
        int(args.sobol_per_dimension) * int(limits.shape[0]),
    )
    if str(args.search_strategy) == "sobol_bipop" and sobol_count > 0:
        dimension = int(limits.shape[0])
        engine = torch.quasirandom.SobolEngine(
            dimension=dimension,
            scramble=True,
            seed=int(args.seed) + 7919 * count + (0 if representation == "dimension" else 1),
        )
        unit = engine.draw(sobol_count).double().cpu().numpy()
        vectors_np = limits[:, 0] + unit * (limits[:, 1] - limits[:, 0])
        screened = _evaluate_numpy(
            surrogate,
            metric,
            list(vectors_np),
            representation=representation,
            count=count,
            args=args,
            bounds=bounds,
        )
        order = np.argsort([float(item["rank"]) for item in screened])
        # Select elites from separated rank quantiles, avoiding a restart set made
        # entirely of near-duplicate points from one basin.
        elite_pool = order[: max(int(args.cma_restarts) * 4, int(args.cma_restarts))]
        picks = np.linspace(0, len(elite_pool) - 1, int(args.cma_restarts), dtype=int)
        sobol_means = [vectors_np[int(elite_pool[int(index)])].copy() for index in picks]
        for index, result in enumerate(screened):
            result.update(
                {
                    "representation": representation,
                    "nncoil": count,
                    "stage": "sobol_screen",
                    "restart_regime": "sobol",
                    "restart_population": sobol_count,
                    "restart_sigma": "",
                    "restart": -1,
                    "seed_case_id": "",
                    "generation": -1,
                    "evaluation": evaluation,
                }
            )
            evaluation += 1
            all_results.append(result)
    for restart, source_index in enumerate(selected):
        if sobol_means:
            mean = sobol_means[restart]
        else:
            mean = _initial_mean(
                rows[int(source_index)],
                representation=representation,
                count=count,
                bounds=bounds,
                restart=restart,
                rng=rng,
                enable_size_slope=bool(args.enable_size_slope),
            )
        if str(args.search_strategy) == "sobol_bipop":
            # Even restarts progressively enlarge the global population; odd
            # restarts use a small population and randomized local scale.
            if restart % 2 == 0:
                population_size = int(args.population_size) * (2 ** (restart // 2))
                sigma = float(args.cma_sigma)
                regime = "large"
            else:
                population_size = max(6, int(round(int(args.population_size) ** 0.5 * 2.0)))
                sigma = float(args.cma_sigma) * float(rng.uniform(0.2, 0.8))
                regime = "small"
        else:
            population_size = int(args.population_size)
            sigma = float(args.cma_sigma)
            regime = "legacy"
        optimizer = CMA(
            mean=mean,
            sigma=sigma,
            bounds=limits,
            population_size=population_size,
            seed=int(args.seed) + 10000 * count + 100 * restart + (0 if representation == "dimension" else 1),
        )
        for generation in range(int(args.cma_generations)):
            vectors = [optimizer.ask() for _ in range(population_size)]
            evaluated = _evaluate_numpy(
                surrogate, metric, vectors, representation=representation, count=count, args=args, bounds=bounds
            )
            optimizer.tell([(vector, float(result["rank"])) for vector, result in zip(vectors, evaluated)])
            for result in evaluated:
                result.update(
                    {
                        "representation": representation,
                        "nncoil": count,
                        "stage": "cmaes",
                        "restart_regime": regime,
                        "restart_population": population_size,
                        "restart_sigma": sigma,
                        "restart": restart,
                        "seed_case_id": case_ids[int(source_index)],
                        "generation": generation,
                        "evaluation": evaluation,
                    }
                )
                evaluation += 1
                all_results.append(result)
            best = min(evaluated, key=lambda item: float(item["rank"]))
            history.append(
                {
                    "representation": representation,
                    "nncoil": count,
                    "restart": restart,
                    "restart_regime": regime,
                    "population_size": population_size,
                    "sigma": sigma,
                    "generation": generation,
                    "evaluations": evaluation,
                    "best_generation_rank": best["rank"],
                    "best_generation_deviation": best["bohm_max_deviation"],
                    "best_generation_density": best["mean_density"],
                    "best_so_far_rank": min(float(item["rank"]) for item in all_results),
                }
            )
    return all_results, history


def _polish_lbfgs(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    candidate: dict[str, Any],
    *,
    representation: str,
    count: int,
    candidate_id: int,
    args: argparse.Namespace,
    bounds: Bounds,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    x = torch.nn.Parameter(torch.from_numpy(np.asarray(candidate["vector"], dtype=np.float32))[None].to(surrogate.device))
    best_vector = x.detach().clone()
    best_rank = float(candidate["rank"])
    history: list[dict[str, Any]] = []
    closure_index = 0
    for stage, beta in enumerate((30.0, 60.0)):
        optimizer = torch.optim.LBFGS(
            [x],
            lr=float(args.lbfgs_lr),
            max_iter=int(args.lbfgs_steps_per_stage),
            history_size=20,
            line_search_fn="strong_wolfe",
            tolerance_grad=1.0e-7,
            tolerance_change=1.0e-9,
        )

        def closure() -> torch.Tensor:
            nonlocal best_rank, best_vector, closure_index
            optimizer.zero_grad(set_to_none=True)
            fields, _, _, _, _, _ = _predict(
                surrogate, x, representation=representation, count=count, args=args, bounds=bounds
            )
            values = metric(fields)
            loss, rank = _loss_rank(values, args, beta=beta)
            bound_guard = 1.0e-4 * torch.relu(torch.abs(x) - 9.0).square().mean()
            total = loss.mean() + bound_guard
            total.backward()
            rank_value = float(rank[0].detach().cpu())
            if rank_value < best_rank:
                best_rank = rank_value
                best_vector = x.detach().clone()
            history.append(
                {
                    "representation": representation,
                    "nncoil": count,
                    "candidate_id": candidate_id,
                    "stage": f"lbfgs_beta_{int(beta)}",
                    "closure_evaluation": closure_index,
                    "loss": float(loss[0].detach().cpu()),
                    "rank": rank_value,
                    "bohm_max_deviation": float(values["max_deviation"][0].detach().cpu()),
                    "mean_density": float(values["mean_density"][0].detach().cpu()),
                    "density_feasible": bool(values["mean_density"][0].detach().cpu() >= float(args.density_threshold)),
                }
            )
            closure_index += 1
            return total

        optimizer.step(closure)
    final = _evaluate_numpy(
        surrogate,
        metric,
        [best_vector[0].cpu().numpy()],
        representation=representation,
        count=count,
        args=args,
        bounds=bounds,
    )[0]
    final.update(
        {
            "representation": representation,
            "nncoil": count,
            "candidate_id": candidate_id,
            "cma_rank_before_polish": candidate["rank"],
            "cma_deviation_before_polish": candidate["bohm_max_deviation"],
        }
    )
    return final, history


def _public(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key != "vector"}


def _plot_representation(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    best: dict[str, Any],
    *,
    representation: str,
    args: argparse.Namespace,
    bounds: Bounds,
    out_dir: Path,
) -> None:
    count = int(best["nncoil"])
    x = torch.from_numpy(np.asarray(best["vector"], dtype=np.float32))[None].to(surrogate.device)
    with torch.no_grad():
        fields, mask, centers, heights, _, sizes = _predict(
            surrogate, x, representation=representation, count=count, args=args, bounds=bounds
        )
        values = metric(fields)
    extent = [float(surrogate.r_np.min()), float(surrogate.r_np.max()), float(surrogate.z_np.min()), float(surrogate.z_np.max())]
    bohm = np.where(surrogate.plasma_np, values["bohm_field"][0].cpu().numpy(), np.nan)
    profile = values["bin_flux"][0].cpu().numpy()
    profile_normalized = profile / float(values["mean_flux"][0].cpu())
    radial_centers = metric.radial_centers
    _write_csv(
        out_dir / "best_wafer_bohm_profile.csv",
        [
            {
                "representation": representation,
                "radial_bin": index,
                "radius": float(radial_centers[index]),
                "bohm_flux": float(profile[index]),
                "normalized_bohm_flux": float(profile_normalized[index]),
            }
            for index in range(len(profile))
        ],
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    image = axes[0].imshow(bohm, origin="lower", extent=extent, aspect="auto", cmap="viridis")
    fig.colorbar(image, ax=axes[0], label=r"$\Gamma_B$ [m$^{-2}$ s$^{-1}$]")
    axes[0].set(title=f"{representation}: predicted Bohm flux", xlabel="r [cm]", ylabel="z [cm]")
    axes[1].plot(radial_centers, profile_normalized, linewidth=2)
    axes[1].axhline(1.0, color="black", linestyle="--")
    axes[1].set(title=f"Wafer profile, Dmax={float(best['bohm_max_deviation']):.4f}", xlabel="radius r [cm]", ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$")
    axes[1].grid(alpha=0.25)
    axes[2].imshow(mask[0].cpu().numpy(), origin="lower", extent=extent, aspect="auto", cmap="Greys")
    axes[2].plot(centers[0].cpu(), heights[0].cpu(), "-", color="tab:red", label="coil line")
    axes[2].scatter(
        centers[0].cpu(),
        heights[0].cpu(),
        s=120.0 * sizes[0].cpu().numpy() ** 2,
        facecolors="none",
        edgecolors="tab:red",
        linewidths=1.5,
        label="coil size",
    )
    axes[2].set(title=f"Optimized layout ({count} coils)", xlabel="r [cm]", ylabel="z [cm]")
    axes[2].legend()
    fig.savefig(out_dir / "best_solution.png", dpi=180)
    plt.close(fig)


def _plot_optimizer_history(
    cma_history: list[dict[str, Any]],
    lbfgs_history: list[dict[str, Any]],
    *,
    representation: str,
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    for count in sorted({int(row["nncoil"]) for row in cma_history}):
        rows = [row for row in cma_history if int(row["nncoil"]) == count]
        rows.sort(key=lambda row: (int(row["restart"]), int(row["generation"])))
        running = np.minimum.accumulate([float(row["best_generation_deviation"]) for row in rows])
        axes[0].plot(np.arange(1, len(rows) + 1), running, label=f"{count} coils")
    axes[0].set(title=f"{representation}: CMA-ES running best", xlabel="generation record", ylabel="maximum local deviation")
    for count in sorted({int(row["nncoil"]) for row in lbfgs_history}):
        rows = [
            row for row in lbfgs_history
            if int(row["nncoil"]) == count
        ]
        rows.sort(key=lambda row: (int(row["candidate_id"]), int(row["closure_evaluation"])))
        feasible = [
            float(row["bohm_max_deviation"])
            if str(row["density_feasible"]).strip().lower() in {"true", "1"}
            else np.nan
            for row in rows
        ]
        axes[1].plot(
            np.arange(len(rows)),
            np.minimum.accumulate(np.where(np.isfinite(feasible), feasible, np.inf)),
            label=f"{count} coils",
        )
    axes[1].set(title=f"{representation}: L-BFGS polishing", xlabel="closure evaluation record", ylabel="best feasible maximum deviation")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(out_dir / "optimizer_history.png", dpi=180)
    plt.close(fig)


def _boundary_flags(best: dict[str, Any], bounds: Bounds, args: argparse.Namespace) -> list[str]:
    flags: list[str] = []
    for key in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0"):
        lower, upper = getattr(bounds, key)
        fraction = (float(best[key]) - lower) / (upper - lower)
        if fraction <= 0.01:
            flags.append(f"{key}:near_lower_bound")
        elif fraction >= 0.99:
            flags.append(f"{key}:near_upper_bound")
    if float(best["height_span"]) >= 1.98 * float(args.max_height_offset):
        flags.append("height_span:near_allowed_maximum")
    if bool(args.enable_size_slope):
        size_min = min(
            float(best[f"coil_size_{index + 1:02d}"])
            for index in range(int(best["nncoil"]))
        )
        size_max = max(
            float(best[f"coil_size_{index + 1:02d}"])
            for index in range(int(best["nncoil"]))
        )
        span = float(bounds.llcoil[1] - bounds.llcoil[0])
        if (size_min - float(bounds.llcoil[0])) / span <= 0.01:
            flags.append("coil_size_min:near_lower_bound")
        if (float(bounds.llcoil[1]) - size_max) / span <= 0.01:
            flags.append("coil_size_max:near_upper_bound")
    return flags


def _run_representation(
    *,
    representation: str,
    dataset_root: Path,
    structures: dict[int, list[dict[str, Any]]],
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.dimension_run if representation == "dimension" else args.sdf_run
    run_dir = Path(run_dir).resolve()
    surrogate = RepresentationSurrogate(
        representation=representation,
        run_dir=run_dir,
        dataset_root=dataset_root,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
    )
    metric = BohmMetrics(
        surrogate,
        int(args.radial_bins),
        radial_min=args.radial_min,
        radial_max=args.radial_max,
        radial_binning=str(args.radial_binning),
    )
    gap_fraction = (
        0.20
        if args.min_edge_gap_size_fraction is None
        else float(args.min_edge_gap_size_fraction)
    )
    if gap_fraction < 0.0:
        raise ValueError("--min-edge-gap-size-fraction must be non-negative")
    default_bounds = Bounds()
    coil_size_min = (
        float(default_bounds.llcoil[0])
        if args.coil_size_min is None
        else float(args.coil_size_min)
    )
    if not (
        float(default_bounds.llcoil[0])
        <= coil_size_min
        < float(default_bounds.llcoil[1])
    ):
        raise ValueError(
            "--coil-size-min must be within the trained llcoil support "
            f"[{default_bounds.llcoil[0]}, {default_bounds.llcoil[1]})"
        )
    bounds = Bounds(
        llcoil=(coil_size_min, float(default_bounds.llcoil[1])),
        min_gap_fraction=gap_fraction,
    )
    cma_rows: list[dict[str, Any]] = []
    cma_history: list[dict[str, Any]] = []
    final: list[dict[str, Any]] = []
    lbfgs_history: list[dict[str, Any]] = []
    budget_by_count: dict[str, dict[str, int]] = {}
    for count in args.coil_counts:
        extra = max(0, int(count) - int(args.budget_reference_coils))
        count_args = copy.copy(args)
        count_args.population_size = int(args.population_size) + extra * int(
            args.population_growth_per_coil
        )
        count_args.cma_generations = int(args.cma_generations) + extra * int(
            args.generation_growth_per_coil
        )
        count_args.cma_restarts = int(args.cma_restarts) + extra * int(
            args.restart_growth_per_coil
        )
        count_args.lbfgs_candidates = int(args.lbfgs_candidates) + extra * int(
            args.lbfgs_growth_per_coil
        )
        budget_by_count[str(int(count))] = {
            "design_dimension": 6
            if representation == "dimension"
            else 8 + int(count) + int(bool(args.enable_size_slope)),
            "population_size": int(count_args.population_size),
            "cma_generations": int(count_args.cma_generations),
            "cma_restarts": int(count_args.cma_restarts),
            "cma_evaluations": int(count_args.population_size)
            * int(count_args.cma_generations)
            * int(count_args.cma_restarts),
            "lbfgs_candidates": int(count_args.lbfgs_candidates),
            "search_strategy": str(count_args.search_strategy),
            "sobol_candidates": int(count_args.sobol_candidates),
            "sobol_per_dimension": int(count_args.sobol_per_dimension),
        }
        evaluated, history = _run_cma(
            surrogate,
            metric,
            structures,
            representation=representation,
            count=int(count),
            args=count_args,
            bounds=bounds,
        )
        cma_rows.extend(evaluated)
        cma_history.extend(history)
        ranked = sorted(evaluated, key=lambda item: float(item["rank"]))[
            : int(count_args.lbfgs_candidates)
        ]
        for candidate_id, candidate in enumerate(ranked):
            polished, local_history = _polish_lbfgs(
                surrogate,
                metric,
                candidate,
                representation=representation,
                count=int(count),
                candidate_id=candidate_id,
                args=count_args,
                bounds=bounds,
            )
            final.append(polished)
            lbfgs_history.extend(local_history)
    final.sort(key=lambda item: float(item["rank"]))
    best = final[0]
    best_by_count = [min((row for row in final if int(row["nncoil"]) == count), key=lambda item: float(item["rank"])) for count in args.coil_counts]
    _write_csv(out_dir / "cma_trials.csv", [_public(row) for row in cma_rows])
    _write_csv(out_dir / "cma_generation_history.csv", cma_history)
    _write_csv(out_dir / "lbfgs_history.csv", lbfgs_history)
    _write_csv(out_dir / "final_candidates.csv", [_public(row) for row in final])
    _write_csv(out_dir / "best_by_coil_count.csv", [_public(row) for row in best_by_count])
    _write_csv(out_dir / "high_fidelity_candidates_top5.csv", [_public(row) for row in final[:5]])
    validation_candidates = list(best_by_count)
    selected_keys = {(int(row["nncoil"]), int(row["candidate_id"])) for row in validation_candidates}
    for row in final:
        key = (int(row["nncoil"]), int(row["candidate_id"]))
        if key not in selected_keys:
            validation_candidates.append(row)
            selected_keys.add(key)
        if len(validation_candidates) >= 8:
            break
    validation_candidates.sort(key=lambda item: float(item["rank"]))
    validation_rows = []
    for rank_index, row in enumerate(validation_candidates, start=1):
        validation_rows.append(
            {
                "surrogate_rank": rank_index,
                **_public(row),
                "icp_status": "pending_external_solver",
                "icp_max_deviation": "",
                "icp_mean_density": "",
                "absolute_validation_error": "",
                "optimization_regret": "",
            }
        )
    _write_csv(out_dir / "icp_validation_manifest.csv", validation_rows)
    _plot_representation(surrogate, metric, best, representation=representation, args=args, bounds=bounds, out_dir=out_dir)
    _plot_optimizer_history(cma_history, lbfgs_history, representation=representation, out_dir=out_dir)
    summary = {
        "representation": representation,
        "run_dir": str(run_dir),
        "model_id": surrogate.model_id,
        "effective_seed": surrogate.checkpoint["effective_seed"],
        "weights_sha256": surrogate.checkpoint["weights_sha256"],
        "optimizer_seed": args.seed,
        "search_strategy": args.search_strategy,
        "sobol_candidates": args.sobol_candidates if args.search_strategy == "sobol_bipop" else 0,
        "device": str(surrogate.device),
        "optimizer": "CMA-ES_then_L-BFGS",
        "coil_counts": list(args.coil_counts),
        "cma_restarts": int(args.cma_restarts),
        "cma_generations": int(args.cma_generations),
        "population_size": int(args.population_size),
        "cma_evaluations": len(cma_rows),
        "lbfgs_candidates_per_count": int(args.lbfgs_candidates),
        "budget_by_coil_count": budget_by_count,
        "size_slope_enabled": bool(args.enable_size_slope),
        "coil_size_bounds": [float(bounds.llcoil[0]), float(bounds.llcoil[1])],
        "density_threshold": float(args.density_threshold),
        "min_edge_gap_size_fraction": args.min_edge_gap_size_fraction,
        "wafer_layers": int(args.wafer_layers),
        "radial_bins": int(args.radial_bins),
        "radial_binning": str(args.radial_binning),
        "objective_radial_range": list(metric.radial_range),
        "layout_contract": (
            "regular_equal_height_common_size"
            if representation == "dimension"
            else (
                "unequal_spacing_constant_height_and_size_slopes"
                if args.enable_size_slope
                else "unequal_spacing_constant_slope_height"
            )
        ),
        "trust_fraction": 0.0 if representation == "dimension" else float(args.trust_fraction),
        "boundary_flags": _boundary_flags(best, bounds, args),
        "best": _public(best),
        "icp_validation_status": "pending_no_callable_high_fidelity_solver_in_repository",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _comparison_plots(out_dir: Path, summaries: list[dict[str, Any]], args: argparse.Namespace) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for summary in summaries:
        representation = str(summary["representation"])
        with (out_dir / representation / "best_by_coil_count.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        counts = [int(float(row["nncoil"])) for row in rows]
        axes[0].plot(counts, [float(row["bohm_max_deviation"]) for row in rows], "o-", label=representation)
        axes[1].plot(counts, [float(row["mean_density"]) / 1.0e17 for row in rows], "o-", label=representation)
    axes[0].set(title="Best surrogate Bohm uniformity", xlabel="coil count", ylabel="maximum local deviation")
    axes[1].axhline(float(args.density_threshold) / 1.0e17, color="black", linestyle="--", label="threshold")
    axes[1].set(title="Density feasibility", xlabel="coil count", ylabel=r"mean density [$10^{17}$ m$^{-3}$]")
    for axis in axes:
        axis.set_xticks(args.coil_counts)
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(out_dir / "representation_comparison.png", dpi=180)
    plt.close(fig)


def _comparison_profiles(out_dir: Path) -> None:
    profiles: dict[str, list[dict[str, str]]] = {}
    for representation in ("dimension", "union_sdf"):
        with (out_dir / representation / "best_wafer_bohm_profile.csv").open(
            encoding="utf-8", newline=""
        ) as handle:
            profiles[representation] = list(csv.DictReader(handle))
        summary = json.loads(
            (out_dir / representation / "summary.json").read_text(encoding="utf-8")
        )
        mean_flux = float(summary["best"]["mean_bohm_flux"])
        for row in profiles[representation]:
            row["normalized_bohm_flux"] = str(float(row["bohm_flux"]) / mean_flux)
        _write_csv(
            out_dir / representation / "best_wafer_bohm_profile.csv",
            profiles[representation],
        )
    colors = {"dimension": "#0072B2", "union_sdf": "#D55E00"}
    labels = {"dimension": "Dimension model", "union_sdf": "SDF model"}
    comparison_rows: list[dict[str, float]] = []
    for index in range(len(profiles["dimension"])):
        dimension_row = profiles["dimension"][index]
        sdf_row = profiles["union_sdf"][index]
        comparison_rows.append(
            {
                "radius": float(dimension_row["radius"]),
                "dimension_bohm_flux": float(dimension_row["bohm_flux"]),
                "dimension_normalized": float(dimension_row["normalized_bohm_flux"]),
                "dimension_deviation_percent": 100.0
                * (float(dimension_row["normalized_bohm_flux"]) - 1.0),
                "sdf_bohm_flux": float(sdf_row["bohm_flux"]),
                "sdf_normalized": float(sdf_row["normalized_bohm_flux"]),
                "sdf_deviation_percent": 100.0
                * (float(sdf_row["normalized_bohm_flux"]) - 1.0),
            }
        )
    _write_csv(out_dir / "best_1d_bohm_profile_comparison.csv", comparison_rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for representation, rows in profiles.items():
        radius = [float(row["radius"]) for row in rows]
        axes[0].plot(
            radius,
            [float(row["bohm_flux"]) for row in rows],
            linewidth=2.2,
            color=colors[representation],
            label=labels[representation],
        )
        axes[1].plot(
            radius,
            [float(row["normalized_bohm_flux"]) for row in rows],
            linewidth=2.2,
            color=colors[representation],
            label=labels[representation],
        )
    axes[0].set(
        title="Best-candidate Bohm flux on wafer",
        xlabel="radius r [cm]",
        ylabel=r"$\Gamma_B$ [m$^{-2}$ s$^{-1}$]",
    )
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="perfectly uniform")
    axes[1].set(
        title="Normalized radial uniformity",
        xlabel="radius r [cm]",
        ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$",
    )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(out_dir / "best_1d_bohm_profile_comparison.png", dpi=220)
    fig.savefig(out_dir / "best_1d_bohm_profile_comparison.svg")
    plt.close(fig)

    overlay_specs = (
        (
            "bohm_flux",
            r"$\Gamma_B$ [m$^{-2}$ s$^{-1}$]",
            "Best-candidate Bohm flux on wafer",
            "best_1d_bohm_profile_overlay_physical",
        ),
        (
            "normalized_bohm_flux",
            r"$\Gamma_B/\langle\Gamma_B\rangle$",
            "Best-candidate normalized Bohm-flux profile",
            "best_1d_bohm_profile_overlay_normalized",
        ),
    )
    for value_key, ylabel, title, filename in overlay_specs:
        figure, axis = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
        for representation, rows in profiles.items():
            axis.plot(
                [float(row["radius"]) for row in rows],
                [float(row[value_key]) for row in rows],
                linewidth=2.5,
                color=colors[representation],
                label=labels[representation],
            )
        if value_key == "normalized_bohm_flux":
            axis.axhline(1.0, color="black", linestyle="--", linewidth=1.2, label="perfectly uniform")
        axis.set(title=title, xlabel="radius r [cm]", ylabel=ylabel)
        axis.grid(alpha=0.25)
        axis.legend()
        figure.savefig(out_dir / f"{filename}.png", dpi=220)
        figure.savefig(out_dir / f"{filename}.svg")
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.6, 5.2), constrained_layout=True)
    for representation, rows in profiles.items():
        axis.plot(
            [float(row["radius"]) for row in rows],
            [100.0 * (float(row["normalized_bohm_flux"]) - 1.0) for row in rows],
            linewidth=2.5,
            color=colors[representation],
            label=labels[representation],
        )
    axis.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="area-weighted mean",
    )
    axis.set(
        title="Best-candidate Bohm-flux deviation from area-weighted mean",
        xlabel="radius r [cm]",
        ylabel="Deviation from area-weighted mean [%]",
        xlim=(0.0, 20.0),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(out_dir / "best_1d_bohm_profile_overlay_deviation_percent.png", dpi=220)
    figure.savefig(out_dir / "best_1d_bohm_profile_overlay_deviation_percent.svg")
    plt.close(figure)


def main() -> int:
    args = _args()
    if args.smoke:
        args.coil_counts = [4]
        args.cma_restarts = 1
        args.cma_generations = 2
        args.population_size = 6
        args.lbfgs_candidates = 1
        args.lbfgs_steps_per_stage = 2
        args.eval_batch_size = 6
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    dimension_run = Path(args.dimension_run).resolve()
    sdf_run = Path(args.sdf_run).resolve()
    for name, run_dir in (("dimension", dimension_run), ("union_sdf", sdf_run)):
        if not (run_dir / "resolved_config.yaml").exists():
            raise FileNotFoundError(f"{name} run is incomplete: {run_dir}")
    args.dimension_run = dimension_run
    args.sdf_run = sdf_run
    config = yaml.safe_load((dimension_run / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset_root = Path(config["dataset"]["root"]).resolve()
    structures = _load_structure_cases(dataset_root)
    summaries = [
        _run_representation(
            representation=representation,
            dataset_root=dataset_root,
            structures=structures,
            args=args,
            out_dir=out_dir / representation,
        )
        for representation in args.representations
    ]
    if set(args.representations) != {"dimension", "union_sdf"}:
        print(json.dumps(summaries, indent=2))
        return 0
    comparison = [
        {
            "representation": summary["representation"],
            "nncoil": summary["best"]["nncoil"],
            "bohm_max_deviation": summary["best"]["bohm_max_deviation"],
            "mean_density": summary["best"]["mean_density"],
            "density_feasible": summary["best"]["density_feasible"],
            "spacing_std": summary["best"]["spacing_std"],
            "coil_line_slope": summary["best"]["coil_line_slope"],
            "icp_validation_status": summary["icp_validation_status"],
        }
        for summary in summaries
    ]
    _write_csv(out_dir / "comparison_summary.csv", comparison)
    _comparison_plots(out_dir, summaries, args)
    _comparison_profiles(out_dir)
    dimension, sdf = comparison
    predicted_improvement = 100.0 * (
        float(dimension["bohm_max_deviation"]) - float(sdf["bohm_max_deviation"])
    ) / float(dimension["bohm_max_deviation"])
    report = [
        "# CMA-ES + L-BFGS Bohm-flux representation comparison",
        "",
        "Both frozen models use the same optimizer budget and the same density-constrained maximum-local-deviation objective.",
        "",
        "| representation | coils | max local deviation | mean density [m^-3] | feasible | spacing std |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for row in comparison:
        report.append(
            f"| {row['representation']} | {int(row['nncoil'])} | {float(row['bohm_max_deviation']):.6f} | "
            f"{float(row['mean_density']):.4e} | {row['density_feasible']} | {float(row['spacing_std']):.4f} |"
        )
    report += [
        "",
        "## Surrogate-stage result",
        "",
        f"- SDF predicted maximum-deviation improvement relative to dimension: `{predicted_improvement:+.2f}%`.",
        "- Dimension searches regular equal-height layouts supported by its parameterization.",
        "- Union SDF searches unequal spacing and a bounded constant-slope coil line.",
        f"- Dimension boundary diagnostics: `{summaries[0]['boundary_flags']}`.",
        f"- SDF boundary diagnostics: `{summaries[1]['boundary_flags']}`.",
        "- A boundary-active or variable-height SDF solution is outside the strongest support of the mainly equal-height training set and must be treated as an ICP candidate, not a validated optimum.",
        "",
        "## ICP validation status",
        "",
        "A callable high-fidelity ICP solver is not present in this repository. Therefore ICP validation error and optimization regret are not yet measured, and no physical superiority claim is made from surrogate scores alone.",
        "",
        "- [Comparison figure](representation_comparison.png)",
        "- [Comparison data](comparison_summary.csv)",
        "- [Best one-dimensional Bohm profiles](best_1d_bohm_profile_comparison.png)",
        "- [Dimension optimizer history](dimension/optimizer_history.png)",
        "- [SDF optimizer history](union_sdf/optimizer_history.png)",
        "- [Dimension candidates](dimension/icp_validation_manifest.csv)",
        "- [SDF candidates](union_sdf/icp_validation_manifest.csv)",
    ]
    (out_dir / "index.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(comparison, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
