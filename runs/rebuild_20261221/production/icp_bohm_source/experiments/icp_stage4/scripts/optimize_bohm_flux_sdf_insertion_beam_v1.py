"""Scalable insertion-beam search for unequal union-SDF coil layouts.

The search grows layouts one coil at a time.  At each level every feasible
inner and outer gap of every retained parent is sampled, candidates are
evaluated in GPU batches, and a small performance/diversity beam is retained.
Only the retained candidates are polished through the differentiable rendered
SDF and the trained surrogate.  The model never receives coil coordinates.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_hierarchical_layout_v1 import (
    _encode_direct_ordered,
    _evaluate,
    _polish,
    _public,
    _save_best_profile,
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


def _write_records(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write heterogeneous search records with a stable union of columns."""

    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    _write_csv(path, [{key: row.get(key, "") for key in keys} for row in rows])


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/icp_stage4_bohm_flux_sdf_insertion_beam_v1"),
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUNS["union_sdf"])
    parser.add_argument("--base-count", type=int, default=3)
    parser.add_argument("--coil-counts", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument(
        "--beam-widths", type=int, nargs="+", default=[24, 40, 64],
        help="Beam width at successive requested coil counts (last value is reused).",
    )
    parser.add_argument("--positions-per-gap", type=int, default=7)
    parser.add_argument("--candidate-pool-factor", type=int, default=8)
    parser.add_argument("--diversity-weight", type=float, default=0.20)
    parser.add_argument(
        "--polish-per-levels", type=int, nargs="+", default=[12, 20, 32],
        help="Number polished at successive requested coil counts (last value is reused).",
    )
    parser.add_argument(
        "--incumbent-run", type=Path,
        default=Path("runs/icp_stage4_bohm_flux_sdf_direct_centers_adaptive_r01_r0_20_v2"),
    )
    parser.add_argument("--density-threshold", type=float, default=1.0e17)
    parser.add_argument("--threshold-penalty", type=float, default=20.0)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=200)
    parser.add_argument("--radial-min", type=float, default=0.0)
    parser.add_argument("--radial-max", type=float, default=20.0)
    parser.add_argument(
        "--radial-binning", choices=("equal_area", "uniform_radius"),
        default="uniform_radius",
    )
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=411)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def insertion_positions(
    centers: Sequence[float],
    *,
    lower: float,
    upper: float,
    minimum_gap: float,
    positions_per_gap: int,
) -> list[tuple[int, float]]:
    """Return stratified feasible insertions in every outer and inner gap.

    The integer is the insertion slot in the sorted centre array.  Sampling at
    bin midpoints avoids duplicate boundary layouts and keeps the rule equally
    useful for narrow and wide gaps.
    """

    existing = np.sort(np.asarray(centers, dtype=np.float64))
    if existing.ndim != 1 or existing.size == 0:
        raise ValueError("centers must be a non-empty one-dimensional sequence")
    if int(positions_per_gap) < 1:
        raise ValueError("positions_per_gap must be positive")
    if int(positions_per_gap) == 7:
        fractions = np.asarray([0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90])
    else:
        fractions = (np.arange(int(positions_per_gap), dtype=np.float64) + 0.5) / float(positions_per_gap)
    allocations = np.concatenate((
        [existing[0] - lower], np.diff(existing) - minimum_gap, [upper - existing[-1]]
    ))
    child_slack = float(np.sum(allocations) - minimum_gap)
    if child_slack < -1.0e-9:
        return []
    allocations = np.clip(allocations, 0.0, None)
    old_slack = float(np.sum(allocations))
    if old_slack <= 1.0e-12:
        return []
    scaled = allocations * max(child_slack, 0.0) / old_slack
    output: list[tuple[int, float]] = []
    for slot in range(existing.size + 1):
        for fraction in fractions:
            child_allocations = np.concatenate((
                scaled[:slot],
                [fraction * scaled[slot], (1.0 - fraction) * scaled[slot]],
                scaled[slot + 1 :],
            ))
            child_centers = [lower + child_allocations[0]]
            for index in range(existing.size):
                child_centers.append(child_centers[-1] + minimum_gap + child_allocations[index + 1])
            output.append((slot, float(child_centers[slot])))
    return output


def expand_parent_layout(
    centers: Sequence[float],
    *,
    lower: float,
    upper: float,
    minimum_gap: float,
    positions_per_gap: int,
) -> list[tuple[int, np.ndarray]]:
    """Insert one centre at each stratified feasible position."""

    existing = np.sort(np.asarray(centers, dtype=np.float64))
    if int(positions_per_gap) == 7:
        fractions = np.asarray([0.10, 0.25, 0.40, 0.50, 0.60, 0.75, 0.90])
    else:
        fractions = (np.arange(int(positions_per_gap), dtype=np.float64) + 0.5) / float(positions_per_gap)
    allocations = np.concatenate((
        [existing[0] - lower], np.diff(existing) - minimum_gap, [upper - existing[-1]]
    ))
    child_slack = float(np.sum(allocations) - minimum_gap)
    if child_slack < -1.0e-9 or float(np.sum(np.clip(allocations, 0.0, None))) <= 1.0e-12:
        return []
    allocations = np.clip(allocations, 0.0, None)
    scaled = allocations * max(child_slack, 0.0) / float(np.sum(allocations))
    expanded: list[tuple[int, np.ndarray]] = []
    for slot in range(existing.size + 1):
        for fraction in fractions:
            child_allocations = np.concatenate((
                scaled[:slot],
                [fraction * scaled[slot], (1.0 - fraction) * scaled[slot]],
                scaled[slot + 1 :],
            ))
            values = [lower + child_allocations[0]]
            for index in range(existing.size):
                values.append(values[-1] + minimum_gap + child_allocations[index + 1])
            candidate = np.asarray(values, dtype=np.float64)
            if (
                candidate[0] >= lower - 1.0e-8
                and candidate[-1] <= upper + 1.0e-8
                and np.all(np.diff(candidate) >= minimum_gap - 1.0e-8)
            ):
                expanded.append((slot, candidate))
    return expanded


def _row_centers(row: dict[str, Any], count: int) -> np.ndarray:
    return np.asarray([float(row[f"r_center_{index:02d}"]) for index in range(1, count + 1)])


def select_diverse_beam(
    rows: Sequence[dict[str, Any]],
    *,
    count: int,
    beam_width: int,
    pool_factor: int,
    diversity_weight: float,
    radial_span: float,
    required_rows: Sequence[dict[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Greedily retain good candidates without collapsing to one layout basin."""

    if beam_width < 1:
        raise ValueError("beam_width must be positive")
    ordered = sorted(rows, key=lambda row: float(row["rank"]))
    pool = ordered[: min(len(ordered), max(beam_width, beam_width * int(pool_factor)))]
    pool_ids = {id(row) for row in pool}
    pool.extend(row for row in required_rows if id(row) not in pool_ids)
    pool.sort(key=lambda row: float(row["rank"]))
    if not pool:
        return []
    # Preserve a performance elite, then use the remaining slots to cover
    # distinct layout basins inside the already performance-filtered pool.
    required_ids = {id(row) for row in required_rows}
    selected = sorted(
        [row for row in pool if id(row) in required_ids], key=lambda row: float(row["rank"])
    )[:beam_width]
    pool = [row for row in pool if id(row) not in {id(chosen) for chosen in selected}]
    elite_count = min(len(pool), max(0, (int(beam_width) + 1) // 2 - len(selected)))
    selected.extend(pool[:elite_count])
    del pool[:elite_count]
    if not selected and pool:
        selected.append(pool.pop(0))
    rank_values = np.asarray([float(row["rank"]) for row in pool], dtype=np.float64)
    rank_scale = max(float(np.quantile(rank_values, 0.75) - np.min(rank_values)), 1.0e-9) if rank_values.size else 1.0
    while pool and len(selected) < beam_width:
        scores: list[float] = []
        for row in pool:
            rank_cost = (float(row["rank"]) - float(selected[0]["rank"])) / rank_scale
            centers = _row_centers(row, count)
            novelty = min(
                float(np.linalg.norm(centers - _row_centers(chosen, count)))
                / max(float(radial_span) * np.sqrt(count), 1.0e-9)
                for chosen in selected
            )
            weight = float(np.clip(diversity_weight, 0.0, 1.0))
            scores.append(weight * novelty - (1.0 - weight) * 0.10 * rank_cost)
        chosen_index = int(np.argmax(scores))
        selected.append(pool.pop(chosen_index))
    return selected


def _encode_centers(row: dict[str, Any], centers: np.ndarray, *, count: int, bounds: Bounds) -> np.ndarray:
    physical = dict(row)
    for index, value in enumerate(centers, start=1):
        physical[f"r_center_{index:02d}"] = float(value)
    physical["rrc"] = float(centers[0] - 0.5 * float(row["llcoil"]))
    physical["rrce"] = float(centers[-1] + 0.5 * float(row["llcoil"]))
    return _encode_direct_ordered(physical, count=count, bounds=bounds, slope=0.0)


def _source_vectors(
    structures: dict[int, list[dict[str, Any]]], count: int, limit: int, bounds: Bounds
) -> list[np.ndarray]:
    rows, _ = _fixed_seed_rows(
        structures[count], process_center=(1753.353515625, 0.017528499476611614)
    )
    indices = np.linspace(0, len(rows) - 1, min(int(limit), len(rows)), dtype=int)
    return [
        _encode_direct_ordered(rows[int(index)], count=count, bounds=bounds, slope=0.0)
        for index in indices
    ]


def _incumbent_vectors(run_dir: Path, count: int, bounds: Bounds) -> list[np.ndarray]:
    """Load established same-count layouts so the new search cannot forget them."""

    if not run_dir.exists():
        return []
    # Prefer the exact saved optimizer coordinates. Re-encoding physical CSV
    # values can introduce enough round-off to change a hard maximum metric.
    exact_vectors = [
        np.asarray(np.load(path), dtype=np.float32).reshape(-1)
        for path in sorted((run_dir / f"coil_{count}").glob("seed_*/best_vector.npy"))
    ]
    candidates: list[dict[str, str]] = []
    for path in sorted((run_dir / f"coil_{count}").glob("seed_*/polished_candidates.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            candidates.extend(csv.DictReader(handle))
    usable = [
        row for row in candidates
        if all(row.get(f"r_center_{index:02d}", "") for index in range(1, count + 1))
    ]
    usable.sort(key=lambda row: float(row.get("rank", "inf")))
    encoded = [
        _encode_direct_ordered(row, count=count, bounds=bounds, slope=0.0)
        for row in usable[:8]
    ]
    return exact_vectors + encoded


def _expand_beam(
    beam: Sequence[dict[str, Any]], *, target_count: int, positions_per_gap: int, bounds: Bounds
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    vectors: list[np.ndarray] = []
    provenance: list[dict[str, Any]] = []
    for parent_index, parent in enumerate(beam):
        ll = float(parent["llcoil"])
        lower = float(bounds.rrc[0] + 0.5 * ll)
        upper = float(bounds.rrce[1] - 0.5 * ll)
        minimum_gap = float((1.0 + bounds.min_gap_fraction) * ll)
        for slot, centers in expand_parent_layout(
            _row_centers(parent, target_count - 1),
            lower=lower,
            upper=upper,
            minimum_gap=minimum_gap,
            positions_per_gap=positions_per_gap,
        ):
            vectors.append(_encode_centers(parent, centers, count=target_count, bounds=bounds))
            provenance.append({"parent_beam_index": parent_index, "insertion_slot": slot})
    return vectors, provenance


def _plot_summary(out_dir: Path, best_rows: list[dict[str, Any]], metric: BohmMetrics) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    axes[0].plot(
        [int(row["nncoil"]) for row in best_rows],
        [100.0 * float(row["bohm_max_deviation"]) for row in best_rows],
        "o-", linewidth=2,
    )
    axes[0].set(xlabel="coil count", ylabel="maximum local deviation [%]", title="Insertion-beam optimum")
    annular_weights = np.square(metric.radial_edges[1:]) - np.square(metric.radial_edges[:-1])
    for row in best_rows:
        profile = np.asarray(row["profile"], dtype=float)
        area_mean = float(np.sum(annular_weights * profile) / np.sum(annular_weights))
        axes[1].plot(
            metric.radial_centers,
            profile / area_mean,
            linewidth=2,
            label=f"{row['nncoil']} coils",
        )
    axes[1].axhline(1.0, color="black", linestyle="--")
    axes[1].set(xlabel="radius r", ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$", title="Best Bohm-flux profiles")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.savefig(out_dir / "insertion_beam_summary.png", dpi=210)
    fig.savefig(out_dir / "insertion_beam_summary.svg")
    plt.close(fig)


def main() -> int:
    args = _args()
    counts = sorted(set(int(value) for value in args.coil_counts))
    if not counts or counts[0] != int(args.base_count) + 1 or counts != list(range(counts[0], counts[-1] + 1)):
        raise ValueError("coil-counts must be consecutive and start at base-count + 1")
    if args.smoke:
        args.beam_widths = [min(value, 4) for value in args.beam_widths]
        args.positions_per_gap = min(args.positions_per_gap, 2)
        args.polish_per_levels = [min(value, 1) for value in args.polish_per_levels]
        args.radial_bins = min(args.radial_bins, 16)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    args.center_parameterization = "direct_ordered"
    args.max_height_offset = 0.0
    args.trust_fraction = 1.0

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.run_dir.resolve()
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset_root = Path(config["dataset"]["root"]).resolve()
    structures = _load_structure_cases(dataset_root)
    surrogate = RepresentationSurrogate(
        representation="union_sdf", run_dir=run_dir, dataset_root=dataset_root,
        protocol="structure_holdout", wafer_layers=int(args.wafer_layers),
    )
    metric = BohmMetrics(
        surrogate, int(args.radial_bins), radial_min=float(args.radial_min),
        radial_max=float(args.radial_max), radial_binning=str(args.radial_binning),
    )
    bounds = Bounds()
    def beam_width(level_index: int) -> int:
        return int(args.beam_widths[min(level_index, len(args.beam_widths) - 1)])

    def polish_count(level_index: int) -> int:
        return int(args.polish_per_levels[min(level_index, len(args.polish_per_levels) - 1)])

    base_width = beam_width(0)
    base_vectors = _source_vectors(structures, int(args.base_count), base_width, bounds)
    base_vectors.extend(_incumbent_vectors(args.incumbent_run.resolve(), int(args.base_count), bounds))
    base_rows = _evaluate(
        surrogate, metric, base_vectors, count=int(args.base_count), args=args, bounds=bounds
    )
    beam = select_diverse_beam(
        base_rows, count=int(args.base_count), beam_width=base_width,
        pool_factor=int(args.candidate_pool_factor), diversity_weight=float(args.diversity_weight),
        radial_span=float(bounds.rrce[1] - bounds.rrc[0]),
    )
    for index, row in enumerate(beam):
        row["lineage_id"] = f"b{args.base_count}_{index:03d}"
        row["parent_lineage_id"] = "dataset_anchor"
    _write_records(out_dir / f"beam_{args.base_count}.csv", [_public(row) for row in beam])

    best_rows: list[dict[str, Any]] = []
    level_stats: list[dict[str, Any]] = []
    for level_index, count in enumerate(counts):
        current_width = beam_width(level_index)
        vectors, provenance = _expand_beam(
            beam, target_count=count, positions_per_gap=int(args.positions_per_gap), bounds=bounds
        )
        # Count-specific regular layouts prevent inheritance from excluding a
        # useful topology already represented by the current training set.
        training_vectors = _source_vectors(structures, count, max(2, current_width // 4), bounds)
        incumbent_vectors = _incumbent_vectors(args.incumbent_run.resolve(), count, bounds)
        anchor_vectors = training_vectors + incumbent_vectors
        provenance.extend(
            {"parent_beam_index": -1, "insertion_slot": -1, "source_type": "training_anchor"}
            for _ in training_vectors
        )
        provenance.extend(
            {"parent_beam_index": -1, "insertion_slot": -1, "source_type": "incumbent"}
            for _ in incumbent_vectors
        )
        for source in provenance[: len(provenance) - len(anchor_vectors)]:
            source.setdefault("source_type", "parent_insertion")
        vectors.extend(anchor_vectors)
        evaluated = _evaluate(surrogate, metric, vectors, count=count, args=args, bounds=bounds)
        for row, source in zip(evaluated, provenance):
            row.update(source)
            row["lineage_id"] = ""
            parent_index = int(source["parent_beam_index"])
            row["parent_lineage_id"] = (
                beam[parent_index].get("lineage_id", f"parent_{parent_index}")
                if parent_index >= 0 else "dataset_anchor"
            )
        # Keep the best child of every retained parent before diversity
        # pruning. This prevents a locally weak insertion decision from
        # deleting an entire promising lineage as dimension grows.
        parent_best: list[dict[str, Any]] = []
        for parent_index in range(len(beam)):
            children = [row for row in evaluated if int(row["parent_beam_index"]) == parent_index]
            if children:
                parent_best.append(min(children, key=lambda row: float(row["rank"])))
        parent_quota = max(1, current_width // 2)
        required_parent = sorted(parent_best, key=lambda row: float(row["rank"]))[:parent_quota]
        incumbent_rows = [row for row in evaluated if row.get("source_type") == "incumbent"]
        required_incumbent = (
            [min(incumbent_rows, key=lambda row: float(row["rank"]))] if incumbent_rows else []
        )
        required = required_parent + required_incumbent
        remaining = [row for row in evaluated if all(row is not kept for kept in required)]
        pre_polish = select_diverse_beam(
            required + remaining, count=count, beam_width=current_width,
            pool_factor=int(args.candidate_pool_factor), diversity_weight=float(args.diversity_weight),
            radial_span=float(bounds.rrce[1] - bounds.rrc[0]),
            required_rows=required,
        )
        polish_source = sorted(pre_polish, key=lambda row: float(row["rank"]))[: polish_count(level_index)]
        polished: list[dict[str, Any]] = []
        polish_history: list[dict[str, Any]] = []
        for candidate_id, candidate in enumerate(polish_source):
            result, history = _polish(
                surrogate, metric, candidate, count=count, candidate_id=candidate_id,
                args=args, bounds=bounds, smoke=bool(args.smoke),
            )
            result["parent_lineage_id"] = candidate.get("parent_lineage_id", "unknown")
            result["parent_beam_index"] = candidate.get("parent_beam_index", -1)
            result["insertion_slot"] = candidate.get("insertion_slot", -1)
            result["lineage_id"] = ""
            polished.append(result)
            polish_history.extend(history)
        beam = select_diverse_beam(
            list(pre_polish) + polished, count=count, beam_width=current_width,
            pool_factor=int(args.candidate_pool_factor), diversity_weight=float(args.diversity_weight),
            radial_span=float(bounds.rrce[1] - bounds.rrc[0]),
            required_rows=[min(list(pre_polish) + polished, key=lambda row: float(row["rank"]))],
        )
        for index, row in enumerate(beam):
            row["lineage_id"] = f"b{count}_{index:03d}"
        best = min(beam, key=lambda row: float(row["rank"]))
        best_dir = out_dir / f"coil_{count}"
        best_dir.mkdir(parents=True, exist_ok=True)
        _write_records(best_dir / "insertion_candidates.csv", [_public(row) for row in evaluated])
        _write_records(best_dir / "beam.csv", [_public(row) for row in beam])
        _write_records(best_dir / "lbfgs_history.csv", polish_history)
        _save_best_profile(
            surrogate, metric, best, count=count, args=args, bounds=bounds, out_dir=best_dir
        )
        profile_rows = []
        with (best_dir / "best_profile.csv").open(encoding="utf-8") as handle:
            import csv
            profile_rows = list(csv.DictReader(handle))
        best_rows.append({
            "nncoil": count, **_public(best),
            "profile": [float(row["bohm_flux"]) for row in profile_rows],
        })
        level_stats.append({
            "nncoil": count, "parent_beam_size": len(pre_polish),
            "evaluated_insertions": len(evaluated) - len(anchor_vectors),
            "training_anchors": len(training_vectors), "retained_beam_size": len(beam),
            "incumbent_anchors": len(incumbent_vectors),
            "polished_candidates": len(polished),
            "best_bohm_max_deviation": float(best["bohm_max_deviation"]),
            "best_mean_density": float(best["mean_density"]),
        })

    public_best = [{key: value for key, value in row.items() if key not in {"vector", "profile"}} for row in best_rows]
    _write_records(out_dir / "best_by_coil_count.csv", public_best)
    _write_records(out_dir / "level_summary.csv", level_stats)
    _write_records(out_dir / "icp_validation_candidates.csv", [
        {**row, "icp_validation_status": "pending"} for row in public_best
    ])
    _plot_summary(out_dir, best_rows, metric)
    settings = {
        "method": "hierarchical_insertion_beam_then_L-BFGS",
        "model_input": "rendered_union_sdf_and_source_field",
        "base_count": int(args.base_count), "coil_counts": counts,
        "beam_widths": [int(value) for value in args.beam_widths],
        "positions_per_gap": int(args.positions_per_gap),
        "diversity_weight": float(args.diversity_weight),
        "polish_per_levels": [int(value) for value in args.polish_per_levels],
        "incumbent_run": str(args.incumbent_run.resolve()),
        "radial_range": list(metric.radial_range), "radial_bins": int(args.radial_bins),
        "density_threshold": float(args.density_threshold), "device": str(surrogate.device),
    }
    (out_dir / "summary.json").write_text(
        json.dumps({"settings": settings, "levels": level_stats, "best": public_best}, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Hierarchical insertion-beam SDF optimization", "",
        "Each retained layout is expanded through every feasible inner and outer gap. "
        "GPU-batched surrogate evaluation and a performance/diversity beam control the "
        "combinatorial growth; L-BFGS only polishes retained candidates.", "",
        "The surrogate receives rendered union-SDF/source fields, not coil coordinates.", "",
        "| coils | evaluated insertions | retained beam | max deviation | mean density |",
        "|---:|---:|---:|---:|---:|",
    ]
    for stat in level_stats:
        lines.append(
            f"| {stat['nncoil']} | {stat['evaluated_insertions']} | {stat['retained_beam_size']} | "
            f"{stat['best_bohm_max_deviation']:.6f} | {stat['best_mean_density']:.4e} |"
        )
    lines += [
        "", "- [Summary figure](insertion_beam_summary.png)",
        "- [Level summary](level_summary.csv)", "- [Best designs](best_by_coil_count.csv)",
        "- [ICP validation candidates](icp_validation_candidates.csv)", "",
        "High-fidelity ICP validation remains pending.",
    ]
    (out_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(level_stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
