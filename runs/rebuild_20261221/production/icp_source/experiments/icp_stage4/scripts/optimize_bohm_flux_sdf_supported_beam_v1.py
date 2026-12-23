"""Supported insertion-beam optimization for the mean-source ICP surrogate.

The proposal space uses the full observed dataset bounds.  Candidates are
accepted only inside a count-specific nearest-neighbour trust region fitted on
the training split.  The density constraint uses a conservative multiplicative
factor obtained from held-out validation log residuals.  Thus test truth is not
used by optimization and previous optimization runs remain untouched.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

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
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_insertion_beam_v1 import (
    _expand_beam,
    _plot_summary,
    _write_records,
    select_diverse_beam,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (
    RepresentationSurrogate,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import Bounds


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--surrogate-run-dir", type=Path,
        default=Path("runs/icp_stage4_count_neutral_sdf_v3"),
    )
    parser.add_argument(
        "--out-dir", type=Path,
        default=Path("runs/icp_stage4_bohm_flux_sdf_supported_beam_v1"),
    )
    parser.add_argument("--base-count", type=int, default=3)
    parser.add_argument("--coil-counts", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--beam-widths", type=int, nargs="+", default=[24, 40, 64])
    parser.add_argument("--polish-per-levels", type=int, nargs="+", default=[12, 20, 32])
    parser.add_argument("--positions-per-gap", type=int, default=7)
    parser.add_argument("--candidate-pool-factor", type=int, default=8)
    parser.add_argument("--diversity-weight", type=float, default=0.20)
    parser.add_argument("--support-quantile", type=float, default=0.95)
    parser.add_argument("--density-residual-quantile", type=float, default=0.10)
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


def _read_index(dataset_root: Path, index_name: str) -> list[dict[str, str]]:
    with (dataset_root / index_name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_split(run_dir: Path, protocol: str = "structure_holdout") -> dict[str, list[str]]:
    path = run_dir / "preprocessing/split" / f"split_{protocol}_v1.json"
    return json.loads(path.read_text(encoding="utf-8"))


def observed_bounds(rows: Sequence[dict[str, Any]]) -> Bounds:
    """Return exact min/max bounds over the supplied observed rows."""

    def span(name: str) -> tuple[float, float]:
        values = [float(row[name]) for row in rows]
        return min(values), max(values)

    return Bounds(
        llcoil=span("llcoil"), rrc=span("rrc"), rrce=span("rrce"),
        zzc=span("zzc"), pp=span("pp"), pp0=span("pp0"),
    )


def _regular_centers(row: dict[str, Any], count: int) -> np.ndarray:
    ll = float(row["llcoil"])
    pitch = (float(row["rrce"]) - float(row["rrc"])) / float(count)
    return np.asarray(
        [float(row["rrc"]) + index * pitch + 0.5 * ll for index in range(count)],
        dtype=np.float64,
    )


def _row_centers(row: dict[str, Any], count: int) -> np.ndarray:
    names = [f"r_center_{index:02d}" for index in range(1, count + 1)]
    if all(str(row.get(name, "")) != "" for name in names):
        return np.asarray([float(row[name]) for name in names], dtype=np.float64)
    return _regular_centers(row, count)


def _descriptor(row: dict[str, Any], count: int) -> np.ndarray:
    return np.concatenate((
        np.asarray([float(row["llcoil"])], dtype=np.float64),
        _row_centers(row, count),
        np.asarray(
            [float(row["zzc"]), float(row["pp"]), float(row["pp0"])],
            dtype=np.float64,
        ),
    ))


class TrainingSupport:
    """Count-specific kNN support calibrated by leave-structure-out distances."""

    def __init__(
        self, rows: Sequence[dict[str, Any]], counts: Sequence[int], quantile: float,
    ) -> None:
        if not 0.0 < float(quantile) <= 1.0:
            raise ValueError("support quantile must be in (0, 1]")
        self.rows: dict[int, list[dict[str, Any]]] = {}
        self.anchors: dict[int, np.ndarray] = {}
        self.scales: dict[int, np.ndarray] = {}
        self.limits: dict[int, float] = {}
        for count in counts:
            selected = [row for row in rows if int(float(row["nncoil"])) == int(count)]
            if len(selected) < 2:
                raise ValueError(f"too few training rows for {count} coils")
            raw = np.stack([_descriptor(row, count) for row in selected])
            scale = np.std(raw, axis=0)
            scale = np.where(scale > 1.0e-9, scale, 1.0)
            normalized = raw / scale[None]
            loo: list[float] = []
            for index, row in enumerate(selected):
                different = np.asarray(
                    [
                        other.get("base_case_id") != row.get("base_case_id")
                        for other in selected
                    ],
                    dtype=bool,
                )
                different[index] = False
                if np.any(different):
                    distances = np.sqrt(
                        np.mean((normalized[different] - normalized[index]) ** 2, axis=1)
                    )
                    loo.append(float(np.min(distances)))
            if not loo:
                raise ValueError(f"training support needs multiple structures for {count} coils")
            self.rows[int(count)] = selected
            self.anchors[int(count)] = normalized
            self.scales[int(count)] = scale
            self.limits[int(count)] = float(np.quantile(loo, float(quantile)))

    def distance(self, row: dict[str, Any], count: int) -> float:
        vector = _descriptor(row, count) / self.scales[int(count)]
        delta = self.anchors[int(count)] - vector[None]
        return float(np.min(np.sqrt(np.mean(delta**2, axis=1))))

    def select_anchor_rows(self, count: int, limit: int) -> list[dict[str, Any]]:
        """Farthest-point sample of training rows in the same descriptor space."""

        rows = self.rows[int(count)]
        points = self.anchors[int(count)]
        if int(limit) >= len(rows):
            return list(rows)
        chosen = [int(np.argmin(np.linalg.norm(points - np.mean(points, axis=0), axis=1)))]
        nearest = np.linalg.norm(points - points[chosen[0]], axis=1)
        while len(chosen) < int(limit):
            index = int(np.argmax(nearest))
            chosen.append(index)
            nearest = np.minimum(nearest, np.linalg.norm(points - points[index], axis=1))
        return [rows[index] for index in chosen]

    def metadata(self) -> dict[str, Any]:
        return {
            str(count): {
                "training_rows": len(self.rows[count]),
                "descriptor_dimension": int(self.anchors[count].shape[1]),
                "distance_limit": self.limits[count],
            }
            for count in sorted(self.rows)
        }


def conservative_density_factor(log_residuals: Sequence[float], quantile: float) -> float:
    values = np.asarray(log_residuals, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("density calibration requires finite validation residuals")
    if not 0.0 <= float(quantile) <= 0.5:
        raise ValueError("density residual quantile must be in [0, 0.5]")
    return float(math.exp(float(np.quantile(values, float(quantile)))))


def _decoded(row: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        name: torch.tensor([float(row[name])], dtype=torch.float32, device=device)
        for name in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
    }


def _density_calibration(
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    validation_rows: Sequence[dict[str, Any]],
    dataset_root: Path,
    quantile: float,
) -> tuple[float, dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in validation_rows:
        count = int(float(row["nncoil"]))
        decoded = _decoded(row, surrogate.device)
        with torch.no_grad():
            predicted, _, _ = surrogate.predict(decoded, count=count)
            pred_density = float(metric(predicted)["mean_density"][0].cpu())
        truth_pack = np.load(dataset_root / str(row["fields_npz"]))
        truth_fields = {
            name: torch.from_numpy(np.asarray(truth_pack[name], dtype=np.float32))[None].to(
                surrogate.device
            )
            for name in ("ne", "ni", "Te")
        }
        with torch.no_grad():
            true_density = float(metric(truth_fields)["mean_density"][0].cpu())
        if pred_density > 0.0 and true_density > 0.0:
            records.append({
                "case_id": row["case_id"], "nncoil": count,
                "predicted_density": pred_density, "true_density": true_density,
                "log_true_over_predicted": math.log(true_density / pred_density),
            })
    residuals = [float(row["log_true_over_predicted"]) for row in records]
    factor = conservative_density_factor(residuals, quantile)
    metadata = {
        "validation_cases": len(records), "residual_quantile": float(quantile),
        "conservative_factor": factor,
        "median_factor": float(math.exp(float(np.median(residuals)))),
        "counts": {
            str(count): sum(int(row["nncoil"]) == count for row in records)
            for count in sorted({int(row["nncoil"]) for row in records})
        },
        "records": records,
    }
    return factor, metadata


def _annotate(
    rows: Sequence[dict[str, Any]], *, count: int, support: TrainingSupport,
    density_factor: float, physical_threshold: float,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    limit = support.limits[int(count)]
    for source in rows:
        row = dict(source)
        raw_density = float(row["mean_density"])
        conservative = raw_density * float(density_factor)
        distance = support.distance(row, count)
        support_feasible = distance <= limit
        density_feasible = conservative >= float(physical_threshold)
        deficit = max(0.0, (float(physical_threshold) - conservative) / float(physical_threshold))
        excess = max(0.0, distance / max(limit, 1.0e-12) - 1.0)
        row.update({
            "mean_density_raw": raw_density,
            "mean_density": conservative,
            "density_calibration_factor": float(density_factor),
            "density_feasible": density_feasible,
            "support_distance": distance, "support_limit": limit,
            "support_feasible": support_feasible,
            "search_feasible": density_feasible and support_feasible,
        })
        if not support_feasible:
            row["rank"] = 2000.0 + excess
        elif not density_feasible:
            row["rank"] = 1000.0 + deficit
        else:
            row["rank"] = float(row["bohm_max_deviation"])
        result.append(row)
    return result


def _evaluate_supported(
    surrogate: RepresentationSurrogate, metric: BohmMetrics, vectors: list[np.ndarray],
    *, count: int, args: argparse.Namespace, bounds: Bounds, support: TrainingSupport,
    density_factor: float, physical_threshold: float,
) -> list[dict[str, Any]]:
    rows = _evaluate(
        surrogate, metric, vectors, count=count, args=args, bounds=bounds
    )
    return _annotate(
        rows, count=count, support=support, density_factor=density_factor,
        physical_threshold=physical_threshold,
    )


def _anchor_vectors(
    support: TrainingSupport, count: int, limit: int, bounds: Bounds,
) -> list[np.ndarray]:
    return [
        _encode_direct_ordered(row, count=count, bounds=bounds, slope=0.0)
        for row in support.select_anchor_rows(count, limit)
    ]


def main() -> int:
    args = _args()
    counts = sorted(set(int(value) for value in args.coil_counts))
    if counts != [4, 5, 6] or int(args.base_count) != 3:
        raise ValueError("this comparison is intentionally fixed to base 3 and target counts 4,5,6")
    if args.smoke:
        args.beam_widths = [min(int(value), 4) for value in args.beam_widths]
        args.polish_per_levels = [min(int(value), 1) for value in args.polish_per_levels]
        args.positions_per_gap = min(int(args.positions_per_gap), 2)
        args.radial_bins = min(int(args.radial_bins), 16)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    args.center_parameterization = "direct_ordered"
    args.max_height_offset = 0.0
    args.trust_fraction = 1.0

    run_dir = args.surrogate_run_dir.resolve()
    config = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset_root = Path(config["dataset"]["root"]).resolve()
    index_rows = _read_index(dataset_root, str(config["dataset"]["index_csv"]))
    by_id = {row["case_id"]: row for row in index_rows}
    split = _read_split(run_dir)
    train_rows = [by_id[case_id] for case_id in split["train"]]
    validation_rows = [by_id[case_id] for case_id in split["val"]]

    # Full observed bounds generate proposals; support is still trained only on train rows.
    bounds = observed_bounds(index_rows)
    support = TrainingSupport(
        train_rows, [int(args.base_count), *counts], float(args.support_quantile)
    )
    surrogate = RepresentationSurrogate(
        representation="union_sdf", run_dir=run_dir, dataset_root=dataset_root,
        protocol="structure_holdout", wafer_layers=int(args.wafer_layers),
    )
    if surrogate.source_mean_index is None:
        raise ValueError(
            "supported-beam v1 requires a checkpoint with part_source_mean"
        )
    metric = BohmMetrics(
        surrogate, int(args.radial_bins), radial_min=float(args.radial_min),
        radial_max=float(args.radial_max), radial_binning=str(args.radial_binning),
    )
    density_factor, calibration = _density_calibration(
        surrogate, metric, validation_rows, dataset_root,
        float(args.density_residual_quantile),
    )
    physical_threshold = float(args.density_threshold)
    # Existing differentiable loss sees the equivalent raw-model threshold.
    args.density_threshold = physical_threshold / density_factor

    def level_value(values: Sequence[int], level: int) -> int:
        return int(values[min(level, len(values) - 1)])

    base_width = level_value(args.beam_widths, 0)
    base_vectors = _anchor_vectors(support, int(args.base_count), base_width, bounds)
    beam = _evaluate_supported(
        surrogate, metric, base_vectors, count=int(args.base_count), args=args,
        bounds=bounds, support=support, density_factor=density_factor,
        physical_threshold=physical_threshold,
    )
    beam = select_diverse_beam(
        beam, count=int(args.base_count), beam_width=base_width,
        pool_factor=int(args.candidate_pool_factor), diversity_weight=float(args.diversity_weight),
        radial_span=float(bounds.rrce[1] - bounds.rrc[0]),
    )
    for index, row in enumerate(beam):
        row.update({"lineage_id": f"b{args.base_count}_{index:03d}", "source_type": "train_anchor"})

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_records(out_dir / f"beam_{args.base_count}.csv", [_public(row) for row in beam])
    best_rows: list[dict[str, Any]] = []
    level_stats: list[dict[str, Any]] = []
    for level, count in enumerate(counts):
        width = level_value(args.beam_widths, level)
        polish_count = level_value(args.polish_per_levels, level)
        vectors, provenance = _expand_beam(
            beam, target_count=count, positions_per_gap=int(args.positions_per_gap), bounds=bounds
        )
        anchor_vectors = _anchor_vectors(support, count, max(2, width // 4), bounds)
        provenance.extend(
            {"parent_beam_index": -1, "insertion_slot": -1, "source_type": "train_anchor"}
            for _ in anchor_vectors
        )
        for source in provenance[: len(provenance) - len(anchor_vectors)]:
            source.setdefault("source_type", "parent_insertion")
        vectors.extend(anchor_vectors)
        evaluated = _evaluate_supported(
            surrogate, metric, vectors, count=count, args=args, bounds=bounds,
            support=support, density_factor=density_factor,
            physical_threshold=physical_threshold,
        )
        for row, provenance_row in zip(evaluated, provenance):
            row.update(provenance_row)
            parent = int(provenance_row["parent_beam_index"])
            row["parent_lineage_id"] = (
                beam[parent].get("lineage_id", f"parent_{parent}")
                if parent >= 0 else "train_anchor"
            )
        parent_best = []
        for parent in range(len(beam)):
            children = [row for row in evaluated if int(row["parent_beam_index"]) == parent]
            if children:
                parent_best.append(min(children, key=lambda row: float(row["rank"])))
        required = sorted(parent_best, key=lambda row: float(row["rank"]))[: max(1, width // 2)]
        pre_polish = select_diverse_beam(
            evaluated, count=count, beam_width=width,
            pool_factor=int(args.candidate_pool_factor), diversity_weight=float(args.diversity_weight),
            radial_span=float(bounds.rrce[1] - bounds.rrc[0]), required_rows=required,
        )
        polished: list[dict[str, Any]] = []
        histories: list[dict[str, Any]] = []
        for candidate_id, candidate in enumerate(
            sorted(pre_polish, key=lambda row: float(row["rank"]))[:polish_count]
        ):
            polished_result, history = _polish(
                surrogate, metric, candidate, count=count, candidate_id=candidate_id,
                args=args, bounds=bounds, smoke=bool(args.smoke),
            )
            # `_polish` may preserve the already annotated incumbent.  Always
            # reevaluate its vector once so calibration is applied exactly once.
            annotated = _evaluate_supported(
                surrogate, metric, [np.asarray(polished_result["vector"])],
                count=count, args=args, bounds=bounds, support=support,
                density_factor=density_factor, physical_threshold=physical_threshold,
            )[0]
            chosen = annotated if float(annotated["rank"]) < float(candidate["rank"]) else candidate
            chosen = dict(chosen)
            chosen.update({
                "parent_lineage_id": candidate.get("parent_lineage_id", "unknown"),
                "parent_beam_index": candidate.get("parent_beam_index", -1),
                "insertion_slot": candidate.get("insertion_slot", -1),
                "source_type": candidate.get("source_type", "unknown"),
            })
            polished.append(chosen)
            histories.extend(history)
        beam = select_diverse_beam(
            [*pre_polish, *polished], count=count, beam_width=width,
            pool_factor=int(args.candidate_pool_factor), diversity_weight=float(args.diversity_weight),
            radial_span=float(bounds.rrce[1] - bounds.rrc[0]),
            required_rows=[min([*pre_polish, *polished], key=lambda row: float(row["rank"]))],
        )
        for index, row in enumerate(beam):
            row["lineage_id"] = f"b{count}_{index:03d}"
        best = min(beam, key=lambda row: float(row["rank"]))
        best_dir = out_dir / f"coil_{count}"
        best_dir.mkdir(parents=True, exist_ok=True)
        _write_records(best_dir / "insertion_candidates.csv", [_public(row) for row in evaluated])
        _write_records(best_dir / "beam.csv", [_public(row) for row in beam])
        _write_records(best_dir / "lbfgs_history.csv", histories)
        _save_best_profile(
            surrogate, metric, best, count=count, args=args, bounds=bounds, out_dir=best_dir
        )
        with (best_dir / "best_profile.csv").open(encoding="utf-8", newline="") as handle:
            profile = list(csv.DictReader(handle))
        best_rows.append({
            "nncoil": count, **_public(best),
            "profile": [float(row["bohm_flux"]) for row in profile],
        })
        level_stats.append({
            "nncoil": count, "evaluated_candidates": len(evaluated),
            "beam_width": len(beam), "polished_candidates": len(polished),
            "support_feasible_candidates": sum(bool(row["support_feasible"]) for row in evaluated),
            "jointly_feasible_candidates": sum(bool(row["search_feasible"]) for row in evaluated),
            "best_bohm_max_deviation": float(best["bohm_max_deviation"]),
            "best_density_raw": float(best["mean_density_raw"]),
            "best_density_conservative": float(best["mean_density"]),
            "best_support_distance": float(best["support_distance"]),
            "best_support_limit": float(best["support_limit"]),
            "best_search_feasible": bool(best["search_feasible"]),
        })

    public_best = [
        {key: value for key, value in row.items() if key not in {"vector", "profile"}}
        for row in best_rows
    ]
    _write_records(out_dir / "best_by_coil_count.csv", public_best)
    _write_records(out_dir / "level_summary.csv", level_stats)
    _write_records(out_dir / "density_calibration_cases.csv", calibration["records"])
    _plot_summary(out_dir, best_rows, metric)
    summary = {
        "settings": {
            "method": "full-observed-bounds + train-kNN-support + validation-density-lower-factor",
            "surrogate_run_dir": str(run_dir), "model_source_channel": "part_source_mean",
            "coil_counts": counts, "beam_widths": [int(value) for value in args.beam_widths],
            "polish_per_levels": [int(value) for value in args.polish_per_levels],
            "radial_range": list(metric.radial_range), "radial_bins": int(args.radial_bins),
            "physical_density_threshold": physical_threshold,
        },
        "full_observed_bounds": asdict(bounds),
        "training_support": support.metadata(),
        "density_calibration": {key: value for key, value in calibration.items() if key != "records"},
        "levels": level_stats, "best": public_best,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Supported mean-source SDF optimization", "",
        "Proposal bounds are the full observed dataset range. Candidate acceptance uses a "
        "count-specific training-support distance, and density feasibility uses the held-out "
        "validation residual lower factor.", "",
        "| coils | candidates | support-feasible | jointly feasible | max deviation | conservative density |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in level_stats:
        lines.append(
            f"| {row['nncoil']} | {row['evaluated_candidates']} | "
            f"{row['support_feasible_candidates']} | {row['jointly_feasible_candidates']} | "
            f"{row['best_bohm_max_deviation']:.6f} | {row['best_density_conservative']:.4e} |"
        )
    lines += [
        "", f"Density conservative factor: `{density_factor:.6g}`.", "",
        "Optimization uses no test truth. ICP validation remains required for final candidates.", "",
        "- [Summary](summary.json)", "- [Best designs](best_by_coil_count.csv)",
        "- [Density calibration cases](density_calibration_cases.csv)",
        "- [Summary figure](insertion_beam_summary.png)",
    ]
    (out_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(level_stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
