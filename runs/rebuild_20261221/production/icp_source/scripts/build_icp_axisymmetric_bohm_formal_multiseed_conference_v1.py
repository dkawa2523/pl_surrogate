"""Build the formal multiseed ICP axisymmetric Bohm conference package.

This generator is deliberately separate from the equal-budget conference
builder.  It visualizes the formal best-known model-case searches:

* dimension: two seeds and 67,200 CMA-ES evaluations;
* flexible SDF: three seeds, count-scaled budgets, and 350,160 evaluations.

Raw ``cma_trials.csv`` files are discovered through each aggregate's
``seed_candidates.csv`` and streamed twice.  Only the requested presentation
rows are retained, so the roughly 245 MiB of source CSV data is never expanded
into one in-memory list of dictionaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
import shutil
import sys
from typing import Any, Iterable, Iterator

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT, ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics  # noqa: E402
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_500trials_v4 import (  # noqa: E402
    _sdf_variable_height,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (  # noqa: E402
    RepresentationSurrogate,
)


MODEL_CASE = "ICP Axisymmetric Dimension-SDF Bohm Optimization Model Case v1"
VARIANT = "formal count-scaled multiseed best-known search"
REPRESENTATIONS = ("dimension", "union_sdf")
COLORS = {"dimension": "#0072B2", "union_sdf": "#D55E00"}
LABELS = {"dimension": "Dimension", "union_sdf": "Flexible SDF"}
E_CHARGE = 1.602176634e-19
ARGON_ION_MASS = 6.63352146325368e-26

DEFAULT_DIMENSION_AGGREGATE = ROOT / "runs" / "icp_stage4_axisymmetric_dimension_r0_20_multiseed_v2"
DEFAULT_SDF_AGGREGATE = (
    ROOT / "runs" / "icp_stage4_axisymmetric_flexible_size_sdf_count_scaled_multiseed_v1"
)
DEFAULT_COMPARISON_RUN = ROOT / "runs" / "icp_stage4_axisymmetric_dimension_vs_sdf_r0_20_v2"
DEFAULT_DIMENSION_MODEL_RUN = ROOT / "runs" / "icp_stage4_axisymmetric_dimension_v4"
DEFAULT_SDF_MODEL_RUN = ROOT / "runs" / "icp_stage4_axisymmetric_neumann_v4"
DEFAULT_OUT_DIR = (
    ROOT
    / "reports"
    / "icp_conference_materials"
    / "axisymmetric_dimension_sdf_bohm_optimization_model_case_v1"
    / "formal_multiseed_optimization"
)


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


@dataclass(frozen=True)
class SourceRun:
    representation: str
    seed: int
    directory: Path
    cma_evaluations: int
    model_run: Path
    density_threshold: float
    wafer_layers: int
    radial_bins: int
    radial_binning: str
    objective_radial_range: tuple[float, float]

    @property
    def trials_path(self) -> Path:
        return self.directory / "cma_trials.csv"


@dataclass(frozen=True)
class AggregateBundle:
    representation: str
    root: Path
    summary: dict[str, Any]
    sources: tuple[SourceRun, ...]

    @property
    def total_evaluations(self) -> int:
        return sum(source.cma_evaluations for source in self.sources)

    @property
    def best(self) -> dict[str, Any]:
        return dict(self.summary["best"])


@dataclass(frozen=True)
class StreamSelection:
    rows: tuple[dict[str, Any], ...]
    display_x: np.ndarray
    running_best: np.ndarray
    transition_indices: tuple[int, ...]
    source_boundaries: tuple[dict[str, Any], ...]
    polish_seed_index: int
    polish_seed_error: float
    convergence_x: np.ndarray
    convergence_y: np.ndarray
    total_evaluations: int


@dataclass(frozen=True)
class PredictionAudit:
    max_abs_deviation_error: float
    max_relative_density_error: float
    max_relative_mean_flux_error: float
    final_abs_deviation_error: float
    final_relative_density_error: float
    final_relative_mean_flux_error: float


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension-aggregate", type=Path, default=DEFAULT_DIMENSION_AGGREGATE)
    parser.add_argument("--sdf-aggregate", type=Path, default=DEFAULT_SDF_AGGREGATE)
    parser.add_argument("--comparison-run", type=Path, default=DEFAULT_COMPARISON_RUN)
    parser.add_argument("--dimension-model-run", type=Path, default=DEFAULT_DIMENSION_MODEL_RUN)
    parser.add_argument("--sdf-model-run", type=Path, default=DEFAULT_SDF_MODEL_RUN)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--frames",
        type=int,
        default=300,
        help="Total frames per GIF. One frame is reserved for the aggregate L-BFGS best.",
    )
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--dpi", type=int, default=105)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help=(
            "Inference batch size. The formal histories were evaluated one candidate at a time; "
            "the default reproduces their stored metrics exactly."
        ),
    )
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="Keep rendered PNG frame directories after assembling the GIFs.",
    )
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"cannot write empty CSV: {path}")
    fieldnames: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(materialized)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve_recorded_path(raw: str, *, expected_leaf: str | None = None) -> Path:
    direct = Path(str(raw))
    if direct.exists():
        return direct.resolve()
    normalized = Path(str(raw).replace("\\", "/"))
    if normalized.exists():
        return normalized.resolve()
    windows = PureWindowsPath(str(raw))
    parts = list(windows.parts)
    candidates: list[Path] = []
    if "runs" in parts:
        candidates.append(ROOT.joinpath(*parts[parts.index("runs") :]))
    if len(parts) >= 2:
        candidates.append(ROOT / "runs" / parts[-2] / parts[-1])
    if expected_leaf:
        candidates.extend(
            path / expected_leaf
            for path in (ROOT / "runs").glob("*")
            if path.name in str(raw)
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"cannot resolve recorded path {raw!r}; tried {candidates}")


def _same_path(left: Path, right: Path) -> bool:
    return str(left.resolve()).casefold() == str(right.resolve()).casefold()


def _float(row: dict[str, Any], key: str) -> float:
    raw = row.get(key)
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"missing numeric field {key!r}")
    return float(raw)


def _integer(row: dict[str, Any], key: str) -> int:
    return int(float(row[key]))


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _discover_bundle(
    aggregate_root: Path,
    *,
    representation: str,
    model_run: Path,
) -> AggregateBundle:
    root = aggregate_root.resolve()
    summary = _read_json(root / "summary.json")
    if str(summary.get("representation")) != representation:
        raise ValueError(
            f"{root} representation={summary.get('representation')!r}, expected {representation!r}"
        )
    seeds = [int(value) for value in summary.get("seeds", [])]
    if not seeds:
        raise ValueError(f"aggregate summary has no seeds: {root / 'summary.json'}")
    seed_rows = _read_csv(root / "seed_candidates.csv")
    source_by_seed: dict[int, Path] = {}
    for row in seed_rows:
        seed = int(float(row["source_seed"]))
        source = _resolve_recorded_path(str(row["source_dir"]), expected_leaf=representation)
        previous = source_by_seed.setdefault(seed, source)
        if not _same_path(previous, source):
            raise ValueError(f"seed {seed} maps to multiple source directories: {previous}, {source}")
    if set(source_by_seed) != set(seeds):
        raise ValueError(f"aggregate/source seed mismatch: summary={seeds}, sources={sorted(source_by_seed)}")

    sources: list[SourceRun] = []
    common_contract: tuple[Any, ...] | None = None
    for seed in seeds:
        directory = source_by_seed[seed]
        source_summary = _read_json(directory / "summary.json")
        if str(source_summary.get("representation")) != representation:
            raise ValueError(f"source representation mismatch: {directory}")
        recorded_model = _resolve_recorded_path(str(source_summary["run_dir"]))
        if not _same_path(recorded_model, model_run):
            raise ValueError(
                f"source {directory} uses model {recorded_model}, expected {model_run.resolve()}"
            )
        objective_range = tuple(float(value) for value in source_summary["objective_radial_range"])
        if len(objective_range) != 2:
            raise ValueError(f"invalid objective range in {directory}: {objective_range}")
        contract = (
            float(source_summary["density_threshold"]),
            int(source_summary["wafer_layers"]),
            int(source_summary["radial_bins"]),
            str(source_summary["radial_binning"]),
            objective_range,
        )
        if common_contract is None:
            common_contract = contract
        elif contract != common_contract:
            raise ValueError(f"source objective contracts differ: {common_contract} vs {contract}")
        source = SourceRun(
            representation=representation,
            seed=seed,
            directory=directory,
            cma_evaluations=int(source_summary["cma_evaluations"]),
            model_run=model_run.resolve(),
            density_threshold=contract[0],
            wafer_layers=contract[1],
            radial_bins=contract[2],
            radial_binning=contract[3],
            objective_radial_range=contract[4],
        )
        if not source.trials_path.exists():
            raise FileNotFoundError(source.trials_path)
        sources.append(source)

    bundle = AggregateBundle(
        representation=representation,
        root=root,
        summary=summary,
        sources=tuple(sources),
    )
    declared_total = int(summary["total_cma_evaluations"])
    if bundle.total_evaluations != declared_total:
        raise ValueError(
            f"aggregate total mismatch: source sum={bundle.total_evaluations}, declared={declared_total}"
        )
    aggregate_contract = (
        tuple(float(value) for value in summary["objective_radial_range"]),
        int(summary["radial_bins"]),
        str(summary["radial_binning"]),
    )
    source_contract = (
        sources[0].objective_radial_range,
        sources[0].radial_bins,
        sources[0].radial_binning,
    )
    if aggregate_contract != source_contract:
        raise ValueError(f"aggregate/source objective mismatch: {aggregate_contract} vs {source_contract}")
    return bundle


def _source_offsets(bundle: AggregateBundle) -> tuple[dict[str, Any], ...]:
    offset = 0
    output: list[dict[str, Any]] = []
    for source in bundle.sources:
        output.append(
            {
                "seed": source.seed,
                "source_run": _repo_relative(source.directory),
                "global_start": offset + 1,
                "global_stop": offset + source.cma_evaluations,
                "cma_evaluations": source.cma_evaluations,
            }
        )
        offset += source.cma_evaluations
    return tuple(output)


def _iter_rows(bundle: AggregateBundle) -> Iterator[tuple[int, int, SourceRun, dict[str, str]]]:
    global_index = 0
    for source in bundle.sources:
        local_count = 0
        with source.trials_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                yield global_index, local_count, source, dict(row)
                global_index += 1
                local_count += 1
        if local_count != source.cma_evaluations:
            raise ValueError(
                f"{source.trials_path} row count={local_count}, expected={source.cma_evaluations}"
            )
    if global_index != bundle.total_evaluations:
        raise ValueError(f"streamed {global_index} rows, expected {bundle.total_evaluations}")


def _spread_indices(total: int, mandatory: set[int], count: int) -> list[int]:
    if total < 1:
        raise ValueError("total must be positive")
    selected = {int(value) for value in mandatory}
    selected.update((0, total - 1))
    if any(value < 0 or value >= total for value in selected):
        raise ValueError(f"mandatory index outside 0..{total - 1}")
    if len(selected) > count:
        raise ValueError(
            f"{len(selected)} mandatory CMA frames exceed requested capacity {count}; increase --frames"
        )
    while len(selected) < count:
        ordered = sorted(selected)
        gaps = [
            (right - left, left, right)
            for left, right in zip(ordered[:-1], ordered[1:], strict=True)
            if right - left > 1
        ]
        if not gaps:
            raise ValueError(f"cannot select {count} unique indices from {total} candidates")
        _, left, right = max(gaps, key=lambda item: (item[0], -item[1]))
        selected.add((left + right) // 2)
    return sorted(selected)


def _stream_select(bundle: AggregateBundle, *, cma_frames: int) -> StreamSelection:
    if cma_frames < 1:
        raise ValueError("at least one CMA frame is required")
    total = bundle.total_evaluations
    boundaries = _source_offsets(bundle)
    reasons: dict[int, set[str]] = {}
    for boundary in boundaries:
        start = int(boundary["global_start"]) - 1
        stop = int(boundary["global_stop"]) - 1
        reasons.setdefault(start, set()).add(f"source_start_seed_{boundary['seed']}")
        reasons.setdefault(stop, set()).add(f"source_end_seed_{boundary['seed']}")

    best = bundle.best
    polish_seed = int(float(best["source_seed"]))
    polish_source = _resolve_recorded_path(str(best["source_dir"]), expected_leaf=bundle.representation)
    polish_count = int(best["nncoil"])
    polish_target = float(best["cma_deviation_before_polish"])
    polish_index = -1
    polish_error = float("inf")

    transition_indices: list[int] = []
    transition_values: dict[int, float] = {}
    convergence_targets = set(
        int(value) for value in np.linspace(0, total - 1, min(1000, total), dtype=np.int64)
    )
    convergence_values: dict[int, float] = {}
    running = float("inf")
    for global_index, _, source, row in _iter_rows(bundle):
        feasible = _truthy(row.get("density_feasible"))
        deviation = _float(row, "bohm_max_deviation")
        if feasible and deviation < running - 1.0e-12:
            running = deviation
            transition_indices.append(global_index)
            transition_values[global_index] = running
            reasons.setdefault(global_index, set()).add("running_best_transition")
        if global_index in convergence_targets:
            convergence_values[global_index] = running
        if (
            source.seed == polish_seed
            and _same_path(source.directory, polish_source)
            and _integer(row, "nncoil") == polish_count
        ):
            error = abs(deviation - polish_target)
            if error < polish_error:
                polish_error = error
                polish_index = global_index
    if polish_index < 0 or polish_error > max(1.0e-8, abs(polish_target) * 1.0e-6):
        raise ValueError(
            f"could not identify polish source for {bundle.representation}: "
            f"target={polish_target}, closest_error={polish_error}"
        )
    reasons.setdefault(polish_index, set()).add("aggregate_polish_seed")

    mandatory = set(reasons)
    selected_indices = _spread_indices(total, mandatory, cma_frames)
    selected_set = set(selected_indices)
    selected_rows: dict[int, dict[str, Any]] = {}
    selected_running: dict[int, float] = {}
    running = float("inf")
    for global_index, local_index, source, row in _iter_rows(bundle):
        feasible = _truthy(row.get("density_feasible"))
        deviation = _float(row, "bohm_max_deviation")
        if feasible:
            running = min(running, deviation)
        if global_index not in selected_set:
            continue
        augmented: dict[str, Any] = dict(row)
        augmented.update(
            {
                "formal_global_evaluation": global_index + 1,
                "formal_source_evaluation": local_index + 1,
                "formal_source_seed": source.seed,
                "formal_source_run": _repo_relative(source.directory),
                "formal_selection_reasons": ";".join(sorted(reasons.get(global_index, {"coverage_sample"}))),
                "formal_running_best_dmax": running if np.isfinite(running) else "",
            }
        )
        selected_rows[global_index] = augmented
        selected_running[global_index] = running
    if set(selected_rows) != selected_set:
        raise ValueError(f"failed to recover selected source rows: {selected_set - set(selected_rows)}")

    for index, value in transition_values.items():
        convergence_values[index] = value
    convergence_order = sorted(convergence_values)
    convergence_x = np.asarray([index + 1 for index in convergence_order], dtype=np.int64)
    convergence_y = np.asarray([convergence_values[index] for index in convergence_order], dtype=np.float64)
    order = sorted(selected_rows)
    return StreamSelection(
        rows=tuple(selected_rows[index] for index in order),
        display_x=np.asarray([index + 1 for index in order], dtype=np.int64),
        running_best=np.asarray([selected_running[index] for index in order], dtype=np.float64),
        transition_indices=tuple(index + 1 for index in transition_indices),
        source_boundaries=boundaries,
        polish_seed_index=polish_index + 1,
        polish_seed_error=polish_error,
        convergence_x=convergence_x,
        convergence_y=convergence_y,
        total_evaluations=total,
    )


def _dataset_root(model_run: Path) -> Path:
    config = yaml.safe_load((model_run / "resolved_config.yaml").read_text(encoding="utf-8"))
    raw = Path(str(config["dataset"]["root"]))
    return raw.resolve() if raw.is_absolute() else (ROOT / raw).resolve()


def _surrogate(bundle: AggregateBundle, model_run: Path) -> RepresentationSurrogate:
    source = bundle.sources[0]
    return RepresentationSurrogate(
        representation=bundle.representation,
        run_dir=model_run.resolve(),
        dataset_root=_dataset_root(model_run.resolve()),
        protocol="structure_holdout",
        wafer_layers=source.wafer_layers,
    )


def _tensor(rows: list[dict[str, Any]], key: str, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(
        [_float(row, key) for row in rows], dtype=torch.float32, device=device
    )


def _row_sizes(row: dict[str, Any], count: int) -> list[float]:
    common = _float(row, "llcoil")
    output: list[float] = []
    for slot in range(1, count + 1):
        raw = row.get(f"coil_size_{slot:02d}")
        output.append(common if raw is None or str(raw).strip() == "" else float(raw))
    return output


def _append_aggregate_best(
    bundle: AggregateBundle,
    selection: StreamSelection,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    rows = [dict(row) for row in selection.rows]
    best = bundle.best
    final: dict[str, Any] = dict(best)
    final.update(
        {
            "stage": "aggregate_lbfgs_best",
            "formal_global_evaluation": selection.total_evaluations,
            "formal_source_evaluation": "",
            "formal_source_seed": int(float(best["source_seed"])),
            "formal_source_run": _repo_relative(
                _resolve_recorded_path(str(best["source_dir"]), expected_leaf=bundle.representation)
            ),
            "formal_selection_reasons": "aggregate_lbfgs_best",
            "formal_running_best_dmax": min(
                float(selection.running_best[-1]), float(best["bohm_max_deviation"])
            ),
        }
    )
    rows.append(final)
    display_x = np.concatenate(
        [selection.display_x, np.asarray([selection.total_evaluations], dtype=np.int64)]
    )
    running = np.concatenate(
        [
            selection.running_best,
            np.asarray(
                [min(float(selection.running_best[-1]), float(best["bohm_max_deviation"]))],
                dtype=np.float64,
            ),
        ]
    )
    return rows, display_x, running


def _predict_selected(
    bundle: AggregateBundle,
    surrogate: RepresentationSurrogate,
    rows: list[dict[str, Any]],
    *,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], PredictionAudit]:
    contract = bundle.sources[0]
    metric = BohmMetrics(
        surrogate,
        contract.radial_bins,
        radial_min=contract.objective_radial_range[0],
        radial_max=contract.objective_radial_range[1],
        radial_binning=contract.radial_binning,
    )
    profiles = np.empty((len(rows), contract.radial_bins), dtype=np.float64)
    deviations = np.empty(len(rows), dtype=np.float64)
    densities = np.empty(len(rows), dtype=np.float64)
    means = np.empty(len(rows), dtype=np.float64)
    for count in range(2, 7):
        indices = [index for index, row in enumerate(rows) if _integer(row, "nncoil") == count]
        for start in range(0, len(indices), int(batch_size)):
            batch_indices = indices[start : start + int(batch_size)]
            batch_rows = [rows[index] for index in batch_indices]
            decoded = {
                key: _tensor(batch_rows, key, surrogate.device)
                for key in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
            }
            with torch.no_grad():
                if bundle.representation == "dimension":
                    fields, _, _ = surrogate.predict(decoded, count=count)
                else:
                    centers = torch.stack(
                        [
                            _tensor(batch_rows, f"r_center_{slot:02d}", surrogate.device)
                            for slot in range(1, count + 1)
                        ],
                        dim=1,
                    )
                    heights = torch.stack(
                        [
                            _tensor(batch_rows, f"z_center_{slot:02d}", surrogate.device)
                            for slot in range(1, count + 1)
                        ],
                        dim=1,
                    )
                    sizes = torch.stack(
                        [
                            torch.as_tensor(
                                [_row_sizes(row, count)[slot - 1] for row in batch_rows],
                                dtype=torch.float32,
                                device=surrogate.device,
                            )
                            for slot in range(1, count + 1)
                        ],
                        dim=1,
                    )
                    mask, sdf = _sdf_variable_height(
                        surrogate, decoded, centers, heights, sizes=sizes
                    )
                    source_field = None
                    if surrogate.source_index is not None:
                        source_field = surrogate.source_from_centers(
                            decoded,
                            centers=centers,
                            heights=heights,
                            sizes=sizes,
                        )
                    fields, _, _ = surrogate.predict_from_sdf(
                        decoded,
                        count=count,
                        mask=mask,
                        sdf=sdf,
                        source=source_field,
                    )
                values = metric(fields)
            profiles[batch_indices] = values["bin_flux"].detach().cpu().numpy()
            deviations[batch_indices] = values["max_deviation"].detach().cpu().numpy()
            densities[batch_indices] = values["mean_density"].detach().cpu().numpy()
            means[batch_indices] = values["mean_flux"].detach().cpu().numpy()
            processed = min(start + len(batch_indices), len(indices))
            if processed == len(indices) or processed % 25 == 0:
                print(
                    f"{bundle.representation}: inferred {processed}/{len(indices)} "
                    f"candidates for N={count}",
                    flush=True,
                )

    stored_deviations = np.asarray([_float(row, "bohm_max_deviation") for row in rows])
    stored_densities = np.asarray([_float(row, "mean_density") for row in rows])
    stored_means = np.asarray([_float(row, "mean_bohm_flux") for row in rows])
    # Historical rows span runs produced at different times and exhibit small
    # floating-point/runtime drift when re-inferred.  Keep a tight bound that
    # still decisively catches the flexible-SDF common-size bug (~4e-2 Dmax).
    if not np.allclose(deviations, stored_deviations, rtol=7.5e-4, atol=5.0e-4):
        worst = int(np.argmax(np.abs(deviations - stored_deviations)))
        raise ValueError(
            f"{bundle.representation} Dmax re-inference audit failed at row {worst}: "
            f"inferred={deviations[worst]}, stored={stored_deviations[worst]}"
        )
    if not np.allclose(densities, stored_densities, rtol=7.5e-4, atol=1.0e10):
        worst = int(
            np.argmax(np.abs(densities - stored_densities) / np.maximum(np.abs(stored_densities), 1.0))
        )
        raise ValueError(
            f"{bundle.representation} density re-inference audit failed at row {worst}: "
            f"inferred={densities[worst]}, stored={stored_densities[worst]}"
        )
    if not np.allclose(means, stored_means, rtol=7.5e-4, atol=1.0e12):
        worst = int(np.argmax(np.abs(means - stored_means) / np.maximum(np.abs(stored_means), 1.0)))
        raise ValueError(
            f"{bundle.representation} mean-flux re-inference audit failed at row {worst}: "
            f"inferred={means[worst]}, stored={stored_means[worst]}"
        )
    if str(rows[-1].get("stage")) != "aggregate_lbfgs_best":
        raise ValueError("last prediction row must be the aggregate L-BFGS best")
    if not np.isclose(deviations[-1], stored_deviations[-1], rtol=2.0e-5, atol=2.0e-6):
        raise ValueError(
            f"{bundle.representation} aggregate-best Dmax does not reproduce exactly: "
            f"inferred={deviations[-1]}, stored={stored_deviations[-1]}"
        )
    if not np.isclose(densities[-1], stored_densities[-1], rtol=2.0e-5, atol=1.0e10):
        raise ValueError(
            f"{bundle.representation} aggregate-best density does not reproduce exactly: "
            f"inferred={densities[-1]}, stored={stored_densities[-1]}"
        )
    if not np.isclose(means[-1], stored_means[-1], rtol=2.0e-5, atol=1.0e12):
        raise ValueError(
            f"{bundle.representation} aggregate-best mean flux does not reproduce exactly: "
            f"inferred={means[-1]}, stored={stored_means[-1]}"
        )
    relative_density_error = np.abs(densities - stored_densities) / np.maximum(
        np.abs(stored_densities), 1.0
    )
    relative_mean_error = np.abs(means - stored_means) / np.maximum(
        np.abs(stored_means), 1.0
    )
    audit = PredictionAudit(
        max_abs_deviation_error=float(np.max(np.abs(deviations - stored_deviations))),
        max_relative_density_error=float(np.max(relative_density_error)),
        max_relative_mean_flux_error=float(np.max(relative_mean_error)),
        final_abs_deviation_error=float(abs(deviations[-1] - stored_deviations[-1])),
        final_relative_density_error=float(relative_density_error[-1]),
        final_relative_mean_flux_error=float(relative_mean_error[-1]),
    )
    return (
        {
            "radius": np.asarray(metric.radial_centers, dtype=np.float64),
            "profiles": profiles,
            "deviations": deviations,
            "densities": densities,
            "means": means,
        },
        audit,
    )


def _background(ax: plt.Axes, surrogate: RepresentationSurrogate) -> dict[str, float]:
    r_min, r_max = float(surrogate.r_np.min()), float(surrogate.r_np.max())
    z_min, z_max = float(surrogate.z_np.min()), float(surrogate.z_np.max())
    extent = [r_min, r_max, z_min, z_max]
    plasma = np.asarray(surrogate.plasma_np, dtype=float)
    wafer_band = np.asarray(surrogate.selector_np, dtype=float)
    wafer_columns = np.any(wafer_band > 0.5, axis=0)
    wafer_r_max = float(np.max(surrogate.r_np[0, wafer_columns]))
    wafer_surface_z = float(np.min(surrogate.z_np[wafer_band > 0.5]))
    ax.imshow(
        np.ma.masked_where(plasma <= 0.5, plasma),
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="Blues",
        vmin=0.0,
        vmax=1.6,
        alpha=0.38,
        interpolation="nearest",
    )
    ax.add_patch(
        Rectangle(
            (r_min, z_min),
            wafer_r_max - r_min,
            wafer_surface_z - z_min,
            facecolor="#737373",
            edgecolor="black",
            linewidth=0.8,
            alpha=0.65,
            zorder=2,
        )
    )
    ax.contour(
        surrogate.r_np,
        surrogate.z_np,
        plasma,
        levels=[0.5],
        colors="#4D4D4D",
        linewidths=1.1,
    )
    ax.imshow(
        np.ma.masked_where(wafer_band <= 0.5, wafer_band),
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="autumn",
        vmin=0.0,
        vmax=1.2,
        alpha=0.85,
        interpolation="nearest",
    )
    ax.set(
        xlim=(r_min, r_max),
        ylim=(z_min, z_max),
        xlabel=r"$r$ [cm]",
        ylabel=r"$z$ [cm]",
    )
    return {
        "r_min": r_min,
        "r_max": r_max,
        "z_min": z_min,
        "z_max": z_max,
        "wafer_r_max": wafer_r_max,
        "wafer_surface_z": wafer_surface_z,
    }


def _draw_coils(ax: plt.Axes, row: dict[str, Any]) -> list[Rectangle]:
    patches: list[Rectangle] = []
    count = _integer(row, "nncoil")
    for slot, size in enumerate(_row_sizes(row, count), start=1):
        center_r = _float(row, f"r_center_{slot:02d}")
        center_z = _float(row, f"z_center_{slot:02d}")
        patch = Rectangle(
            (center_r - 0.5 * size, center_z - 0.5 * size),
            size,
            size,
            facecolor="#D62728",
            edgecolor="black",
            linewidth=0.8,
            zorder=5,
        )
        ax.add_patch(patch)
        patches.append(patch)
    return patches


def _save_figure(fig: plt.Figure, stem: Path, *, dpi: int = 210) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for suffix in (".png", ".pdf", ".svg"):
        path = stem.with_suffix(suffix)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        outputs.append(path)
    plt.close(fig)
    return outputs


def _render_animation(
    *,
    bundle: AggregateBundle,
    surrogate: RepresentationSurrogate,
    rows: list[dict[str, Any]],
    display_x: np.ndarray,
    running_best: np.ndarray,
    prediction: dict[str, np.ndarray],
    selection: StreamSelection,
    out_dir: Path,
    profile_upper: float,
    loss_limits: tuple[float, float],
    fps: float,
    dpi: int,
    keep_frames: bool,
    audit: PredictionAudit,
) -> tuple[dict[str, Any], list[Path]]:
    representation = bundle.representation
    label = LABELS[representation]
    color = COLORS[representation]
    rep_dir = out_dir / representation
    rep_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = rep_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    # The loss panel is the original optimization history; re-inferred values
    # are used for the spatial/profile panel and recorded separately in the NPZ.
    selected_deviations = np.asarray(
        [_float(row, "bohm_max_deviation") for row in rows], dtype=float
    )
    selected_feasible = np.asarray([_truthy(row.get("density_feasible")) for row in rows], dtype=bool)
    selected_feasible[-1] = True

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.8), constrained_layout=True)
    ax_profile, ax_loss, ax_geometry = axes
    profile_line, = ax_profile.plot(
        prediction["radius"], prediction["profiles"][0] / 1.0e20, color=color, linewidth=2.3
    )
    mean_line = ax_profile.axhline(
        prediction["means"][0] / 1.0e20,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label="area-weighted mean",
    )
    profile_text = ax_profile.text(
        0.03,
        0.96,
        "",
        transform=ax_profile.transAxes,
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.88},
    )
    objective_range = bundle.sources[0].objective_radial_range
    ax_profile.set(
        xlim=objective_range,
        ylim=(0.0, profile_upper),
        xlabel=r"Wafer radius $r$ [cm]",
        ylabel=r"Bohm ion flux [$10^{20}$ m$^{-2}$ s$^{-1}$]",
        title="Wafer-near Bohm flux (10 layers, 200 bins)",
    )
    ax_profile.grid(alpha=0.22)
    ax_profile.legend(frameon=False, fontsize=8, loc="lower left")

    infeasible_scatter = ax_loss.scatter(
        [], [], s=11, alpha=0.30, color="#999999", label="infeasible"
    )
    feasible_scatter = ax_loss.scatter(
        [], [], s=12, alpha=0.48, color=color, label="feasible"
    )
    current_scatter = ax_loss.scatter(
        [], [], marker="X", s=70, color="#CC79A7", edgecolor="black", zorder=6
    )
    best_line, = ax_loss.plot([], [], color="#009E73", linewidth=2.1, label="best feasible")
    for boundary in selection.source_boundaries[1:]:
        ax_loss.axvline(
            int(boundary["global_start"]), color="#666666", linewidth=0.7, linestyle=":", alpha=0.65
        )
    loss_text = ax_loss.text(
        0.98,
        0.96,
        "",
        transform=ax_loss.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.88},
    )
    ax_loss.set_yscale("log")
    ax_loss.set(
        xlim=(1, selection.total_evaluations),
        ylim=loss_limits,
        xlabel="Cumulative CMA-ES evaluation (seeds concatenated)",
        ylabel=r"Maximum local deviation $D_{max}$ (log)",
        title=f"Formal multiseed search: {selection.total_evaluations:,} evaluations",
    )
    ax_loss.grid(which="both", alpha=0.22)
    ax_loss.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax_loss.text(
        0.98,
        0.02,
        "Unequal formal budgets; ICP validation pending",
        transform=ax_loss.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color="#444444",
    )

    _background(ax_geometry, surrogate)
    ax_geometry.set_title("Chamber, wafer and candidate coils")
    ax_geometry.legend(
        handles=[
            Patch(facecolor="#9ECAE1", edgecolor="#4D4D4D", label="plasma / chamber"),
            Patch(facecolor="#737373", edgecolor="black", label="wafer"),
            Patch(facecolor="#FFB000", edgecolor="none", label="wafer-near band"),
            Patch(facecolor="#D62728", edgecolor="black", label="coils"),
        ],
        frameon=False,
        fontsize=7.3,
        loc="lower right",
    )
    geometry_text = ax_geometry.text(
        0.03,
        0.97,
        "",
        transform=ax_geometry.transAxes,
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.88},
    )
    title = fig.suptitle("", fontsize=12.0)
    coil_patches: list[Rectangle] = []

    def update(index: int) -> None:
        row = rows[index]
        profile_line.set_ydata(prediction["profiles"][index] / 1.0e20)
        mean = prediction["means"][index] / 1.0e20
        mean_line.set_ydata([mean, mean])
        profile_text.set_text(
            f"$D_{{max}}$: {100.0 * prediction['deviations'][index]:.2f}%\n"
            f"mean density: {prediction['densities'][index] / 1.0e17:.2f} x 1e17 m^-3"
        )
        upto = index + 1
        x = display_x[:upto]
        feasible = selected_feasible[:upto]
        infeasible_scatter.set_offsets(
            np.column_stack([x[~feasible], selected_deviations[:upto][~feasible]])
            if np.any(~feasible)
            else np.empty((0, 2))
        )
        feasible_scatter.set_offsets(
            np.column_stack([x[feasible], selected_deviations[:upto][feasible]])
            if np.any(feasible)
            else np.empty((0, 2))
        )
        current_scatter.set_offsets([[display_x[index], selected_deviations[index]]])
        finite = np.isfinite(running_best[:upto])
        best_line.set_data(x[finite], running_best[:upto][finite])
        current_best = float(running_best[index]) if np.isfinite(running_best[index]) else float("nan")
        loss_text.set_text(
            f"current $D_{{max}}$: {selected_deviations[index]:.4f}\n"
            f"best feasible: {current_best:.4f}"
        )
        for patch in coil_patches:
            patch.remove()
        coil_patches.clear()
        coil_patches.extend(_draw_coils(ax_geometry, row))
        count = _integer(row, "nncoil")
        sizes = _row_sizes(row, count)
        geometry_text.set_text(
            f"N={count}, seed={row['formal_source_seed']}\n"
            f"height span={_float(row, 'height_span'):.3f}, size span={max(sizes)-min(sizes):.3f}\n"
            f"PP={_float(row, 'pp'):.0f}, PP0={_float(row, 'pp0'):.4f}"
        )
        stage = (
            "aggregate L-BFGS best"
            if str(row.get("stage")) == "aggregate_lbfgs_best"
            else str(row.get("formal_selection_reasons", "coverage sample")).replace(";", ", ")
        )
        title.set_text(
            f"{MODEL_CASE} | {label} formal multiseed | {index + 1}/{len(rows)} | {stage}"
        )

    frame_paths: list[Path] = []
    for index in range(len(rows)):
        update(index)
        frame_path = frames_dir / f"frame_{index + 1:04d}.png"
        # A fixed canvas is required for a stable GIF.  A tight bounding box can
        # change by a few pixels when the title or annotation text changes.
        fig.savefig(frame_path, dpi=int(dpi), facecolor="white")
        frame_paths.append(frame_path)
        if index == 0 or (index + 1) % 50 == 0:
            print(f"{representation}: rendered {index + 1}/{len(rows)}", flush=True)

    update(len(rows) - 1)
    stem = rep_dir / f"{representation}_conference_layout"
    static_outputs: list[Path] = []
    for suffix in (".png", ".pdf", ".svg"):
        path = stem.with_suffix(suffix)
        fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
        static_outputs.append(path)
    plt.close(fig)

    gif_path = rep_dir / f"{representation}_optimization_animation.gif"
    duration_ms = max(20, int(round(1000.0 / float(fps))))
    with Image.open(frame_paths[0]) as raw:
        first = raw.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)

    def remaining_frames() -> Iterator[Image.Image]:
        for path in frame_paths[1:]:
            with Image.open(path) as raw:
                yield raw.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)

    durations = [duration_ms] * (len(frame_paths) - 1) + [1800]
    first.save(
        gif_path,
        save_all=True,
        append_images=remaining_frames(),
        duration=durations,
        optimize=False,
        disposal=2,
    )
    if not keep_frames:
        shutil.rmtree(frames_dir)

    metadata = {
        "model_case": MODEL_CASE,
        "variant": VARIANT,
        "representation": representation,
        "aggregate_run": _repo_relative(bundle.root),
        "model_run": _repo_relative(bundle.sources[0].model_run),
        "source_order": list(selection.source_boundaries),
        "ordering": "source seeds concatenated in aggregate summary order; rows remain in source CSV order",
        "unequal_budget_notice": "Dimension and Flexible SDF use different formal search budgets",
        "total_cma_evaluations": selection.total_evaluations,
        "sampled_cma_frames": len(rows) - 1,
        "running_best_transition_count": len(selection.transition_indices),
        "running_best_transition_evaluations": list(selection.transition_indices),
        "polish_seed_evaluation": selection.polish_seed_index,
        "polish_seed_match_abs_error": selection.polish_seed_error,
        "final_frame": "aggregate L-BFGS best candidate",
        "frame_count": len(rows),
        "fps": float(fps),
        "playback_duration_seconds": (len(rows) - 1) / float(fps) + 1.8,
        "shared_profile_ylim_scaled_1e20": [0.0, profile_upper],
        "shared_dmax_ylim": list(loss_limits),
        "radial_range": list(bundle.sources[0].objective_radial_range),
        "radial_bins": bundle.sources[0].radial_bins,
        "radial_binning": bundle.sources[0].radial_binning,
        "wafer_layers": bundle.sources[0].wafer_layers,
        "density_threshold": bundle.sources[0].density_threshold,
        "reinference_validation": audit.__dict__,
        "gif": _repo_relative(gif_path),
        "static_outputs": [_repo_relative(path) for path in static_outputs],
        "validation_status": "surrogate_only_pending_high_fidelity_icp",
    }
    metadata_path = rep_dir / "animation_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata, [gif_path, *static_outputs, metadata_path]


def _profile_columns(rows: list[dict[str, str]]) -> tuple[str, str]:
    if not rows:
        raise ValueError("comparison profile CSV is empty")
    columns = set(rows[0])
    for prefix in ("flexible_sdf", "sdf", "union_sdf"):
        flux = f"{prefix}_bohm_flux"
        deviation = f"{prefix}_deviation_percent"
        if flux in columns and deviation in columns:
            return flux, deviation
    raise ValueError(f"cannot resolve flexible-SDF columns from {sorted(columns)}")


def _comparison_assets(
    *,
    comparison_run: Path,
    bundles: dict[str, AggregateBundle],
    surrogates: dict[str, RepresentationSurrogate],
    selections: dict[str, StreamSelection],
    out_dir: Path,
) -> list[Path]:
    outputs: list[Path] = []
    profile_rows = _read_csv(comparison_run / "best_1d_bohm_profile_comparison.csv")
    sdf_flux_column, sdf_deviation_column = _profile_columns(profile_rows)
    radius = np.asarray([float(row["radius"]) for row in profile_rows], dtype=np.float64)
    dimension_deviation = np.asarray(
        [float(row["dimension_deviation_percent"]) for row in profile_rows], dtype=np.float64
    )
    sdf_deviation = np.asarray(
        [float(row[sdf_deviation_column]) for row in profile_rows], dtype=np.float64
    )
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    ax.plot(
        radius,
        dimension_deviation,
        linewidth=2.6,
        color=COLORS["dimension"],
        label=(
            f"Dimension: Dmax={100.0 * float(bundles['dimension'].best['bohm_max_deviation']):.2f}%"
        ),
    )
    ax.plot(
        radius,
        sdf_deviation,
        linewidth=2.6,
        color=COLORS["union_sdf"],
        label=(
            f"Flexible SDF: Dmax={100.0 * float(bundles['union_sdf'].best['bohm_max_deviation']):.2f}%"
        ),
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.1, label="area-weighted mean")
    ax.set(
        xlim=bundles["dimension"].sources[0].objective_radial_range,
        xlabel=r"Wafer radius $r$ [cm]",
        ylabel="Deviation from area-weighted mean [%]",
        title="Formal best-known predicted wafer-near Bohm-flux profiles",
    )
    ax.grid(alpha=0.24)
    ax.legend(frameon=False)
    ax.text(
        0.02,
        0.02,
        "Unequal formal search budgets; surrogate predictions; ICP validation pending",
        transform=ax.transAxes,
        fontsize=8.3,
        va="bottom",
    )
    outputs.extend(_save_figure(fig, out_dir / "best_bohm_profile_dimension_vs_sdf"))

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)
    for representation in REPRESENTATIONS:
        rows = _read_csv(bundles[representation].root / "best_by_coil_count.csv")
        counts = [_integer(row, "nncoil") for row in rows]
        axes[0].plot(
            counts,
            [100.0 * _float(row, "bohm_max_deviation") for row in rows],
            "o-",
            linewidth=2.1,
            color=COLORS[representation],
            label=LABELS[representation],
        )
        axes[1].plot(
            counts,
            [_float(row, "mean_density") / 1.0e17 for row in rows],
            "o-",
            linewidth=2.1,
            color=COLORS[representation],
            label=LABELS[representation],
        )
    axes[0].set(
        xlabel="Active coil count",
        ylabel="Maximum local deviation [%]",
        title="Formal best-known result by coil count",
        xticks=range(2, 7),
    )
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="density threshold")
    axes[1].set(
        xlabel="Active coil count",
        ylabel=r"Mean density [$10^{17}$ m$^{-3}$]",
        title="Density feasibility",
        xticks=range(2, 7),
    )
    for ax in axes:
        ax.grid(alpha=0.24)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Count-scaled multiseed optimization (budgets differ by representation)", fontsize=11.5)
    outputs.extend(_save_figure(fig, out_dir / "coil_count_optimization_comparison"))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), constrained_layout=True)
    for ax, representation in zip(axes, REPRESENTATIONS, strict=True):
        _background(ax, surrogates[representation])
        best = bundles[representation].best
        _draw_coils(ax, best)
        count = int(best["nncoil"])
        size_span = max(_row_sizes(best, count)) - min(_row_sizes(best, count))
        ax.set_title(
            f"{LABELS[representation]} best: N={count}, "
            f"Dmax={100.0 * float(best['bohm_max_deviation']):.2f}%, size span={size_span:.3f}"
        )
    fig.suptitle("Formal aggregate best coil layouts (surrogate candidates)", fontsize=11.5)
    outputs.extend(_save_figure(fig, out_dir / "best_coil_layout_dimension_vs_sdf"))

    fig, ax = plt.subplots(figsize=(9.2, 5.2), constrained_layout=True)
    for representation in REPRESENTATIONS:
        selection = selections[representation]
        finite = np.isfinite(selection.convergence_y)
        x = selection.convergence_x[finite]
        y = 100.0 * selection.convergence_y[finite]
        final = 100.0 * float(bundles[representation].best["bohm_max_deviation"])
        x = np.concatenate([x, np.asarray([selection.total_evaluations])])
        y = np.concatenate([y, np.asarray([final])])
        ax.plot(
            x,
            y,
            linewidth=2.2,
            color=COLORS[representation],
            label=f"{LABELS[representation]} ({selection.total_evaluations:,} CMA eval)",
        )
        for boundary in selection.source_boundaries[1:]:
            ax.axvline(
                int(boundary["global_start"]),
                color=COLORS[representation],
                linewidth=0.65,
                linestyle=":",
                alpha=0.40,
            )
    ax.set(
        xlabel="Cumulative CMA-ES evaluation (log scale; source seeds concatenated)",
        ylabel="Best feasible maximum deviation [%]",
        title="Formal multiseed convergence and aggregate L-BFGS best",
    )
    ax.set_xscale("log")
    ax.set_xlim(1, max(selection.total_evaluations for selection in selections.values()))
    ax.grid(alpha=0.24)
    ax.legend(frameon=False)
    ax.text(
        0.98,
        0.96,
        "Search budgets are intentionally unequal\nand scale with representation complexity.",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#aaaaaa", "alpha": 0.9},
    )
    outputs.extend(_save_figure(fig, out_dir / "optimization_convergence_dimension_vs_sdf"))

    # Validate that the comparison CSV itself refers to the same formal aggregate values.
    dimension_peak = float(np.max(np.abs(dimension_deviation))) / 100.0
    sdf_peak = float(np.max(np.abs(sdf_deviation))) / 100.0
    if not np.isclose(
        dimension_peak,
        float(bundles["dimension"].best["bohm_max_deviation"]),
        rtol=2.0e-5,
        atol=2.0e-6,
    ):
        raise ValueError("comparison profile does not match dimension aggregate Dmax")
    if not np.isclose(
        sdf_peak,
        float(bundles["union_sdf"].best["bohm_max_deviation"]),
        rtol=2.0e-5,
        atol=2.0e-6,
    ):
        raise ValueError("comparison profile does not match flexible-SDF aggregate Dmax")
    if sdf_flux_column not in profile_rows[0]:
        raise AssertionError("resolved SDF physical-flux column disappeared")
    return outputs


def _formal_problem_assets(
    *,
    sdf_bundle: AggregateBundle,
    sdf_surrogate: RepresentationSurrogate,
    out_dir: Path,
) -> tuple[list[Path], Path]:
    problem_dir = out_dir / "problem_setup"
    problem_dir.mkdir(parents=True, exist_ok=True)
    best = sdf_bundle.best
    profile_rows = _read_csv(sdf_bundle.root / "best_wafer_bohm_profile.csv")
    radius = np.asarray([float(row["radius"]) for row in profile_rows], dtype=np.float64)
    profile = np.asarray([float(row["bohm_flux"]) for row in profile_rows], dtype=np.float64)
    normalized = np.asarray(
        [float(row["normalized_bohm_flux"]) for row in profile_rows], dtype=np.float64
    )
    deviation = 100.0 * (normalized - 1.0)
    worst = int(np.argmax(np.abs(deviation)))

    fig = plt.figure(figsize=(13.2, 6.2))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.18], wspace=0.24)
    ax_device = fig.add_subplot(outer[0, 0])
    right = outer[0, 1].subgridspec(2, 1, height_ratios=[1.06, 0.94], hspace=0.34)
    ax_profile = fig.add_subplot(right[0, 0])
    ax_formula = fig.add_subplot(right[1, 0])
    geometry = _background(ax_device, sdf_surrogate)
    _draw_coils(ax_device, best)
    count = int(best["nncoil"])
    centres = np.asarray(
        [
            [_float(best, f"r_center_{slot:02d}"), _float(best, f"z_center_{slot:02d}")]
            for slot in range(1, count + 1)
        ]
    )
    ax_device.plot(
        centres[:, 0], centres[:, 1], color="#D62728", linewidth=1.1, alpha=0.8, zorder=4
    )
    band_top = float(
        np.max(sdf_surrogate.z_np[np.asarray(sdf_surrogate.selector_np, dtype=bool)])
    )
    ax_device.annotate(
        "Wafer-near evaluation region\n10 axial layers, 200 uniform-radius bins",
        xy=(0.58 * geometry["wafer_r_max"], 0.5 * (geometry["wafer_surface_z"] + band_top)),
        xytext=(15.3, 5.4),
        ha="center",
        fontsize=9.0,
        arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": "#777777", "alpha": 0.94},
    )
    ax_device.set_title("Axisymmetric ICP chamber and formal flexible-SDF optimum")
    ax_device.legend(
        handles=[
            Patch(facecolor="#9ECAE1", edgecolor="#4D4D4D", label="plasma / chamber"),
            Patch(facecolor="#737373", edgecolor="black", label="wafer"),
            Patch(facecolor="#FFB000", label="evaluation region"),
            Patch(facecolor="#D62728", edgecolor="black", label="optimized coils"),
        ],
        loc="lower right",
        frameon=True,
        framealpha=0.95,
    )

    ax_profile.plot(radius, profile / 1.0e20, color=COLORS["union_sdf"], linewidth=2.5)
    ax_profile.axhline(
        float(best["mean_bohm_flux"]) / 1.0e20,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="area-weighted mean",
    )
    ax_profile.scatter(
        [radius[worst]],
        [profile[worst] / 1.0e20],
        marker="X",
        s=75,
        color="#CC79A7",
        edgecolor="black",
        zorder=5,
        label="maximum local deviation",
    )
    ax_profile.set(
        xlim=sdf_bundle.sources[0].objective_radial_range,
        xlabel=r"Wafer radius $r$ [cm]",
        ylabel=r"Bohm ion flux [$10^{20}$ m$^{-2}$ s$^{-1}$]",
        title="Formal aggregate-best predicted Bohm-flux distribution",
    )
    profile_min = float(np.min(profile / 1.0e20))
    profile_max = float(np.max(profile / 1.0e20))
    profile_pad = max(0.05, 0.18 * (profile_max - profile_min))
    ax_profile.set_ylim(profile_min - profile_pad, profile_max + profile_pad)
    ax_profile.grid(alpha=0.24)
    ax_profile.legend(frameon=False, loc="lower center")
    ax_profile.text(
        0.02,
        0.96,
        f"$D_{{max}}={100.0 * float(best['bohm_max_deviation']):.2f}$%\n"
        + rf"$\langle n\rangle_W={float(best['mean_density']) / 1.0e17:.3f}\times10^{{17}}$ m$^{{-3}}$",
        transform=ax_profile.transAxes,
        va="top",
        fontsize=9.2,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#999999", "alpha": 0.94},
    )

    ax_formula.axis("off")
    formula = (
        r"$\Gamma_B(r,z)=n_i(r,z)\sqrt{eT_e(r,z)/m_{\mathrm{Ar}^+}}$"
        "\n\n"
        r"$\overline{\Gamma}_{B,k}=\frac{\sum_{(r,z)\in W_k}r\Gamma_B}{\sum_{(r,z)\in W_k}r},\qquad "
        r"D_{max}=\max_k\left|\overline{\Gamma}_{B,k}/\langle\overline{\Gamma}_B\rangle-1\right|$"
        "\n\n"
        r"$\min_{\theta}\;D_{max}(\theta)\quad\mathrm{s.t.}\quad\langle n\rangle_W\geq10^{17}\;\mathrm{m}^{-3}$"
    )
    ax_formula.text(
        0.5,
        0.60,
        formula,
        ha="center",
        va="center",
        fontsize=11.6,
        bbox={"boxstyle": "round,pad=0.55", "fc": "#f7f7f7", "ec": "#7f7f7f"},
    )
    fig.suptitle("Formal axisymmetric ICP optimization for uniform wafer-near Bohm flux", fontsize=14.5)
    fig.text(
        0.70,
        0.025,
        "Dimension: equal spacing, height and size.  Flexible SDF: unequal spacing plus bounded "
        "height and size slopes.\nFormal best-known budgets differ; both outputs remain surrogate predictions.",
        ha="center",
        va="bottom",
        fontsize=9.0,
    )
    fig.subplots_adjust(top=0.91, bottom=0.16)
    outputs = _save_figure(
        fig, problem_dir / "icp_bohm_optimization_problem_setup", dpi=240
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), constrained_layout=True)
    cards = [
        (
            "1. Local Bohm flux",
            r"$\Gamma_B=n_i c_s$" + "\n" + r"$c_s=\sqrt{eT_e/m_{\mathrm{Ar}^+}}$",
            "Ion density and electron temperature\nfrom the frozen axisymmetric surrogate",
        ),
        (
            "2. Full-radius distribution",
            r"$\overline{\Gamma}_{B,k}=\frac{\sum_{W_k}r\Gamma_B}{\sum_{W_k}r}$"
            + "\n"
            + r"$D_{max}=\max_k|\overline{\Gamma}_{B,k}/\langle\overline{\Gamma}_B\rangle-1|$",
            "r=0-20 cm, 10 axial layers\n200 uniform-radius bins",
        ),
        (
            "3. Density-constrained search",
            r"$\min_{\theta}\;D_{max}(\theta)$"
            + "\n"
            + r"$\langle n\rangle_W\geq10^{17}\;\mathrm{m}^{-3}$",
            "CMA-ES multiseed search\nfollowed by L-BFGS polish",
        ),
    ]
    for index, (title, equation, note) in enumerate(cards):
        axis = axes[index]
        axis.axis("off")
        axis.text(0.5, 0.87, title, ha="center", va="center", fontsize=13.0, weight="bold")
        axis.text(
            0.5,
            0.53,
            equation,
            ha="center",
            va="center",
            fontsize=13.5 if index != 1 else 11.5,
            bbox={
                "boxstyle": "round,pad=0.6",
                "fc": ("#e8f3f8", "#fff3d6", "#f3eaf6")[index],
                "ec": "#777777",
            },
        )
        axis.text(0.5, 0.16, note, ha="center", va="center", fontsize=10.0)
        if index < 2:
            axis.annotate(
                "",
                xy=(1.08, 0.52),
                xytext=(0.93, 0.52),
                xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": "#444444"},
                annotation_clip=False,
            )
    fig.suptitle("Formal Bohm-flux objective used for ICP surrogate optimization", fontsize=14.5)
    outputs.extend(
        _save_figure(fig, problem_dir / "icp_bohm_objective_definition", dpi=240)
    )

    metadata = {
        "model_case": MODEL_CASE,
        "variant": VARIANT,
        "illustrated_candidate": {
            "aggregate_run": _repo_relative(sdf_bundle.root),
            "representation": "union_sdf",
            "source_seed": int(float(best["source_seed"])),
            "candidate_id": int(best["candidate_id"]),
            "coil_count": int(best["nncoil"]),
            "bohm_max_deviation": float(best["bohm_max_deviation"]),
            "mean_density": float(best["mean_density"]),
        },
        "contract": {
            "wafer_layers": sdf_bundle.sources[0].wafer_layers,
            "radial_bins": sdf_bundle.sources[0].radial_bins,
            "radial_binning": sdf_bundle.sources[0].radial_binning,
            "radial_range": list(sdf_bundle.sources[0].objective_radial_range),
            "density_threshold": sdf_bundle.sources[0].density_threshold,
            "bohm_flux": "Gamma_B = ni * sqrt(e * Te / m_Ar+)",
            "e_charge_C": E_CHARGE,
            "argon_ion_mass_kg": ARGON_ION_MASS,
        },
        "output_files": [_repo_relative(path) for path in outputs],
        "validation_status": "surrogate_only_pending_high_fidelity_icp",
    }
    metadata_path = problem_dir / "problem_setup_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return outputs, metadata_path


def _manifest_best(bundle: AggregateBundle) -> dict[str, Any]:
    best = dict(bundle.best)
    best["source_seed"] = int(float(best["source_seed"]))
    best["source_dir"] = _repo_relative(
        _resolve_recorded_path(str(best["source_dir"]), expected_leaf=bundle.representation)
    )
    return best


def _write_report(
    *,
    out_dir: Path,
    bundles: dict[str, AggregateBundle],
    animation_metadata: dict[str, dict[str, Any]],
    comparison_run: Path,
) -> Path:
    dimension = bundles["dimension"].best
    sdf = bundles["union_sdf"].best
    reduction = 100.0 * (
        float(dimension["bohm_max_deviation"]) - float(sdf["bohm_max_deviation"])
    ) / float(dimension["bohm_max_deviation"])
    index_path = out_dir / "index.md"
    report = f"""# {MODEL_CASE}: Formal Multiseed Optimization

ICP学会本番用の正式なbest-known最適化パッケージです。Dimensionは2 seed・
{bundles['dimension'].total_evaluations:,} CMA-ES評価、Flexible SDFは3 seed・count-scaled
{bundles['union_sdf'].total_evaluations:,} CMA-ES評価を集約しています。探索予算が異なるため、
これは各表現で到達した最良候補の提示であり、表現方式だけの公平な効果比較ではありません。
同一予算の比較には[33,600評価/表現の公平比較](../optimization_animation_v1/index.md)を使用してください。

## 学会用アニメーション

| 表現 | GIF | 最終フレーム静止画 | フレーム |
|---|---|---|---:|
| Dimension | [GIF](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) / [PDF](dimension/dimension_conference_layout.pdf) / [SVG](dimension/dimension_conference_layout.svg) | {animation_metadata['dimension']['frame_count']} |
| Flexible SDF | [GIF](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) / [PDF](union_sdf/union_sdf_conference_layout.pdf) / [SVG](union_sdf/union_sdf_conference_layout.svg) | {animation_metadata['union_sdf']['frame_count']} |

各GIFはseedを集約順に連結したCMA-ES履歴から、探索範囲を代表する候補、累積最良値の更新点、
各source境界、L-BFGSに渡した候補を保持して抽出し、最終フレームに集約後のL-BFGS最良解を表示します。
最終フレームは1.8秒保持します。

## 比較図

- [最良Bohmフラックス偏差分布](best_bohm_profile_dimension_vs_sdf.png) / [PDF](best_bohm_profile_dimension_vs_sdf.pdf) / [SVG](best_bohm_profile_dimension_vs_sdf.svg)
- [コイル数別の最適化結果](coil_count_optimization_comparison.png) / [PDF](coil_count_optimization_comparison.pdf) / [SVG](coil_count_optimization_comparison.svg)
- [最良コイル配置](best_coil_layout_dimension_vs_sdf.png) / [PDF](best_coil_layout_dimension_vs_sdf.pdf) / [SVG](best_coil_layout_dimension_vs_sdf.svg)
- [マルチシード累積収束](optimization_convergence_dimension_vs_sdf.png) / [PDF](optimization_convergence_dimension_vs_sdf.pdf) / [SVG](optimization_convergence_dimension_vs_sdf.svg)
- [正式問題設定](problem_setup/icp_bohm_optimization_problem_setup.png) / [PDF](problem_setup/icp_bohm_optimization_problem_setup.pdf) / [SVG](problem_setup/icp_bohm_optimization_problem_setup.svg)
- [Bohm目的関数定義](problem_setup/icp_bohm_objective_definition.png) / [PDF](problem_setup/icp_bohm_objective_definition.pdf) / [SVG](problem_setup/icp_bohm_objective_definition.svg)

## 正式なsurrogate最良結果

| 表現 | seed | コイル数 | 最大局所偏差 | 平均密度 [m^-3] | CMA-ES評価数 |
|---|---:|---:|---:|---:|---:|
| Dimension | {int(float(dimension['source_seed']))} | {int(dimension['nncoil'])} | {100.0 * float(dimension['bohm_max_deviation']):.4f}% | {float(dimension['mean_density']):.6e} | {bundles['dimension'].total_evaluations:,} |
| Flexible SDF | {int(float(sdf['source_seed']))} | {int(sdf['nncoil'])} | {100.0 * float(sdf['bohm_max_deviation']):.4f}% | {float(sdf['mean_density']):.6e} | {bundles['union_sdf'].total_evaluations:,} |

formal best-known候補ではFlexible SDFの最大局所偏差がDimensionより{reduction:.2f}%低下しています。
ただしこの差には、SDF側の可変設計次元、count-scaled探索予算、seed数の差も含まれます。

## 目的関数と検証状態

- wafer近傍10 axial layers、`r=0--20 cm`、200 uniform-radius bins
- `Dmax = max |local area-weighted Bohm flux / global area-weighted mean - 1|`
- 平均密度制約: `>= 1e17 m^-3`
- CMA-ES multiseed探索後にL-BFGS（beta 30 -> 60）でpolish
- Flexible SDFの推論と描画には`coil_size_01...05`を個別に使用
- ここに示す値はsurrogate予測。高忠実度ICP solverによる検証は未実施

## 再現情報

- [機械可読manifest](manifest.json)
- [Dimension抽出候補](dimension_animation_candidates.csv) / [再推論profile](dimension_animation_profiles.npz)
- [Flexible SDF抽出候補](union_sdf_animation_candidates.csv) / [再推論profile](union_sdf_animation_profiles.npz)
- [正式Dimension集約run](../../../../{_repo_relative(bundles['dimension'].root)}/index.md)
- [正式Flexible SDF集約run](../../../../{_repo_relative(bundles['union_sdf'].root)}/index.md)
- [正式比較run](../../../../{_repo_relative(comparison_run)}/index.md)
- generator: [`scripts/build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py`](../../../../scripts/build_icp_axisymmetric_bohm_formal_multiseed_conference_v1.py)
"""
    index_path.write_text(report, encoding="utf-8")
    return index_path


def _asset_record(path: Path) -> dict[str, Any]:
    return {
        "path": _repo_relative(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _write_manifest(
    *,
    out_dir: Path,
    bundles: dict[str, AggregateBundle],
    comparison_run: Path,
    model_runs: dict[str, Path],
    selections: dict[str, StreamSelection],
    animation_metadata: dict[str, dict[str, Any]],
    generated_files: Iterable[Path],
) -> Path:
    unique_files = sorted(
        {path.resolve() for path in generated_files if path.exists()},
        key=lambda path: path.as_posix(),
    )
    dimension_contract = bundles["dimension"].sources[0]
    sdf_contract = bundles["union_sdf"].sources[0]
    if (
        dimension_contract.wafer_layers,
        dimension_contract.radial_bins,
        dimension_contract.radial_binning,
        dimension_contract.objective_radial_range,
        dimension_contract.density_threshold,
    ) != (
        sdf_contract.wafer_layers,
        sdf_contract.radial_bins,
        sdf_contract.radial_binning,
        sdf_contract.objective_radial_range,
        sdf_contract.density_threshold,
    ):
        raise ValueError("formal Dimension and Flexible-SDF objective contracts differ")
    searches: dict[str, Any] = {}
    for representation in REPRESENTATIONS:
        bundle = bundles[representation]
        selection = selections[representation]
        searches[representation] = {
            "aggregate_run": _repo_relative(bundle.root),
            "model_run": _repo_relative(model_runs[representation]),
            "seeds": [source.seed for source in bundle.sources],
            "total_cma_evaluations": bundle.total_evaluations,
            "source_order": list(selection.source_boundaries),
            "history_ordering": (
                "source seeds concatenated in aggregate summary order; "
                "rows remain in each source cma_trials.csv order"
            ),
            "sampled_cma_frames": len(selection.rows),
            "running_best_transition_count": len(selection.transition_indices),
            "polish_seed_global_evaluation": selection.polish_seed_index,
            "best": _manifest_best(bundle),
        }
    manifest = {
        "model_case": MODEL_CASE,
        "variant": VARIANT,
        "role": "formal_best_known_multiseed",
        "budget_comparability": "unequal_count_scaled_not_representation_only_fair",
        "equal_budget_fair_reference": {
            "entry": _repo_relative(out_dir.parent / "optimization_animation_v1" / "index.md"),
            "manifest": _repo_relative(out_dir.parent / "optimization_animation_v1" / "manifest.json"),
            "cma_evaluations_per_representation": 33600,
        },
        "generator": _repo_relative(Path(__file__)),
        "comparison_run": _repo_relative(comparison_run),
        "formal_searches": searches,
        "objective_contract": {
            "wafer_layers": dimension_contract.wafer_layers,
            "radial_bins": dimension_contract.radial_bins,
            "radial_binning": dimension_contract.radial_binning,
            "radial_range_cm": list(dimension_contract.objective_radial_range),
            "density_threshold_m3": dimension_contract.density_threshold,
            "feasible_rank": "exact maximum local deviation Dmax",
            "bohm_flux": "Gamma_B = ni * sqrt(e * Te / m_Ar+)",
            "optimizer": "CMA-ES multiseed followed by L-BFGS beta 30 then 60",
        },
        "flexible_sdf_size_handling": (
            "coil_size_XX is passed independently to both variable-height SDF construction "
            "and mean-source construction, and each coil is drawn at that size"
        ),
        "animation": animation_metadata,
        "assets": [_asset_record(path) for path in unique_files],
        "validation_status": "surrogate_only_pending_high_fidelity_icp",
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest_path


def main() -> int:
    args = _args()
    if int(args.frames) < 2:
        raise ValueError("--frames must be at least 2 (CMA history plus aggregate final best)")
    if float(args.fps) <= 0.0:
        raise ValueError("--fps must be positive")
    if int(args.batch_size) < 1:
        raise ValueError("--batch-size must be positive")

    out_dir = args.out_dir.resolve()
    comparison_run = args.comparison_run.resolve()
    model_runs = {
        "dimension": args.dimension_model_run.resolve(),
        "union_sdf": args.sdf_model_run.resolve(),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles = {
        "dimension": _discover_bundle(
            args.dimension_aggregate,
            representation="dimension",
            model_run=model_runs["dimension"],
        ),
        "union_sdf": _discover_bundle(
            args.sdf_aggregate,
            representation="union_sdf",
            model_run=model_runs["union_sdf"],
        ),
    }
    print(
        "Formal inputs: "
        f"Dimension={bundles['dimension'].total_evaluations:,}, "
        f"Flexible SDF={bundles['union_sdf'].total_evaluations:,} CMA evaluations",
        flush=True,
    )

    selections = {
        representation: _stream_select(bundle, cma_frames=int(args.frames) - 1)
        for representation, bundle in bundles.items()
    }
    surrogates = {
        representation: _surrogate(bundle, model_runs[representation])
        for representation, bundle in bundles.items()
    }
    selected_rows: dict[str, list[dict[str, Any]]] = {}
    display_x: dict[str, np.ndarray] = {}
    running_best: dict[str, np.ndarray] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}
    audits: dict[str, PredictionAudit] = {}
    generated_files: list[Path] = []
    for representation in REPRESENTATIONS:
        rows, x_values, running = _append_aggregate_best(
            bundles[representation], selections[representation]
        )
        selected_rows[representation] = rows
        display_x[representation] = x_values
        running_best[representation] = running
        prediction, audit = _predict_selected(
            bundles[representation],
            surrogates[representation],
            rows,
            batch_size=int(args.batch_size),
        )
        predictions[representation] = prediction
        audits[representation] = audit
        csv_path = out_dir / f"{representation}_animation_candidates.csv"
        npz_path = out_dir / f"{representation}_animation_profiles.npz"
        _write_csv(csv_path, rows)
        np.savez_compressed(
            npz_path,
            display_x=x_values,
            running_best=running,
            **prediction,
        )
        generated_files.extend((csv_path, npz_path))

    profile_upper = 1.08 * max(
        float(np.max(predictions[representation]["profiles"] / 1.0e20))
        for representation in REPRESENTATIONS
    )
    finite_losses = np.concatenate(
        [
            np.asarray(predictions[representation]["deviations"], dtype=float)
            for representation in REPRESENTATIONS
        ]
        + [
            running_best[representation][np.isfinite(running_best[representation])]
            for representation in REPRESENTATIONS
        ]
    )
    positive_losses = finite_losses[finite_losses > 0.0]
    if not positive_losses.size:
        raise ValueError("no positive Dmax values available for logarithmic loss plot")
    loss_limits = (
        max(1.0e-4, 0.75 * float(np.min(positive_losses))),
        1.25 * float(np.max(positive_losses)),
    )

    animation_metadata: dict[str, dict[str, Any]] = {}
    for representation in REPRESENTATIONS:
        metadata, assets = _render_animation(
            bundle=bundles[representation],
            surrogate=surrogates[representation],
            rows=selected_rows[representation],
            display_x=display_x[representation],
            running_best=running_best[representation],
            prediction=predictions[representation],
            selection=selections[representation],
            out_dir=out_dir,
            profile_upper=profile_upper,
            loss_limits=loss_limits,
            fps=float(args.fps),
            dpi=int(args.dpi),
            keep_frames=bool(args.keep_frames),
            audit=audits[representation],
        )
        animation_metadata[representation] = metadata
        generated_files.extend(assets)

    generated_files.extend(
        _comparison_assets(
            comparison_run=comparison_run,
            bundles=bundles,
            surrogates=surrogates,
            selections=selections,
            out_dir=out_dir,
        )
    )
    problem_outputs, problem_metadata = _formal_problem_assets(
        sdf_bundle=bundles["union_sdf"],
        sdf_surrogate=surrogates["union_sdf"],
        out_dir=out_dir,
    )
    generated_files.extend(problem_outputs)
    generated_files.append(problem_metadata)
    index_path = _write_report(
        out_dir=out_dir,
        bundles=bundles,
        animation_metadata=animation_metadata,
        comparison_run=comparison_run,
    )
    generated_files.append(index_path)
    manifest_path = _write_manifest(
        out_dir=out_dir,
        bundles=bundles,
        comparison_run=comparison_run,
        model_runs=model_runs,
        selections=selections,
        animation_metadata=animation_metadata,
        generated_files=generated_files,
    )
    print(f"Wrote {out_dir}", flush=True)
    print(f"Manifest: {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
