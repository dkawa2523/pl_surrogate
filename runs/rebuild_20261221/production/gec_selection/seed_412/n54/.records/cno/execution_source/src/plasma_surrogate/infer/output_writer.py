"""Inference output writing helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from pathlib import Path
import json

from plasma_surrogate.infer.objectives import finite_metric

import numpy as np

from plasma_surrogate.core.artifact_store import ArtifactStore

if TYPE_CHECKING:
    from plasma_surrogate.infer.engine import InferenceResult
    from plasma_surrogate.infer.optimize import OptimizeResult


def diagnostics_maps_enabled(ood_cfg: dict[str, Any]) -> bool:
    diagnostics_cfg = dict(dict(ood_cfg or {}).get("diagnostics", {}) or {})
    maps_cfg = dict(diagnostics_cfg.get("maps", {}) or {})
    return bool(maps_cfg.get("enabled", False))


def write_single_run_outputs(
    store: ArtifactStore, result: InferenceResult, diagnostics_maps: dict[str, np.ndarray] | None = None,
) -> dict[str, str]:
    base = f"single/{result.case_key}"
    store.save_npz(f"{base}/fields_model.npz", **result.fields_model)
    store.save_npz(f"{base}/fields_phys.npz", **result.fields_phys)
    store.save_npz(f"{base}/derived.npz", **result.derived)
    store.save_json(f"{base}/qoi.json", result.qoi)
    store.save_json(f"{base}/diagnostics.json", result.diagnostics)
    store.save_npz(f"{base}/geometry.npz", **result.geometry)
    store.save_json(f"{base}/metadata.json", result.metadata)
    maps_path = f"{base}/diagnostics_maps.npz"
    if diagnostics_maps:
        store.save_npz(maps_path, **diagnostics_maps)
    else:
        (store.root / maps_path).unlink(missing_ok=True)
    return {name: f"{base}/{name}.{extension}" for name, extension in (
        ("fields_phys", "npz"), ("fields_model", "npz"), ("derived", "npz"),
        ("geometry", "npz"), ("metadata", "json"), ("qoi", "json"), ("diagnostics", "json"),
    )}


def case_summary_row(*, role: str, case_id: str, result: InferenceResult) -> dict[str, Any]:
    """Index the resolved geometry and physical axis, never an unexpanded request."""
    qoi, diagnostics = result.qoi, result.diagnostics
    metadata = result.metadata
    geom, axis = metadata["geom"], metadata["axis"]
    return {
        "role": str(role),
        "case_id": str(case_id),
        "case_key": result.case_key,
        "geom_id": str(geom.get("geom_id", "default")),
        "axis_mode": str(axis.get("mode", "")),
        "axis_value": finite_metric(axis.get("value")),
        "uniformity": finite_metric(qoi.get("uniformity")),
        "boundary_gamma_uniformity": finite_metric(qoi.get("boundary_gamma_uniformity")),
        "potential_grid_laplacian_mae": finite_metric(diagnostics.get("potential_grid_laplacian_mae")),
        "bc_potential_mae": finite_metric(diagnostics.get("bc_potential_mae")),
        "boundary_operator_proxy_loss": finite_metric(diagnostics.get("boundary_operator_proxy_loss")),
        "physics_diagnostics_available": bool(diagnostics.get("physics_diagnostics_available", False)),
        "cond": metadata["cond"],
        "geom": dict(geom),
        "axis": dict(axis),
        "qoi": qoi,
        "diagnostics": diagnostics,
        "artifacts": result.artifacts,
        "metadata": metadata,
    }


def write_case_index(output_dir: Path, rows: list[dict[str, Any]]) -> tuple[Path, Path] | None:
    if not rows:
        for filename in ("cases_summary.json", "cases_summary.csv"):
            (output_dir / filename).unlink(missing_ok=True)
        return None
    store = ArtifactStore(output_dir)
    csv_header = [
        "role",
        "case_id",
        "case_key",
        "geom_id",
        "axis_mode",
        "axis_value",
        "uniformity",
        "boundary_gamma_uniformity",
        "potential_grid_laplacian_mae",
        "bc_potential_mae",
        "boundary_operator_proxy_loss",
        "physics_diagnostics_available",
    ]
    csv_rows = [["" if row.get(key) is None else row.get(key, "") for key in csv_header] for row in rows]
    csv_path = store.save_csv("cases_summary.csv", csv_header, csv_rows)
    json_path = store.save_json("cases_summary.json", {"cases": rows})
    return csv_path, json_path


def write_batch_summary(store: ArtifactStore, rows: list[dict[str, Any]]) -> None:
    batch_rows = [{**row["cond"], **row["qoi"]} for row in rows]
    header = sorted({key for row in batch_rows for key in row.keys()})
    store.save_csv("batch/summary.csv", header, [[row.get(key, "") for key in header] for row in batch_rows])


def write_optimization_outputs(
    store: ArtifactStore, result: OptimizeResult, *, seed: int, n_trials: int, geom_space_enabled: bool,
) -> dict[str, Any]:
    score = {
        "status": result.status,
        "objective_mode": result.objective_mode,
        "objective_value": result.objective_value,
        "search_value": result.search_value,
        "feasible": result.feasible,
        "violated_constraints": result.violated_constraints,
        "constraint_violation_total": result.constraint_violation_total,
    }
    best = {**score, "best_cond": result.best_cond, "best_geom_param": result.best_geom_param}
    store.save_json("optimize/best.json", best)
    store.save_json("optimize/summary.json", {
        **score,
        "backend": result.backend,
        "backend_cfg": result.backend_cfg,
        "seed": int(seed),
        "n_trials": int(n_trials),
        "geom_space_enabled_effective": geom_space_enabled,
        "geom_param_keys_effective": sorted(result.best_geom_param),
        "invalid_trial_count": result.invalid_trial_count,
        "feasible_trial_count": sum(trial["feasible"] for trial in result.trials),
        "output": result.output_cfg,
    })

    def csv_value(value: Any) -> Any:
        if isinstance(value, list):
            return ";".join(str(v) for v in value)
        if isinstance(value, dict):
            return json.dumps(value, sort_keys=True)
        return value

    rows = []
    for index, trial in enumerate(result.trials):
        row = {k: v for k, v in trial.items() if k not in {"cond", "geom_param"}}
        rows.append({"trial": index, **row, **trial["cond"], **trial["geom_param"]})
    header = sorted({key for row in rows for key in row})
    store.save_csv("optimize/trials.csv", header, [[csv_value(row.get(k)) for k in header] for row in rows])
    trials_path = store.save_json("optimize/trials.json", {"trials": result.trials})
    return {**best, "trials_json": str(trials_path), "invalid_trial_count": result.invalid_trial_count}
