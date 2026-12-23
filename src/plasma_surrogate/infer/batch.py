"""Batch and axis-window aggregation for inference results."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from plasma_surrogate.infer.engine import InferenceResult


def _is_numeric_scalar(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.integer, np.floating))


def _mean_fields(fields: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if any(sample.keys() != fields[0].keys() for sample in fields[1:]):
        raise ValueError("axis.aggregation=window_mean requires matching fields for every sample")
    # A sum can exceed the range of float32 even if every field and the mean are finite.
    return {
        key: np.mean([sample[key] for sample in fields], axis=0, dtype=np.float64).astype(first.dtype)
        for key, first in fields[0].items()
    }


def _mean_scalars(samples: list[dict[str, Any]]) -> dict[str, Any]:
    means = {}
    for key in samples[0]:
        values = [sample.get(key) for sample in samples]
        if all(_is_numeric_scalar(value) and np.isfinite(value) for value in values):
            means[key] = float(np.mean(values, dtype=np.float64))
        elif isinstance(values[0], str) and all(value == values[0] for value in values):
            means[key] = values[0]
    return means


def aggregate_inference_results(results: list[InferenceResult], mode: str) -> InferenceResult:
    if len(results) == 0:
        raise ValueError("No results to aggregate")
    if mode == "window_max":
        scores = [result.qoi.get("uniformity") for result in results]
        if not all(_is_numeric_scalar(score) and np.isfinite(score) for score in scores):
            raise ValueError("axis.aggregation=window_max requires a finite uniformity QoI for every sample")
        best = results[int(np.argmax(scores))]
        return replace(best, metadata=dict(best.metadata), diagnostics=dict(best.diagnostics))
    if mode != "window_mean":
        raise ValueError(f"Unsupported axis aggregation: {mode}")

    geometry = results[0].geometry
    for result in results[1:]:
        candidate = result.geometry
        if set(candidate) != set(geometry) or any(not np.array_equal(candidate[key], value) for key, value in geometry.items()):
            raise ValueError("axis.aggregation=window_mean requires the same coordinates and domain for every sample")
    mean_diag = _mean_scalars([r.diagnostics for r in results])
    mean_diag["statistics_aggregation"] = "mean_of_sample_statistics"
    physical_keys = ("potential_grid_laplacian_mae", "bc_potential_mae", "boundary_operator_proxy_loss")
    mean_diag["physics_diagnostics_available"] = any(key in mean_diag for key in physical_keys)
    unavailable = {}
    reason_keys = set(physical_keys)
    reason_keys.update(
        str(key) for result in results
        for key in result.diagnostics.get("diagnostic_unavailable_reasons", {})
        if str(key).startswith("domain_")
    )
    for key in sorted(reason_keys):
        if key in mean_diag:
            continue
        reasons = [result.diagnostics.get("diagnostic_unavailable_reasons", {}).get(key) for result in results]
        if any(reason is not None for reason in reasons):
            unavailable[key] = reasons[0] if all(reason == reasons[0] for reason in reasons) else "not_available_for_every_axis_sample"
    if unavailable:
        mean_diag["diagnostic_unavailable_reasons"] = unavailable
        mean_diag["axis_sample_unavailable_reasons"] = {
            str(index): dict(result.diagnostics.get("diagnostic_unavailable_reasons", {}))
            for index, result in enumerate(results)
        }
    return replace(
        results[0],
        fields_model=_mean_fields([r.fields_model for r in results]),
        fields_phys=_mean_fields([r.fields_phys for r in results]),
        derived=_mean_fields([r.derived for r in results]),
        qoi=_mean_scalars([r.qoi for r in results]),
        diagnostics=mean_diag,
        case_key="",
        metadata=dict(results[0].metadata),
        artifacts={},
    )


__all__ = ["aggregate_inference_results"]
