"""Case-aligned raw geometry for evaluation.

Evaluation geometry is deliberately resolved independently from a model's
input-feature list.  A model may omit geometry channels while spatial metrics
still require the raw plasma mask and unsigned boundary distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from plasma_surrogate.core.boundary_distance import (
    compose_boundary_distance,
    normalize_boundary_distance_channels,
)

_RAW_EVAL_CHANNELS: tuple[str, str] = ("mask_plasma", "distance_any")
_RAW_GEOMETRY_CHANNELS = frozenset((*_RAW_EVAL_CHANNELS, "distance_signed"))


@dataclass(frozen=True)
class EvaluationSpatialGeometry:
    """Raw, case-aligned ``[N,H,W]`` arrays used by evaluation."""

    mask_plasma: np.ndarray
    distance_any: np.ndarray
    distance_signed: np.ndarray
    metric_mask: np.ndarray | None
    source: str
    boundary_distance_channels: tuple[str, ...]


def _pack_channels(pack: dict[str, Any], *, pack_name: str) -> tuple[str, ...]:
    if "channels" not in pack:
        raise ValueError(f"{pack_name} is missing declared channels")
    raw = np.asarray(pack["channels"]).reshape(-1).tolist()
    channels = tuple(value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in raw)
    if not channels:
        raise ValueError(f"{pack_name} declared channels must be non-empty")
    if len(set(channels)) != len(channels):
        raise ValueError(f"{pack_name} declared channels must be unique: {channels}")
    return channels


def _validate_indices(
    indices: np.ndarray,
    *,
    dataset_case_ids: tuple[str, ...],
    expected_eval_count: int | None,
) -> np.ndarray:
    out = np.asarray(indices, dtype=np.int64).reshape(-1)
    if expected_eval_count is not None and int(out.shape[0]) != int(expected_eval_count):
        raise ValueError(
            "evaluation geometry/test prediction count mismatch: "
            f"indices={int(out.shape[0])}, predictions={int(expected_eval_count)}"
        )
    if np.any(out < 0):
        raise IndexError("evaluation geometry indices must be non-negative")
    if dataset_case_ids and out.size and int(np.max(out)) >= len(dataset_case_ids):
        raise IndexError(
            "evaluation geometry index exceeds dataset case order: "
            f"max_index={int(np.max(out))}, n_cases={len(dataset_case_ids)}"
        )
    return out


def _case_channels(
    pack: dict[str, Any], requested: set[str], indices: np.ndarray,
    dataset_case_ids: tuple[str, ...], spatial_shape: tuple[int, int],
) -> dict[str, np.ndarray]:
    if not pack:
        return {}
    channels = _pack_channels(pack, pack_name="case_structure_feature_pack")
    missing = sorted(set(_RAW_EVAL_CHANNELS) - set(channels))
    if missing and not _RAW_GEOMETRY_CHANNELS.isdisjoint(channels):
        raise ValueError(
            "case_structure_feature_pack declares case-varying raw geometry but is missing "
            f"required raw channels: {missing}"
        )
    selected = requested.intersection(channels)
    if not selected:
        return {}
    data = np.asarray(pack.get("data"), dtype=np.float32)
    if data.ndim != 4 or data.shape[1:] != (len(channels), *spatial_shape):
        raise ValueError(
            "case_structure_feature_pack data must be [N,C,H,W] for evaluation geometry: "
            f"expected channels={len(channels)}, spatial shape={spatial_shape}, got={data.shape}"
        )
    if "case_ids" not in pack:
        raise ValueError("case_structure_feature_pack must declare case_ids for evaluation geometry")
    raw_ids = np.asarray(pack["case_ids"]).reshape(-1).tolist()
    case_ids = tuple(value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in raw_ids)
    if data.shape[0] != len(case_ids):
        raise ValueError(
            "case_structure_feature_pack case_ids/data row count mismatch: "
            f"case_ids={len(case_ids)}, data_rows={data.shape[0]}"
        )
    if dataset_case_ids and case_ids != dataset_case_ids:
        raise ValueError("case_structure_feature_pack case_ids must exactly match dataset order for evaluation geometry")
    if indices.size and np.max(indices) >= data.shape[0]:
        raise IndexError("evaluation geometry index exceeds case_structure_feature_pack rows")
    return {name: data[indices, channels.index(name)] for name in selected}


def _static_channels(
    pack: dict[str, Any], pack_name: str, requested: set[str], shape: tuple[int, int, int],
) -> dict[str, np.ndarray]:
    channels = _pack_channels(pack, pack_name=pack_name)
    selected = requested.intersection(channels)
    # The mask and its wall distance must come from the same geometry.
    if not set(_RAW_EVAL_CHANNELS).issubset(channels):
        selected.difference_update(_RAW_EVAL_CHANNELS)
    if not selected:
        return {}
    data = np.asarray(pack.get("data"), dtype=np.float32)
    if data.shape != (len(channels), *shape[1:]):
        raise ValueError(
            f"{pack_name} data must be [C,H,W] for evaluation geometry: "
            f"expected channels={len(channels)}, spatial shape={shape[1:]}, got={data.shape}"
        )
    return {name: np.broadcast_to(data[channels.index(name)], shape) for name in selected}


def resolve_evaluation_spatial_geometry(
    *,
    dataset_case_ids: tuple[str, ...],
    spatial_shape: tuple[int, int],
    geom_ctx: Any,
    eval_indices: np.ndarray,
    metric_mask_enabled: bool,
    case_structure_feature_pack: dict[str, Any] | None = None,
    static_spatial_feature_pack: dict[str, Any] | None = None,
    coord_feature_pack: dict[str, Any] | None = None,
    expected_eval_count: int | None = None,
    boundary_distance_channels: tuple[str, ...] | list[str] | None = None,
) -> EvaluationSpatialGeometry:
    """Resolve raw evaluation geometry in exact test-row order.

    Case-specific raw channels take precedence.  The mask uses the established
    raw geometry fallback, while the canonical boundary distance is composed as
    the minimum absolute value across all configured SDF/distance channels.
    """

    indices = _validate_indices(
        eval_indices,
        dataset_case_ids=dataset_case_ids,
        expected_eval_count=expected_eval_count,
    )
    h, w = spatial_shape
    if h <= 0 or w <= 0:
        raise ValueError(f"evaluation spatial shape must be positive, got {(h, w)}")
    boundary_channels = normalize_boundary_distance_channels(
        boundary_distance_channels, key="evaluation boundary_distance_channels",
    )
    required = {*_RAW_EVAL_CHANNELS, *boundary_channels}
    shape = (len(indices), h, w)
    case_pack = case_structure_feature_pack or {}
    fields = _case_channels(case_pack, required, indices, dataset_case_ids, spatial_shape)
    sources = {name: "case_structure_feature_pack" for name in fields}
    if case_pack.get("case_varying_domain") is True:
        if "mask_plasma" not in fields:
            raise ValueError("case_varying_domain requires case-aligned mask_plasma and distance_any for evaluation")
        for name in boundary_channels:
            if name not in fields:
                raise ValueError(f"case_varying_domain requires case-aligned evaluation boundary distance {name!r}")

    for source, pack in (
        ("static_spatial_feature_pack", static_spatial_feature_pack),
        ("coord_feature_pack", coord_feature_pack),
    ):
        missing = required - fields.keys()
        if pack and missing:
            selected = _static_channels(pack, source, missing, shape)
            fields.update(selected)
            sources.update({name: source for name in selected})

    for name in (*_RAW_EVAL_CHANNELS, *boundary_channels):
        if name in fields:
            continue
        raw = getattr(geom_ctx, name, None)
        if raw is None:
            if name in _RAW_EVAL_CHANNELS:
                raise ValueError("evaluation requires raw mask_plasma and distance_any in a pack or geometry context")
            raise ValueError(f"evaluation boundary distance is missing configured raw channel: {name!r}")
        values = np.asarray(raw, dtype=np.float32)
        if values.shape != spatial_shape:
            raise ValueError(
                f"geometry context channel {name!r} shape mismatch: expected={spatial_shape}, got={values.shape}"
            )
        fields[name] = np.broadcast_to(values, shape)
        sources[name] = "geometry_context"

    mask = fields["mask_plasma"]
    source = "+".join(dict.fromkeys(sources[name] for name in ("mask_plasma", *boundary_channels)))
    distance_any = compose_boundary_distance(
        fields,
        channels=boundary_channels,
        key="evaluation boundary distance",
    )
    if not np.isfinite(mask).all():
        raise ValueError("resolved evaluation mask_plasma contains non-finite values")
    if any(not np.any(mask[case_idx] > 0.5) for case_idx in range(int(mask.shape[0]))):
        raise ValueError("resolved evaluation mask_plasma contains an empty case")

    distance_signed = np.where(mask > 0.5, distance_any, -distance_any).astype(np.float32)
    metric_mask = mask.copy() if bool(metric_mask_enabled) else None
    return EvaluationSpatialGeometry(
        mask_plasma=mask.copy(),
        distance_any=distance_any,
        distance_signed=distance_signed,
        metric_mask=metric_mask,
        source=source,
        boundary_distance_channels=boundary_channels,
    )
