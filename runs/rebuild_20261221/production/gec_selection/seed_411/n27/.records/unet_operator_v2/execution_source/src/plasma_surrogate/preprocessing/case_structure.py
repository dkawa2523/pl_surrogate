"""Read case geometry and derive the raw features used by compact grid packs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np

from plasma_surrogate.data.case_structure_io import read_case_structure_npz
from plasma_surrogate.data.geometry_context import build_signed_distance_fields
from plasma_surrogate.features.structure_feature_registry import (
    ALLOWED_SPATIAL_CHANNELS,
    COIL_CHANNELS,
    FEATURE_PROFILE_CHANNELS,
    PART_SDF_CHANNELS,
    PART_SDF_SUMMARY_CHANNELS,
    PART_SOURCE_CHANNELS,
    PART_SOURCE_MEAN_CHANNELS,
    VACUUM_CHANNELS,
)
from plasma_surrogate.preprocessing.spatial_features import (
    derive_geom_feature_maps,
    distance_to_mask,
    part_sdf_summary_maps_from_stack,
    part_source_maps_from_stack,
)

_GRID_VALUES = (*PART_SDF_CHANNELS, *VACUUM_CHANNELS)
_PART_SUMMARY = (*PART_SDF_SUMMARY_CHANNELS, "part_second_proximity", "part_competition")
_PART_SOURCE = frozenset((*PART_SOURCE_CHANNELS, *PART_SOURCE_MEAN_CHANNELS))
_CASE_CHANNELS = frozenset((*COIL_CHANNELS, *_GRID_VALUES, *_PART_SUMMARY, *_PART_SOURCE))
_RAW_DOMAIN_CHANNELS = ("mask_plasma", "distance_signed", "distance_any")
_DOMAIN_CHANNELS = frozenset((*_RAW_DOMAIN_CHANNELS, "normal_x", "normal_y", "curvature_proxy", "boundary_band"))


def resolve_case_input_fields(raw: object) -> dict[str, str]:
    """Read NPZ keys and declared units for extra model inputs."""
    if not isinstance(raw, dict):
        raise ValueError("preprocessing.coord_features.case_input_fields must map NPZ keys to unit strings")
    reserved = (set(ALLOWED_SPATIAL_CHANNELS) - set(_GRID_VALUES)).union(
        {"part_mask_stack", "eps", "wafer_mask", "bc_dir_mask", "bc_dir_value"}
    )
    result = {}
    for name, units in raw.items():
        if not isinstance(name, str) or not name.isidentifier() or name in reserved:
            raise ValueError(f"preprocessing.coord_features.case_input_fields has an invalid or reserved key {name!r}")
        if not isinstance(units, str) or not units.strip():
            raise ValueError(f"preprocessing.coord_features.case_input_fields[{name!r}] requires units (use '1' if dimensionless)")
        result[name] = units.strip()
    return dict(sorted(result.items()))


def split_case_spatial_channels(
    channels: Sequence[str],
    *,
    case_varying_domain: bool = False,
    case_input_fields: Sequence[str] = (),
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    requested = tuple(channels)
    varying = _CASE_CHANNELS | _DOMAIN_CHANNELS if case_varying_domain else _CASE_CHANNELS
    validate_channels = tuple(name for name in requested if name not in case_input_fields)
    unknown = set(validate_channels).difference(ALLOWED_SPATIAL_CHANNELS)
    if unknown:
        raise ValueError(f"unsupported spatial channels: {sorted(unknown)}")
    profile = next((name for name, registered in FEATURE_PROFILE_CHANNELS.items()
                    if validate_channels == registered), "explicit")
    case_channels = tuple(name for name in requested if name in varying or name in case_input_fields)
    static_channels = tuple(name for name in requested if name not in case_channels)
    # Raw geometry supports losses and evaluation independently of model inputs.
    if case_varying_domain:
        case_channels += tuple(name for name in _RAW_DOMAIN_CHANNELS if name not in case_channels)
    else:
        static_channels += tuple(name for name in _RAW_DOMAIN_CHANNELS if name not in static_channels)
    return profile, static_channels, case_channels


def load_case_structure_npz(
    source: str | Path | BinaryIO,
    *,
    shape: tuple[int, int],
    require_mask_coil: bool = False,
    require_mask_plasma: bool = True,
    case_id: str | None = None,
    path_label: str | Path | None = None,
    case_input_fields: Sequence[str] = (),
) -> dict[str, np.ndarray]:
    return read_case_structure_npz(
        source,
        shape=shape,
        require_mask_coil=require_mask_coil,
        require_mask_plasma=require_mask_plasma,
        case_id=case_id,
        path_label=path_label,
        required_grid_fields=case_input_fields,
        optional_grid_fields=_GRID_VALUES,
    )


def build_case_domain_maps(
    mask_plasma: np.ndarray,
    coord_xy: np.ndarray,
) -> dict[str, np.ndarray]:
    shape = mask_plasma.shape
    distance_signed = build_signed_distance_fields(mask_plasma)
    return {
        name: np.asarray(array, dtype=np.float32).reshape(shape)
        for name, array in derive_geom_feature_maps(
            coord_xy=coord_xy,
            distance_signed=distance_signed.reshape(-1),
            distance_any=np.abs(distance_signed).reshape(-1),
            mask_plasma=mask_plasma.reshape(-1),
            h=shape[0],
            w=shape[1],
        ).items()
    }


def build_case_structure_feature_maps(
    structure: dict[str, np.ndarray],
    channels: Sequence[str],
    *,
    feature_profile: str,
    case_id: str | None = None,
    domain_maps: dict[str, np.ndarray] | None = None,
    case_input_fields: Sequence[str] = (),
) -> dict[str, np.ndarray]:
    """Build maps before applying the fitted coil proximity scale."""
    requested = set(channels)
    domain = {name: data for name, data in (domain_maps or {}).items() if name in _DOMAIN_CHANNELS}
    unknown = sorted(requested.difference(_CASE_CHANNELS, domain, case_input_fields))
    if unknown:
        raise ValueError(f"{feature_profile} has unsupported case spatial channels: {unknown}")
    value_keys = (*_GRID_VALUES, *case_input_fields)
    required = requested.intersection(value_keys)
    use_coil = bool(requested.intersection(COIL_CHANNELS))
    use_summary = bool(requested.intersection(_PART_SUMMARY))
    use_source = bool(requested.intersection(_PART_SOURCE))
    if use_coil:
        required.add("mask_coil")
    if use_summary or use_source:
        required.add("part_mask_stack")
    missing = sorted(required.difference(structure))
    if missing:
        context = f" for case={case_id!r}" if case_id is not None else ""
        raise ValueError(f"{feature_profile} requires structure npz keys={missing}{context}")

    maps = {name: data for name, data in domain.items() if name in requested}
    maps.update({name: structure[name] for name in value_keys if name in requested})
    if use_coil:
        maps["mask_coil"] = structure["mask_coil"]
        if requested.intersection(("distance_coil", "coil_proximity")):
            maps["distance_coil"] = distance_to_mask(structure["mask_coil"])
    if use_summary:
        summary = part_sdf_summary_maps_from_stack(structure["part_mask_stack"])
        maps.update({name: summary[name] for name in channels if name in summary})
    if use_source:
        source = part_source_maps_from_stack(structure["part_mask_stack"])
        maps.update({name: source[name] for name in channels if name in source})
    return maps
