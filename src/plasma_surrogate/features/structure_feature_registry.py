"""Structure feature-profile registry and coord-channel validation helpers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


GEOM_V1_MAINLINE_CHANNELS = ("x", "y", "mask_plasma", "distance_signed", "distance_any")
_BOUNDARY = (*GEOM_V1_MAINLINE_CHANNELS, "normal_x", "normal_y", "curvature_proxy")
_STATIC_LITE = (*_BOUNDARY, "boundary_band")

COIL_CHANNELS = ("mask_coil", "distance_coil", "coil_proximity")
PART_SDF_CHANNELS = tuple(f"sdf_coil_{i:02d}" for i in range(1, 7))
PART_SDF_SUMMARY_CHANNELS = ("part_sdf_nearest", "part_sdf_second", "part_gap_proxy", "solid_proximity")
PART_SOURCE_CHANNELS = ("part_sdf_union", "part_source_sum")
PART_SOURCE_MEAN_CHANNELS = ("part_sdf_union", "part_source_mean")
VACUUM_CHANNELS = ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit")
_MEAN_VACUUM = (*GEOM_V1_MAINLINE_CHANNELS, *PART_SOURCE_MEAN_CHANNELS, *VACUUM_CHANNELS)

ALLOWED_SPATIAL_CHANNELS = (
    *GEOM_V1_MAINLINE_CHANNELS,
    *COIL_CHANNELS,
    "normal_x", "normal_y", "curvature_proxy", "boundary_band",
    *PART_SDF_SUMMARY_CHANNELS,
    "part_second_proximity", "part_competition",
    *PART_SOURCE_CHANNELS,
    "part_source_mean",
    *PART_SDF_CHANNELS,
    *VACUUM_CHANNELS,
)

FEATURE_PROFILE_CHANNELS: dict[str, tuple[str, ...]] = {
    # Mainline exact 5-channel contract (order-sensitive).
    "geom_v1_mainline": GEOM_V1_MAINLINE_CHANNELS,
    "boundary_plus_v1": _BOUNDARY,
    # Static subset shared with part_lite_v1.  This profile is used by
    # dimension-conditioned ablations so the chamber/boundary information is
    # identical without admitting case-varying part maps.
    "part_lite_static_v1": _STATIC_LITE,
    # Smooth, order-invariant structure contract for general grid surrogates.
    # Derivative channels and per-part nearest/second summaries are deliberately
    # excluded because their medial-axis discontinuities can be copied into the
    # predicted physical fields.
    "smooth_structure_v1": (
        "x",
        "y",
        "mask_plasma",
        "distance_signed",
        "boundary_band",
        "solid_proximity",
    ),
    # Geometry-generation-ready contract.  The union SDF carries shape while
    # the additive source field preserves the number and proximity of parts
    # without assigning semantic meaning to their storage order.
    "part_source_v1": ("x", "y", "distance_signed", *PART_SOURCE_CHANNELS),
    # Order-invariant ICP coil-source contract.  The occupancy field carries
    # topology without per-coil slot labels or union-SDF medial axes.  Loaded
    # electromagnetic fields are supervised as causal intermediate targets.
    "icp_coil_source_v1": (*GEOM_V1_MAINLINE_CHANNELS, "mask_coil"),
    # Fair shape-representation comparison profile.  It differs from
    # geom_v1_mainline only by the order-invariant union coil SDF and carries
    # neither coil-slot identity nor additional electromagnetic information.
    "icp_coil_union_sdf_v1": (*GEOM_V1_MAINLINE_CHANNELS, "part_sdf_union"),
    # Optimization-ready ICP representation.  The union SDF carries geometry
    # and the additive source field preserves multiplicity that a nearest-part
    # distance alone can hide after encoder downsampling.
    "icp_coil_sdf_source_v2": (*GEOM_V1_MAINLINE_CHANNELS, *PART_SOURCE_CHANNELS),
    # Count-neutral successor to v2. Averaging active equal-strength source
    # maps removes the automatic amplitude increase when coil count changes,
    # while union SDF continues to encode geometry and topology.
    "icp_coil_sdf_source_mean_v3": (*GEOM_V1_MAINLINE_CHANNELS, *PART_SOURCE_MEAN_CHANNELS),
    # Structure-only long-range electromagnetic encoding.  These fields are
    # deterministic unit-current vacuum solutions, so they remain available
    # for unseen coil generation and do not leak plasma simulation outputs.
    "icp_vacuum_field_v1": (*GEOM_V1_MAINLINE_CHANNELS, *VACUUM_CHANNELS),
    # Conference-continuity electromagnetic carrier. This preserves the
    # adopted union-SDF/source representation and appends only deterministic
    # unit-current vacuum fields that remain available for unseen layouts.
    "icp_coil_sdf_source_mean_vacuum_v1": _MEAN_VACUUM,
    # Order-invariant structural refinement of the electromagnetic carrier.
    # Multi-coil spacing, size and height remain visible without coil slots.
    "icp_coil_sdf_source_mean_vacuum_structure_v1": (
        *_MEAN_VACUUM,
        "part_second_proximity",
        "part_competition",
        "solid_proximity",
    ),
    # part_lite_v1 uses order-invariant summaries; semantic/ICP profiles keep their existing shapes.
    "part_lite_v1": (*_STATIC_LITE, *PART_SDF_SUMMARY_CHANNELS),
    "part_semantic_v1": _BOUNDARY,
    "icp_struct_spatial_v1": (*GEOM_V1_MAINLINE_CHANNELS, *COIL_CHANNELS),
    "icp_part_sdf_lite_v1": (*GEOM_V1_MAINLINE_CHANNELS, *COIL_CHANNELS, *PART_SDF_CHANNELS),
}

DESCRIPTOR_PROFILES: tuple[str, ...] = ("struct_desc_v1", "struct_desc_v2", "struct_desc_lite_v1")


def _normalize_profile_name(value: Any, *, kind: str) -> str:
    text = str(value if value is not None else "").strip().lower()
    if not text:
        raise ValueError(f"{kind} profile name must be a non-empty string")
    return text


def normalize_feature_profile_name(value: Any) -> str:
    return _normalize_profile_name(value, kind="feature")


def normalize_descriptor_profile_name(value: Any) -> str:
    return _normalize_profile_name(value, kind="descriptor")


def validate_feature_profile_name(value: Any) -> str:
    profile_name = normalize_feature_profile_name(value)
    if profile_name not in FEATURE_PROFILE_CHANNELS:
        raise ValueError(
            "runtime.structure.feature_profile must be one of: "
            f"{list(FEATURE_PROFILE_CHANNELS.keys())}; got={profile_name!r}"
        )
    return profile_name


def validate_descriptor_profile_name(value: Any) -> str:
    profile_name = normalize_descriptor_profile_name(value)
    if profile_name not in set(DESCRIPTOR_PROFILES):
        raise ValueError(
            "runtime.structure.descriptor_profile must be one of: "
            f"{list(DESCRIPTOR_PROFILES)}; got={profile_name!r}"
        )
    return profile_name


def resolve_spatial_channels_for_feature_profile(profile_name: Any) -> tuple[str, ...]:
    profile = validate_feature_profile_name(profile_name)
    return tuple(FEATURE_PROFILE_CHANNELS[profile])


def list_feature_profiles() -> tuple[str, ...]:
    return tuple(FEATURE_PROFILE_CHANNELS.keys())


def list_descriptor_profiles() -> tuple[str, ...]:
    return tuple(DESCRIPTOR_PROFILES)


def validate_coord_feature_channels(channels: Any, *, case_input_fields: Iterable[str] = ()) -> tuple[str, ...]:
    if not isinstance(channels, (list, tuple)) or not channels:
        raise ValueError("coord feature channels must be a non-empty list")
    values = [str(v).strip() for v in channels]
    if any(v == "" for v in values):
        raise ValueError("coord feature channels must not contain empty entries")
    allowed = set(ALLOWED_SPATIAL_CHANNELS).union(case_input_fields)
    unknown = [v for v in values if v not in allowed]
    if unknown:
        raise ValueError(
            "coord feature channels contains unsupported entries: "
            f"{unknown}; allowed={list(ALLOWED_SPATIAL_CHANNELS)}"
        )
    if len(set(values)) != len(values):
        raise ValueError("coord feature channels must not contain duplicates")
    return tuple(values)


__all__ = [
    "ALLOWED_SPATIAL_CHANNELS",
    "COIL_CHANNELS",
    "PART_SDF_CHANNELS",
    "PART_SDF_SUMMARY_CHANNELS",
    "PART_SOURCE_CHANNELS",
    "PART_SOURCE_MEAN_CHANNELS",
    "VACUUM_CHANNELS",
    "DESCRIPTOR_PROFILES",
    "FEATURE_PROFILE_CHANNELS",
    "GEOM_V1_MAINLINE_CHANNELS",
    "list_descriptor_profiles",
    "list_feature_profiles",
    "normalize_descriptor_profile_name",
    "normalize_feature_profile_name",
    "resolve_spatial_channels_for_feature_profile",
    "validate_coord_feature_channels",
    "validate_descriptor_profile_name",
    "validate_feature_profile_name",
]
