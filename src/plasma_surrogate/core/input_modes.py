"""Runtime input-mode contract helpers for train/infer/benchmark entrypoints."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from plasma_surrogate.features.structure_feature_registry import (
    validate_descriptor_profile_name,
    validate_feature_profile_name,
)


TABLE_ONLY = "table_only"
TABLE_PLUS_STRUCTURE = "table_plus_structure"
INPUT_MODES: tuple[str, str] = (TABLE_ONLY, TABLE_PLUS_STRUCTURE)
DEFAULT_INPUT_MODE = TABLE_PLUS_STRUCTURE

STRUCTURE_ADAPTER_MODES: tuple[str, ...] = (
    "auto",
    "none",
    "grid_pack",
    "coord_pack",
    "descriptor_branch",
    "hybrid_pack_descriptor",
)
STRUCTURE_PROVIDER_MODES: tuple[str, ...] = ("fixed", "parametric_parts")

INPUT_MODE_EFFECTIVE_KEY = "input_mode_effective"
STRUCTURE_FEATURE_PROFILE_EFFECTIVE_KEY = "structure_feature_profile_effective"
STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY = "structure_adapter_mode_effective"
GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY = "geometry_provider_mode_effective"
TARGET_SCHEMA_HASH_KEY = "target_schema_hash"
FEATURE_SCHEMA_HASH_KEY = "feature_schema_hash"
DESCRIPTOR_PROFILE_KEY = "descriptor_profile"

DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY = "deeponet_pod_descriptor_dim_effective"
DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY = "deeponet_pod_descriptor_profile_effective"
GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY = "geom_deeponet_siren_descriptor_dim_effective"
GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY = "geom_deeponet_siren_descriptor_profile_effective"

INPUT_MODE_EFFECTIVE_METADATA_KEYS: tuple[str, ...] = (
    INPUT_MODE_EFFECTIVE_KEY,
    STRUCTURE_FEATURE_PROFILE_EFFECTIVE_KEY,
    STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY,
    GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY,
    TARGET_SCHEMA_HASH_KEY,
    FEATURE_SCHEMA_HASH_KEY,
)
OPTIONAL_RUNTIME_METADATA_KEYS: tuple[str, ...] = (
    DESCRIPTOR_PROFILE_KEY,
)
DESCRIPTOR_EFFECTIVE_METADATA_KEYS: tuple[str, ...] = (
    DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
    GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
)
EFFECTIVE_RUNTIME_METADATA_KEYS: tuple[str, ...] = (
    *INPUT_MODE_EFFECTIVE_METADATA_KEYS,
    *OPTIONAL_RUNTIME_METADATA_KEYS,
    *DESCRIPTOR_EFFECTIVE_METADATA_KEYS,
)

def _norm_text(value: Any, *, default: str) -> str:
    if value is None:
        return default
    txt = str(value).strip().lower()
    return txt if txt else default


def _stable_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_runtime_schema_hashes(schemas: dict[str, Any] | None) -> dict[str, str]:
    """Build product runtime schema hashes from loaded preprocessing schemas."""

    raw = schemas or {}
    target_payload = {name: raw.get(name) for name in ("output_layout", "target_role_schema")}
    feature_payload = {name: raw.get(name) for name in (
        "cond_schema", "axis_schema", "coord_feature_pack_meta", "static_spatial_feature_pack_meta",
        "case_structure_feature_pack_meta", "structure_descriptor_pack_meta",
    ) if raw.get(name)}
    return {
        TARGET_SCHEMA_HASH_KEY: _stable_hash(target_payload),
        FEATURE_SCHEMA_HASH_KEY: _stable_hash(feature_payload),
    }


def attach_runtime_schema_hashes(
    meta: dict[str, Any] | None,
    *,
    schemas: dict[str, Any] | None = None,
    schema_hashes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return metadata with preprocessing-derived runtime schema hashes attached."""

    hashes = schema_hashes if schema_hashes is not None else build_runtime_schema_hashes(schemas)
    return {
        **(meta or {}),
        TARGET_SCHEMA_HASH_KEY: hashes[TARGET_SCHEMA_HASH_KEY],
        FEATURE_SCHEMA_HASH_KEY: hashes[FEATURE_SCHEMA_HASH_KEY],
    }


def normalize_input_mode_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Return a normalized copy of config with product runtime.input_mode defaults."""

    out = dict(cfg or {})
    runtime = dict(out.get("runtime", {}))
    runtime["input_mode"] = _norm_text(runtime.get("input_mode"), default=DEFAULT_INPUT_MODE)

    structure = dict(runtime.get("structure", {}))
    structure["feature_profile"] = _norm_text(structure.get("feature_profile"), default="none")
    structure["descriptor_profile"] = _norm_text(structure.get("descriptor_profile"), default="none")
    structure["adapter_mode"] = _norm_text(structure.get("adapter_mode"), default="auto")
    structure["provider_mode"] = _norm_text(structure.get("provider_mode"), default="fixed")
    runtime["structure"] = structure
    out["runtime"] = runtime
    return out


def validate_input_mode_cfg(cfg: dict[str, Any] | None) -> None:
    """Validate product runtime.input_mode foundation rules."""

    _validate_runtime(normalize_input_mode_cfg(cfg)["runtime"])


def _validate_runtime(runtime: dict[str, Any]) -> None:
    unsupported = sorted(set(runtime) - {"input_mode", "structure"})
    if unsupported:
        raise ValueError(f"Unsupported runtime settings: {unsupported}")
    mode = str(runtime.get("input_mode", DEFAULT_INPUT_MODE))
    if mode not in set(INPUT_MODES):
        raise ValueError(
            "runtime.input_mode must be one of: "
            f"{list(INPUT_MODES)}; got={mode!r}"
        )

    structure = dict(runtime.get("structure", {}))
    unknown = sorted(set(structure) - {"feature_profile", "descriptor_profile", "adapter_mode", "provider_mode"})
    if unknown:
        raise ValueError(f"Unsupported runtime.structure settings: {unknown}")
    feature_profile = str(structure.get("feature_profile", "none"))
    descriptor_profile = str(structure.get("descriptor_profile", "none"))
    adapter_mode = str(structure.get("adapter_mode", "auto"))
    provider_mode = str(structure.get("provider_mode", "fixed"))
    if feature_profile != "none":
        validate_feature_profile_name(feature_profile)
    if descriptor_profile != "none":
        validate_descriptor_profile_name(descriptor_profile)
    if adapter_mode not in set(STRUCTURE_ADAPTER_MODES):
        raise ValueError(
            "runtime.structure.adapter_mode must be one of: "
            f"{list(STRUCTURE_ADAPTER_MODES)}; got={adapter_mode!r}"
        )
    if provider_mode not in set(STRUCTURE_PROVIDER_MODES):
        raise ValueError(
            "runtime.structure.provider_mode must be one of: "
            f"{list(STRUCTURE_PROVIDER_MODES)}; got={provider_mode!r}"
        )
    if mode == TABLE_ONLY:
        bad = [
            name
            for name, value in (
                ("feature_profile", feature_profile),
                ("descriptor_profile", descriptor_profile),
            )
            if value != "none"
        ]
        if bad:
            raise ValueError(f"runtime.input_mode=table_only: config=runtime.structure, got={bad}")
        if adapter_mode not in {"auto", "none"}:
            raise ValueError(
                "runtime.input_mode=table_only: "
                f"config=runtime.structure.adapter_mode, expected='none', got={adapter_mode!r}"
            )
        if provider_mode != "fixed":
            raise ValueError(
                "runtime.input_mode=table_only: "
                f"config=runtime.structure.provider_mode, expected='fixed', got={provider_mode!r}"
            )
    # A feature profile is an optional recipe. Ordered channels or descriptors
    # are validated by the preprocessing/model consumer that actually uses them.


def build_input_mode_effective_metadata(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Build product runtime metadata from config."""

    runtime = normalize_input_mode_cfg(cfg)["runtime"]
    _validate_runtime(runtime)
    structure = dict(runtime.get("structure", {}))
    mode = str(runtime.get("input_mode", DEFAULT_INPUT_MODE))
    adapter_mode = str(structure.get("adapter_mode", "auto"))
    if mode == TABLE_ONLY and adapter_mode == "auto":
        adapter_mode = "none"
    meta: dict[str, Any] = {
        INPUT_MODE_EFFECTIVE_KEY: mode,
        STRUCTURE_FEATURE_PROFILE_EFFECTIVE_KEY: str(structure.get("feature_profile", "none")),
        STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY: adapter_mode,
        GEOMETRY_PROVIDER_MODE_EFFECTIVE_KEY: str(structure.get("provider_mode", "fixed")),
    }
    descriptor_profile = str(structure.get("descriptor_profile", "none"))
    if descriptor_profile != "none":
        meta[DESCRIPTOR_PROFILE_KEY] = descriptor_profile
    return meta


def input_mode_metadata_keys() -> tuple[str, ...]:
    """Return required product runtime metadata keys."""

    return INPUT_MODE_EFFECTIVE_METADATA_KEYS


def runtime_metadata_keys() -> tuple[str, ...]:
    """Return required plus optional product runtime metadata keys."""

    return (*INPUT_MODE_EFFECTIVE_METADATA_KEYS, *OPTIONAL_RUNTIME_METADATA_KEYS)


def checked_runtime_metadata(meta: dict[str, Any], *, context: str = "runtime_metadata") -> dict[str, Any]:
    """Require concrete fitted schema hashes at the execution boundary."""
    out = extract_input_mode_metadata(meta)
    for key in INPUT_MODE_EFFECTIVE_METADATA_KEYS:
        value = out.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{context}: missing required runtime metadata key={key!r}")
    if out[INPUT_MODE_EFFECTIVE_KEY] not in INPUT_MODES:
        raise ValueError(f"{context}: input_mode_effective must be one of {INPUT_MODES}")
    for key in (TARGET_SCHEMA_HASH_KEY, FEATURE_SCHEMA_HASH_KEY):
        if out[key].strip().lower() == "pending":
            raise ValueError(f"{context}: runtime schema hashes must be concrete: {key}")
    return out


def validate_runtime_metadata_contract(
    *,
    request_meta: dict[str, Any],
    checkpoint_meta: dict[str, Any],
    context: str = "runtime_metadata",
) -> None:
    """Check the configured inputs and fitted schemas against the saved model."""
    request = checked_runtime_metadata(request_meta, context=context)
    saved = checked_runtime_metadata(checkpoint_meta, context=f"{context} checkpoint")
    for key in runtime_metadata_keys():
        if request.get(key) != saved.get(key):
            raise ValueError(f"{context}: key={key!r}, expected={saved.get(key)!r}, got={request.get(key)!r}")


def merge_effective_runtime_metadata(
    *,
    runtime_meta: dict[str, Any] | None,
    dispatch_meta: dict[str, Any] | None,
    keys: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Merge runtime/dispatch effective metadata and reject conflicting values."""

    merged = dict(runtime_meta or {})
    source = dict(dispatch_meta or {})
    check_keys = tuple(keys or EFFECTIVE_RUNTIME_METADATA_KEYS)
    for key in check_keys:
        if key not in source:
            continue
        raw_value = source.get(key)
        if raw_value is None:
            continue
        if isinstance(raw_value, str):
            value: Any = raw_value.strip()
            if not value:
                continue
        else:
            value = raw_value
        current = merged.get(key)
        if current is not None and current != value:
            raise ValueError(
                f"runtime metadata mismatch: key={key!r}, expected={current!r}, got={value!r}"
            )
        merged[key] = value
    return merged


def extract_input_mode_metadata(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Extract product runtime metadata subset from an arbitrary payload."""

    raw = dict(payload or {})
    return {key: raw[key] for key in runtime_metadata_keys() if key in raw}
