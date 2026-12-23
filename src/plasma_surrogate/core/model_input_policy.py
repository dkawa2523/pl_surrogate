"""Model/input-mode support registry and adapter validation helpers."""

from __future__ import annotations

from typing import Any

from plasma_surrogate.core.input_modes import (
    INPUT_MODE_EFFECTIVE_KEY,
    INPUT_MODES,
    STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY,
    TABLE_ONLY,
    TABLE_PLUS_STRUCTURE,
)
from plasma_surrogate.core.model_specs import (
    ADAPTER_AUTO,
    ADAPTER_COORD_PACK,
    ADAPTER_DESCRIPTOR_BRANCH,
    ADAPTER_GRID_PACK,
    ADAPTER_HYBRID_PACK_DESCRIPTOR,
    ADAPTER_MODES,
    ADAPTER_NONE,
    ModelSpec,
    get_model_spec,
)


def _normalize_input_mode(input_mode: Any) -> str:
    mode = str(input_mode).strip().lower()
    if mode not in set(INPUT_MODES):
        raise ValueError(f"input_mode must be one of: {list(INPUT_MODES)}; got={input_mode!r}")
    return mode


def _normalize_adapter_mode(adapter_mode: Any) -> str:
    mode = str(adapter_mode if adapter_mode is not None else ADAPTER_AUTO).strip().lower()
    if not mode:
        mode = ADAPTER_AUTO
    if mode not in set(ADAPTER_MODES):
        raise ValueError(f"adapter_mode must be one of: {list(ADAPTER_MODES)}; got={adapter_mode!r}")
    return mode


def _validated_input_mode(spec: ModelSpec, input_mode: Any) -> str:
    mode = _normalize_input_mode(input_mode)
    supported = spec.supported_input_modes
    if mode not in supported:
        raise ValueError(
            f"model/input_mode mismatch: model={spec.name!r} does not support input_mode={mode!r}; "
            f"supported={sorted(supported)}"
        )
    return mode


def validate_model_input_mode(model_name: Any, input_mode: Any) -> None:
    _validated_input_mode(get_model_spec(model_name), input_mode)


def resolve_effective_adapter_mode(model_name: Any, input_mode: Any, adapter_mode: Any) -> str:
    """Resolve concrete adapter mode and validate model/input_mode/adapter coherence."""

    spec = get_model_spec(model_name)
    name = spec.name
    mode = _validated_input_mode(spec, input_mode)
    requested = _normalize_adapter_mode(adapter_mode)
    allowed = spec.allowed_adapter_modes
    resolved = spec.auto_adapter_mode if requested == ADAPTER_AUTO else requested
    if mode == TABLE_ONLY and resolved != ADAPTER_NONE:
        raise ValueError(
            "runtime.input_mode=table_only requires adapter_mode_effective='none'; "
            f"model={name!r}, resolved_adapter_mode={resolved!r}"
        )
    if mode == TABLE_PLUS_STRUCTURE and spec.requires_structure_pack and resolved == ADAPTER_NONE:
        raise ValueError(
            "runtime.input_mode=table_plus_structure requires a structure-aware adapter_mode; "
            f"model={name!r}, resolved_adapter_mode={resolved!r}"
        )
    if resolved not in allowed:
        raise ValueError(
            f"model/adapter mismatch: model={model_name!r} does not allow adapter_mode={resolved!r}; "
            f"allowed={sorted(allowed)}"
        )
    return resolved


def resolve_effective_input_mode_metadata_for_model(
    *,
    model_name: Any,
    input_mode_meta: dict[str, Any],
) -> dict[str, Any]:
    """Return input-mode metadata with model-specific effective adapter mode resolved."""

    meta = dict(input_mode_meta or {})
    meta[STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY] = resolve_effective_adapter_mode(
        model_name=model_name,
        input_mode=meta.get(INPUT_MODE_EFFECTIVE_KEY),
        adapter_mode=meta.get(STRUCTURE_ADAPTER_MODE_EFFECTIVE_KEY),
    )
    return meta


__all__ = [
    "ADAPTER_AUTO",
    "ADAPTER_COORD_PACK",
    "ADAPTER_DESCRIPTOR_BRANCH",
    "ADAPTER_GRID_PACK",
    "ADAPTER_HYBRID_PACK_DESCRIPTOR",
    "ADAPTER_MODES",
    "ADAPTER_NONE",
    "resolve_effective_input_mode_metadata_for_model",
    "resolve_effective_adapter_mode",
    "validate_model_input_mode",
]
