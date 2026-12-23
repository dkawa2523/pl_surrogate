"""Grid-family validation and effective contract builders."""

from __future__ import annotations

from typing import Any

import numpy as np

from plasma_surrogate.core.input_modes import (
    GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
    TABLE_PLUS_STRUCTURE,
)
from plasma_surrogate.core.model_input_policy import ADAPTER_AUTO, ADAPTER_HYBRID_PACK_DESCRIPTOR
from plasma_surrogate.core.vector_pack import load_vector_from_pack


def _normalize_profile_name(value: Any, *, default: str = "none") -> str:
    text = str(value if value is not None else default).strip().lower()
    return text if text else default


def resolve_geom_deeponet_siren_descriptor_contract(
    *,
    input_mode: str,
    adapter_mode: str,
    descriptor_profile: str,
    descriptor_pack: dict[str, Any] | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    mode = _normalize_profile_name(input_mode, default=TABLE_PLUS_STRUCTURE)
    adapter = _normalize_profile_name(adapter_mode, default=ADAPTER_AUTO)
    desc_profile = _normalize_profile_name(descriptor_profile, default="none")
    if mode != TABLE_PLUS_STRUCTURE:
        raise ValueError("geom_deeponet_siren requires runtime.input_mode=table_plus_structure")
    if adapter != ADAPTER_HYBRID_PACK_DESCRIPTOR:
        raise ValueError(
            "geom_deeponet_siren requires runtime.structure.adapter_mode_effective='hybrid_pack_descriptor'"
        )
    if desc_profile == "none":
        raise ValueError("geom_deeponet_siren requires runtime.structure.descriptor_profile != none")
    payload = dict(descriptor_pack or {})
    descriptor_scope = "static_provider_geometry"
    if "vectors" in payload:
        descriptor_input = np.asarray(payload["vectors"], dtype=np.float32)
        if descriptor_input.ndim != 2 or min(descriptor_input.shape) < 1:
            raise ValueError(
                "structure_descriptor_pack vectors must be a non-empty [N,D] matrix; "
                f"got shape={descriptor_input.shape}"
            )
        if not np.all(np.isfinite(descriptor_input)):
            raise ValueError("structure_descriptor_pack vectors must contain finite values")
        descriptor_names = [
            str(value)
            for value in np.asarray(payload.get("feature_names", [])).reshape(-1).tolist()
        ]
        if descriptor_names and len(descriptor_names) != int(descriptor_input.shape[1]):
            raise ValueError(
                "structure_descriptor_pack feature_names length mismatch: "
                f"names={len(descriptor_names)}, dim={int(descriptor_input.shape[1])}"
            )
        descriptor_case_ids = [
            str(value) for value in np.asarray(payload.get("case_ids", [])).reshape(-1).tolist()
        ]
        if len(descriptor_case_ids) != int(descriptor_input.shape[0]):
            raise ValueError(
                "case-specific structure_descriptor_pack requires one case_id per row: "
                f"case_ids={len(descriptor_case_ids)}, rows={int(descriptor_input.shape[0])}"
            )
        if len(set(descriptor_case_ids)) != len(descriptor_case_ids):
            raise ValueError("case-specific structure_descriptor_pack case_ids must be unique")
        descriptor_scope = "case_specific"
    else:
        descriptor_input, descriptor_names = load_vector_from_pack(
            pack=payload,
            pack_name="structure_descriptor_pack",
        )
    return descriptor_input, {
        GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY: str(desc_profile),
        GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY: int(descriptor_input.shape[-1]),
        "descriptor_feature_names_effective": list(descriptor_names),
        "descriptor_scope_effective": descriptor_scope,
        "adapter_mode_effective": str(adapter),
    }
