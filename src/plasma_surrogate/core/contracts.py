"""Small product-contract value objects shared by runtime entrypoints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


from plasma_surrogate.core.input_modes import (
    DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
    GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
    TABLE_ONLY,
    TABLE_PLUS_STRUCTURE,
    extract_input_mode_metadata,
)


def _norm_text(value: Any, *, default: str = "none") -> str:
    text = str(value if value is not None else default).strip().lower()
    return text if text else default


def _descriptor_dimension(
    checkpoint: dict[str, Any] | None,
    dim_key: str,
    profile_key: str,
    profile: str,
    provider: str | None,
    case_specific: bool,
    required: bool,
) -> int:
    if provider not in (None, "parametric_parts") and not (case_specific and provider == "fixed"):
        raise ValueError(f"descriptor lane requires geometry provider_mode_effective='parametric_parts'; got={provider!r}")
    meta = checkpoint or {}
    saved = _norm_text(meta.get(profile_key, profile))
    if saved != profile:
        raise ValueError(f"descriptor profile mismatch: request={profile!r}, checkpoint={saved!r}")
    if required and dim_key not in meta:
        raise ValueError(f"checkpoint metadata missing required key for descriptor lane: {dim_key!r}")
    dim = int(meta.get(dim_key, 0) or 0)
    if required and dim <= 0:
        raise ValueError(f"checkpoint descriptor metadata is invalid: {dim_key}={dim!r}")
    return dim


def validate_pod_descriptor_contract(
    *,
    input_mode: Any,
    adapter_mode: Any,
    descriptor_profile: Any,
    provider_mode: Any | None = None,
    checkpoint_meta: dict[str, Any] | None = None,
    case_specific: bool = False,
    require_checkpoint_metadata: bool = False,
) -> dict[str, Any]:
    """Validate the descriptor inputs consumed by POD training and inference."""

    mode = _norm_text(input_mode, default=TABLE_PLUS_STRUCTURE)
    adapter = _norm_text(adapter_mode, default="auto")
    desc_profile = _norm_text(descriptor_profile, default="none")
    provider = _norm_text(provider_mode, default="fixed") if provider_mode is not None else None
    if mode == TABLE_ONLY:
        if desc_profile != "none" or adapter != "none":
            raise ValueError("runtime.input_mode=table_only requires no descriptor_profile or adapter for deeponet_pod")
    elif mode != TABLE_PLUS_STRUCTURE:
        raise ValueError(f"unsupported runtime input mode for deeponet_pod: {mode!r}")
    if adapter == "hybrid_pack_descriptor":
        raise ValueError(
            "POD training requires runtime.structure.adapter_mode=descriptor_branch for structure descriptors; "
            "POD does not use a spatial feature pack"
        )
    if adapter == "descriptor_branch" and desc_profile == "none":
        raise ValueError("adapter_mode_effective requires runtime.structure.descriptor_profile != none for deeponet_pod")
    dim = 0
    if desc_profile != "none":
        if adapter != "descriptor_branch":
            raise ValueError("deeponet_pod descriptor profile requires adapter_mode_effective=descriptor_branch")
        dim = _descriptor_dimension(
            checkpoint_meta, DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY, DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
            desc_profile, provider, case_specific, require_checkpoint_metadata,
        )
    return {
        DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY: dim,
        DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY: desc_profile,
    }


def validate_geom_deeponet_siren_descriptor_contract(
    *,
    input_mode: Any,
    adapter_mode: Any,
    descriptor_profile: Any,
    provider_mode: Any,
    checkpoint_meta: dict[str, Any] | None = None,
    case_specific: bool = False,
    require_checkpoint_metadata: bool = False,
) -> dict[str, Any]:
    """Validate the Geom-DeepONet-SIREN descriptor runtime lane."""

    mode = _norm_text(input_mode, default=TABLE_PLUS_STRUCTURE)
    adapter = _norm_text(adapter_mode, default="auto")
    desc_profile = _norm_text(descriptor_profile, default="none")
    provider = _norm_text(provider_mode, default="fixed")
    if mode != TABLE_PLUS_STRUCTURE:
        raise ValueError("geom_deeponet_siren requires runtime.input_mode=table_plus_structure for inference")
    if adapter != "hybrid_pack_descriptor":
        raise ValueError(
            "geom_deeponet_siren requires runtime.structure.adapter_mode_effective="
            "'hybrid_pack_descriptor' for inference"
        )
    if desc_profile == "none":
        raise ValueError("geom_deeponet_siren requires runtime.structure.descriptor_profile != none for inference")
    dim = _descriptor_dimension(
        checkpoint_meta, GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY,
        GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY, desc_profile,
        provider, case_specific, require_checkpoint_metadata,
    )
    return {
        GEOM_DEEPONET_SIREN_DESCRIPTOR_DIM_EFFECTIVE_KEY: dim,
        GEOM_DEEPONET_SIREN_DESCRIPTOR_PROFILE_EFFECTIVE_KEY: desc_profile,
    }


@dataclass(frozen=True)
class EvaluationProtocol:
    mode: str = "single"
    primary_split: str = "interp"
    primary_metric: str = "surrogate_quality_score"
    objective_mode: str = "min"
    target_vars: tuple[str, ...] = ()
    region_bands: dict[str, Any] = field(default_factory=dict)
    interp_weight: float = 0.5
    extrap_weight: float = 0.5

    @property
    def split_names(self) -> tuple[str, ...]:
        if self.mode == "single":
            return ("random",)
        if self.mode == "primary_axis":
            return (self.primary_split,)
        if self.mode == "dual_axis":
            return ("interp", "extrap")
        raise ValueError(f"Unsupported evaluation mode: {self.mode!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "primary_split": self.primary_split,
            "primary_metric": self.primary_metric,
            "objective_mode": self.objective_mode,
            "target_vars": list(self.target_vars),
            "region_bands": dict(self.region_bands),
            "interp_weight": float(self.interp_weight),
            "extrap_weight": float(self.extrap_weight),
        }


def build_product_manifest(
    *,
    split: dict[str, Any] | None = None,
    resolved: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the nested product manifest from an existing resolved payload."""

    payload = dict(resolved or {})
    training_keys = {
        "evaluation_protocol",
        "effective_steps_per_model",
        "loss_protocol_effective",
        "loss_protocol_version",
        "loss_protocol_definition_hash",
        "loss_protocol_effective_config",
    }
    physics_keys = {
        "diagnostics_effective",
        "spatial_error_audit_effective",
        "spatial_error_boundary_type_breakdown_effective",
        "spatial_error_region_bands_effective",
    }
    physics = {
        key: value
        for key, value in payload.items()
        if key in physics_keys or key.startswith("physics_")
    }
    artifacts: dict[str, Any] = {"split": dict(split or {})}
    if "split" in payload:
        artifacts["split_config"] = payload["split"]
    if "artifact_hashes" in payload:
        artifacts["artifact_hashes"] = payload["artifact_hashes"]
    return {
        "input_mode": extract_input_mode_metadata(payload),
        "physics": physics,
        "training": {key: payload[key] for key in sorted(training_keys) if key in payload},
        "artifacts": artifacts,
    }
