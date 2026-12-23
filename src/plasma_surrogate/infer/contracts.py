"""Inference-time contract validation helpers."""

from __future__ import annotations

from typing import Any

from plasma_surrogate.core.input_modes import extract_input_mode_metadata
from plasma_surrogate.core.target_groups import resolve_target_groups
from plasma_surrogate.models.heads.role_grouped import (
    OUTPUT_HEAD_MODE_CUSTOM_GROUPS,
    OUTPUT_HEAD_MODE_ROLE_GROUPED,
    custom_groups_from_output_head_config,
    is_grouped_output_head_mode,
    output_head_strict_from_config,
    target_groups_from_metadata,
    target_groups_to_metadata,
)


def normalize_effective_meta_dict(raw: dict[str, Any] | None) -> dict[str, str]:
    normalized = {}
    for key, value in extract_input_mode_metadata(raw).items():
        text = str(value).strip().lower()
        if not text:
            raise ValueError(f"empty value for {key} is not allowed")
        normalized[key] = text
    return normalized


def validate_output_head_metadata_contract(
    *,
    model: Any,
    checkpoint_meta: dict[str, Any] | None,
    target_role_schema: dict[str, Any] | None,
) -> None:
    meta = dict(checkpoint_meta or {})
    if not meta:
        return
    meta_head_cfg = meta.get("model_cfg", {}).get("output_heads", {})
    checkpoint_mode = meta_head_cfg.get("mode", "shared")
    model_mode = str(getattr(model, "output_heads_mode", checkpoint_mode)).strip().lower() or "shared"
    if checkpoint_mode != model_mode:
        raise ValueError(
            "inference output head contract mismatch: "
            f"checkpoint mode={checkpoint_mode!r}, model mode={model_mode!r}"
        )
    if not is_grouped_output_head_mode(checkpoint_mode):
        return

    checkpoint_groups = meta_head_cfg.get("target_groups", [])
    if not checkpoint_groups:
        raise ValueError("inference grouped output head requires checkpoint target_groups metadata")
    checkpoint_group_metadata = target_groups_to_metadata(target_groups_from_metadata(checkpoint_groups))
    model_group_metadata = list(getattr(model, "target_groups_metadata", []) or [])
    if not model_group_metadata and getattr(model, "target_groups", None):
        model_group_metadata = target_groups_to_metadata(getattr(model, "target_groups"))
    if not model_group_metadata:
        raise ValueError("inference grouped output head requires model target_groups metadata")
    if model_group_metadata != checkpoint_group_metadata:
        raise ValueError(
            "inference output head contract mismatch: "
            "checkpoint target_groups differ from model target_groups"
        )

    schema = dict(target_role_schema or {})
    if not isinstance(schema.get("targets"), list) or not schema.get("targets"):
        return
    output_keys = [str(v) for v in list(getattr(model, "output_keys", []))]
    if checkpoint_mode == OUTPUT_HEAD_MODE_ROLE_GROUPED:
        runtime_groups = resolve_target_groups(output_vars=output_keys, target_role_schema=schema)
    elif checkpoint_mode == OUTPUT_HEAD_MODE_CUSTOM_GROUPS:
        strict = output_head_strict_from_config(meta_head_cfg, default=True)
        runtime_groups = resolve_target_groups(
            output_vars=output_keys,
            target_role_schema=schema,
            custom_groups=custom_groups_from_output_head_config(meta_head_cfg, cfg_prefix="checkpoint"),
            strict=strict,
            custom_groups_missing="error" if strict else "default",
            allow_empty_custom_groups=False,
        )
    else:
        return
    runtime_group_metadata = target_groups_to_metadata(runtime_groups)
    if checkpoint_group_metadata != runtime_group_metadata:
        raise ValueError(
            "inference output head contract mismatch: "
            "checkpoint target_groups differ from runtime target_role_schema"
        )


__all__ = ["normalize_effective_meta_dict", "validate_output_head_metadata_contract"]
