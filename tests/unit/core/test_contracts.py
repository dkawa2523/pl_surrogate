from __future__ import annotations

import pytest

from plasma_surrogate.core.contracts import (
    EvaluationProtocol,
    build_product_manifest,
    validate_geom_deeponet_siren_descriptor_contract,
    validate_pod_descriptor_contract,
)


def test_validate_pod_descriptor_contract_rejects_table_only_descriptor() -> None:
    with pytest.raises(ValueError, match="table_only"):
        validate_pod_descriptor_contract(
            input_mode="table_only",
            adapter_mode="none",
            descriptor_profile="struct_desc_v1",
        )


def test_validate_geom_deeponet_siren_descriptor_contract_returns_checkpoint_dim() -> None:
    meta = validate_geom_deeponet_siren_descriptor_contract(
        input_mode="table_plus_structure",
        adapter_mode="hybrid_pack_descriptor",
        descriptor_profile="struct_desc_v1",
        provider_mode="parametric_parts",
        checkpoint_meta={
            "geom_deeponet_siren_descriptor_dim_effective": 8,
            "geom_deeponet_siren_descriptor_profile_effective": "struct_desc_v1",
        },
        require_checkpoint_metadata=True,
    )

    assert meta["geom_deeponet_siren_descriptor_dim_effective"] == 8


def test_evaluation_protocol_serializes_target_and_region_policy() -> None:
    protocol = EvaluationProtocol(
        mode="dual_axis",
        primary_split="interp",
        primary_metric="surrogate_quality_score",
        objective_mode="min",
        target_vars=("ne", "ni", "Te", "phi"),
        region_bands={"mode": "fixed_px", "boundary_in_px": 2.0},
        interp_weight=0.5,
        extrap_weight=0.5,
    )

    payload = protocol.as_dict()

    assert payload["mode"] == "dual_axis"
    assert payload["target_vars"] == ["ne", "ni", "Te", "phi"]
    assert payload["region_bands"]["boundary_in_px"] == 2.0


def test_product_manifest_groups_contract_domains_without_flat_compatibility() -> None:
    resolved = {
        "input_mode_effective": "table_only",
        "structure_feature_profile_effective": "none",
        "structure_adapter_mode_effective": "none",
        "geometry_provider_mode_effective": "fixed",
        "target_schema_hash": "target123",
        "feature_schema_hash": "feature456",
        "effective_steps_per_model": {"unet": 1},
        "diagnostics_effective": {"spatial": {"enabled": True}},
        "artifact_hashes": {"lock_hash": "abc"},
        "split": {"seed": 3, "ratios": [0.7, 0.2, 0.1]},
    }

    manifest = build_product_manifest(split={"train": [0]}, resolved=resolved)

    assert manifest["input_mode"]["input_mode_effective"] == "table_only"
    assert manifest["training"]["effective_steps_per_model"] == {"unet": 1}
    assert manifest["physics"]["diagnostics_effective"] == {"spatial": {"enabled": True}}
    assert manifest["artifacts"]["split"] == {"train": [0]}
    assert manifest["artifacts"]["split_config"] == {"seed": 3, "ratios": [0.7, 0.2, 0.1]}
    assert manifest["artifacts"]["artifact_hashes"]["lock_hash"] == "abc"
    assert "compatibility" not in manifest
