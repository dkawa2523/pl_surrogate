from __future__ import annotations

import pytest

from plasma_surrogate.core.input_modes import (
    DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY,
    DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY,
    FEATURE_SCHEMA_HASH_KEY,
    checked_runtime_metadata,
    TABLE_ONLY,
    TABLE_PLUS_STRUCTURE,
    TARGET_SCHEMA_HASH_KEY,
    attach_runtime_schema_hashes,
    build_input_mode_effective_metadata,
    build_runtime_schema_hashes,
    input_mode_metadata_keys,
    merge_effective_runtime_metadata,
    normalize_input_mode_cfg,
    validate_input_mode_cfg,
    validate_runtime_metadata_contract,
)


def test_normalize_input_mode_cfg_product_default() -> None:
    out = normalize_input_mode_cfg({})
    assert out["runtime"]["input_mode"] == TABLE_PLUS_STRUCTURE
    assert out["runtime"]["structure"]["feature_profile"] == "none"
    assert out["runtime"]["structure"]["descriptor_profile"] == "none"
    assert out["runtime"]["structure"]["adapter_mode"] == "auto"
    assert out["runtime"]["structure"]["provider_mode"] == "fixed"


def test_validate_input_mode_cfg_rejects_invalid_mode() -> None:
    with pytest.raises(ValueError, match="runtime.input_mode"):
        validate_input_mode_cfg({"runtime": {"input_mode": "invalid_mode"}})


def test_validate_input_mode_cfg_rejects_structure_profiles_in_table_only() -> None:
    cfg = {
        "runtime": {
            "input_mode": TABLE_ONLY,
            "structure": {"feature_profile": "part_lite_v1"},
        }
    }
    with pytest.raises(ValueError, match="table_only"):
        validate_input_mode_cfg(cfg)


@pytest.mark.parametrize("profile", ["none", "geom_v1_mainline"])
def test_structure_profile_is_an_optional_recipe(profile):
    meta = build_input_mode_effective_metadata({"runtime": {"structure": {
        "feature_profile": profile, "descriptor_profile": "struct_desc_v1",
    }}})
    assert meta["structure_feature_profile_effective"] == profile
    assert meta["descriptor_profile"] == "struct_desc_v1"


def test_only_fitted_metadata_can_identify_a_saved_model():
    meta = build_input_mode_effective_metadata({"runtime": {"input_mode": TABLE_ONLY}})
    assert meta["structure_adapter_mode_effective"] == "none"
    with pytest.raises(ValueError, match=TARGET_SCHEMA_HASH_KEY):
        checked_runtime_metadata(meta)
    hashes = build_runtime_schema_hashes({"output_layout": {"vars": ["temperature"]}})
    fitted = attach_runtime_schema_hashes(meta, schema_hashes=hashes)
    assert set(fitted) == set(input_mode_metadata_keys())
    assert checked_runtime_metadata(fitted) == {**meta, **hashes}
    validate_runtime_metadata_contract(request_meta=fitted, checkpoint_meta=fitted)
    with pytest.raises(ValueError, match="must be concrete"):
        checked_runtime_metadata({**fitted, FEATURE_SCHEMA_HASH_KEY: "pending"})
    with pytest.raises(ValueError, match="expected='auto'.*got='none'"):
        validate_runtime_metadata_contract(
            request_meta=fitted, checkpoint_meta={**fitted, "structure_adapter_mode_effective": "auto"},
        )
    with pytest.raises(ValueError, match=TARGET_SCHEMA_HASH_KEY):
        validate_runtime_metadata_contract(request_meta=fitted, checkpoint_meta=meta)


def test_merge_effective_runtime_metadata_includes_model_internal_descriptor_keys():
    descriptor = {
        DEEPONET_POD_DESCRIPTOR_DIM_EFFECTIVE_KEY: 0,
        DEEPONET_POD_DESCRIPTOR_PROFILE_EFFECTIVE_KEY: "none",
    }
    assert merge_effective_runtime_metadata(runtime_meta={}, dispatch_meta=descriptor) == descriptor


def test_merge_effective_runtime_metadata_rejects_conflicting_values() -> None:
    runtime_meta = build_input_mode_effective_metadata(
        {"runtime": {"input_mode": TABLE_ONLY, "structure": {"feature_profile": "none", "adapter_mode": "none"}}}
    )
    with pytest.raises(ValueError, match="runtime metadata mismatch"):
        merge_effective_runtime_metadata(
            runtime_meta=runtime_meta,
            dispatch_meta={"input_mode_effective": "table_plus_structure"},
        )
