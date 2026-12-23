from __future__ import annotations

from typing import Any

from plasma_surrogate.benchmark import runner as runner_mod
from plasma_surrogate.core.input_modes import (
    build_input_mode_effective_metadata,
)
def _table_plus_structure_meta() -> dict[str, Any]:
    meta = build_input_mode_effective_metadata(
        {
            "runtime": {
                "input_mode": "table_plus_structure",
                "structure": {
                    "feature_profile": "geom_v1_mainline",
                    "descriptor_profile": "none",
                    "adapter_mode": "grid_pack",
                    "provider_mode": "fixed",
                },
            }
        }
    )
    meta["target_schema_hash"] = "target-schema-test"
    meta["feature_schema_hash"] = "feature-schema-test"
    return meta


def test_inject_input_mode_metadata_into_row_adds_all_effective_keys(assert_input_mode_metadata_keys) -> None:
    row = {"model_id": "ffno"}
    meta = _table_plus_structure_meta()
    runner_mod._inject_input_mode_metadata_into_row(
        row=row,
        input_mode_meta=meta,
    )
    assert_input_mode_metadata_keys(row)
    for key, value in meta.items():
        assert row[key] == value
    assert row["structure_input_kind_effective"] == "static_grid_features"
    assert row["has_case_varying_structure_inputs_effective"] is False


def test_inject_input_mode_metadata_into_row_rejects_missing_key() -> None:
    row = {"model_id": "ffno"}
    meta = _table_plus_structure_meta()
    meta.pop("geometry_provider_mode_effective")
    try:
        runner_mod._inject_input_mode_metadata_into_row(
            row=row,
            input_mode_meta=meta,
        )
    except ValueError as exc:
        assert "geometry_provider_mode_effective" in str(exc)
    else:
        raise AssertionError("expected ValueError when required key is missing")
