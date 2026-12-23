from __future__ import annotations

import pytest

from plasma_surrogate.core.target_groups import TargetGroup
from plasma_surrogate.train.selection import (
    resolve_selection_group_weights,
    resolve_selection_target_groups,
)
from plasma_surrogate.train.target_contracts import validate_mainline_selection_contract


def _schema() -> dict:
    return {
        "targets": [
            {"id": "electron_density", "role": "density_electron", "field_family": "density"},
            {"id": "ion_density", "role": "density_ion", "field_family": "density"},
            {"id": "temperature", "role": "temperature", "field_family": "temperature"},
            {"id": "potential", "role": "potential", "field_family": "electrostatic"},
        ]
    }




def test_group_selection_rejects_missing_schema() -> None:
    with pytest.raises(ValueError, match="target_role_schema.targets"):
        resolve_selection_target_groups(output_vars=["a"], target_role_schema={})


def test_group_selection_filters_full_schema_to_the_model_output_subset() -> None:
    groups = resolve_selection_target_groups(
        output_vars=["electron_density", "temperature"],
        target_role_schema=_schema(),
    )

    assert {name: group.targets for name, group in groups.items()} == {
        "density": ("electron_density",),
        "temperature": ("temperature",),
    }


def test_group_selection_rejects_incomplete_or_overlapping_model_groups() -> None:
    with pytest.raises(ValueError, match="cover every output exactly once"):
        resolve_selection_target_groups(
            output_vars=["a", "b"],
            model_target_groups={"only_a": TargetGroup("only_a", ("a",), "test")},
        )
    with pytest.raises(ValueError, match="cover every output exactly once"):
        resolve_selection_target_groups(
            output_vars=["a", "b"],
            model_target_groups={
                "first": TargetGroup("first", ("a", "b"), "test"),
                "second": TargetGroup("second", ("a",), "test"),
            },
        )


def test_group_selection_weights_are_strict() -> None:
    groups = resolve_selection_target_groups(
        output_vars=["electron_density", "ion_density", "temperature", "potential"],
        target_role_schema=_schema(),
    )
    with pytest.raises(ValueError, match="unknown groups"):
        resolve_selection_group_weights({"bad": 1.0}, groups=groups, cfg_prefix="models.fno")
    with pytest.raises(ValueError, match="missing groups"):
        resolve_selection_group_weights({"density": 1.0}, groups=groups, cfg_prefix="models.fno")




def test_mainline_selection_contract_accepts_spatial_objective_mode() -> None:
    weights = validate_mainline_selection_contract(
        selection_cfg={
            "mode": "best_val_spatial_objective",
            "spatial": {
                "point_weight": 1.0,
                "gradient_weight": 0.2,
                "boundary_weight": 0.0,
            },
        },
        target_vars=["electron_density", "ion_density"],
        cfg_prefix="models.fno",
    )

    assert weights == {"electron_density": 0.5, "ion_density": 0.5}
