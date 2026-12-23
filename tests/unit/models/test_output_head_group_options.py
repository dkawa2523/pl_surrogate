from __future__ import annotations

import pytest

from plasma_surrogate.models.heads.role_grouped import configure_output_head_metadata


def _schema() -> dict:
    return {
        "targets": [
            {"id": "electron_density", "field_family": "density", "role": "density_electron"},
            {"id": "plasma_potential", "field_family": "electrostatic", "role": "potential"},
        ]
    }


def _configure(output_heads: dict):
    model = type("DummyModel", (), {})()
    configure_output_head_metadata(
        model,
        output_heads=output_heads,
        output_keys=["electron_density", "plasma_potential"],
        target_role_schema=_schema(),
        cfg_prefix="models.fno",
    )
    return model


@pytest.mark.parametrize(("mode", "options", "error"), [
    ("role_grouped", {"electrostatic": {"head": "poisson_hybrid"}}, "head must be"),
    ("role_grouped", {"not_a_group": {"head": "default"}}, "does not match a resolved target group"),
    ("role_grouped", {"density": {"head": "default", "alpha": 0.5}}, "unsupported keys"),
    ("shared", {"density": {"head": "default"}}, "group_options requires"),
])
def test_invalid_group_options(mode, options, error):
    with pytest.raises(ValueError, match=error):
        _configure({"mode": mode, "group_options": options})
