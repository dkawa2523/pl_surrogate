from __future__ import annotations


import pytest

from plasma_surrogate.core.input_modes import (
    build_input_mode_effective_metadata,
)
from plasma_surrogate.data.geometry_provider import FixedGeometryProvider
from plasma_surrogate.infer import Predictor
from plasma_surrogate.preprocessing.schema import AxisSchema, CondSchema


def _table_only_meta() -> dict[str, object]:
    return build_input_mode_effective_metadata(
        {
            "runtime": {
                "input_mode": "table_only",
                "structure": {
                    "feature_profile": "none",
                    "adapter_mode": "none",
                    "provider_mode": "fixed",
                },
            }
        }
    )


@pytest.mark.torch_runtime
@pytest.mark.parametrize("model_type", ["cno", "cno_operator_unet", "u_no"])
def test_grid_models_reject_table_only(tmp_path, geometry_root, model_type):
    from tests._runtime_requirements import require_torch_runtime

    require_torch_runtime()
    from plasma_surrogate.models.cno.operator_unet import CNOOperatorUNet
    from plasma_surrogate.models.cno.simple_cno import CNOBaseline
    from plasma_surrogate.models.uno.simple_uno import UNOBaseline

    common = {
        "input_dim": 3, "grid_shape": (8, 8), "backend": "torch",
        "input_feature_channels": ["x", "y", "mask_plasma", "distance_signed", "distance_any"],
    }
    if model_type == "cno":
        model = CNOBaseline(**common, cno_cfg={"width": 16, "n_layers": 2, "dropout": 0.0, "kernel_size": 3})
    elif model_type == "cno_operator_unet":
        model = CNOOperatorUNet(
            **common,
            cno_operator_unet_cfg={"width": 8, "depth": 2, "blocks_per_level": 1, "max_width": 16, "dropout": 0.0, "kernel_size": 3},
        )
    else:
        model = UNOBaseline(**common, n_modes=3, uno_cfg={"width": 16, "n_layers": 2, "dropout": 0.0})
    with pytest.raises(ValueError, match="table_only"):
        Predictor(
            model=model,
            cond_schema=CondSchema(order=["c0", "c1", "c2"]),
            axis_schema=AxisSchema(mode="steady"),
            geometry_provider=FixedGeometryProvider(geometry_root),
            output_dir=tmp_path / "inference",
            input_mode="table_only",
            input_mode_meta=_table_only_meta(),
        )
