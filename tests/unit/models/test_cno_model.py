from __future__ import annotations

import pytest

from plasma_surrogate.models.cno.simple_cno import CNOBaseline
from tests._runtime_requirements import require_torch_runtime


@pytest.mark.torch_runtime
def test_cno_rejects_even_kernel_size() -> None:
    require_torch_runtime()
    with pytest.raises(ValueError, match="kernel_size must be odd"):
        CNOBaseline(
            input_dim=3,
            grid_shape=(8, 8),
            out_channels=2,
            output_keys=["density", "temperature"],
            input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
            cno_cfg={"width": 16, "n_layers": 2, "dropout": 0.0, "kernel_size": 4},
            backend="torch",
        )
