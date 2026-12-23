from __future__ import annotations

import pytest
import json
from pathlib import Path

import numpy as np

from plasma_surrogate.models.checkpoint import load_checkpoint, save_checkpoint
from tests._runtime_requirements import require_torch_runtime
from plasma_surrogate.models.uno.simple_uno import UNOBaseline

pytestmark = pytest.mark.torch_runtime


def _uno_cfg() -> dict[str, object]:
    return {"width": 16, "n_layers": 2, "dropout": 0.0}


def test_uno_reflect_padding_preserves_output_shape() -> None:
    require_torch_runtime()
    model = UNOBaseline(
        input_dim=3,
        grid_shape=(9, 13),
        out_channels=2,
        output_keys=["density", "temperature"],
        input_feature_channels=["x", "y"],
        n_modes=3,
        uno_cfg={**_uno_cfg(), "padding_fraction": 0.1, "padding_mode": "reflect"},
        backend="torch",
    )
    model.set_static_spatial_features(np.zeros((9, 13, 2), dtype=np.float32))
    out = model.forward(np.zeros((2, 3), dtype=np.float32))
    assert out.shape == (2, 2, 9, 13)


def test_uno_rejects_non_positive_n_modes() -> None:
    require_torch_runtime()
    with pytest.raises(ValueError, match="models.u_no.model_cfg.n_modes must be >= 1"):
        UNOBaseline(
            input_dim=3,
            grid_shape=(8, 8),
            out_channels=2,
            output_keys=["density", "temperature"],
            input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
            n_modes=0,
            uno_cfg=_uno_cfg(),
            backend="torch",
        )


def test_uno_checkpoint_load_rejects_non_positive_n_modes(tmp_path: Path) -> None:
    require_torch_runtime()
    model = UNOBaseline(
        input_dim=3,
        grid_shape=(8, 8),
        out_channels=2,
        output_keys=["density", "temperature"],
        input_feature_channels=["x", "y", "mask_plasma", "distance_signed", "distance_any"],
        n_modes=3,
        uno_cfg=_uno_cfg(),
        backend="torch",
    )
    ckpt_dir = tmp_path / "ckpt_uno_invalid_n_modes"
    save_checkpoint(model, ckpt_dir)
    meta_path = ckpt_dir / "meta.json"
    payload = json.loads(meta_path.read_text(encoding="utf-8"))
    payload["model_cfg"]["n_modes"] = 0
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="models.u_no.model_cfg.n_modes must be >= 1"):
        load_checkpoint(ckpt_dir)
