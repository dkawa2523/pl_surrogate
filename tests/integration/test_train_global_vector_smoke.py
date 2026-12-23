from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.pipeline.workflows import execute
from plasma_surrogate.models.mlp.global_vector_mlp import GlobalVectorMLP
from plasma_surrogate.train.trainer import Trainer
from tests._config_presets import (
    default_target_transforms_four_field_example,
    runtime_table_only,
)
from tests._runtime_requirements import require_torch_runtime


pytestmark = pytest.mark.torch_runtime


@pytest.mark.parametrize("model_type", ["global_resmlp", "global_densemlp"])
def test_global_vector_mlp_uses_the_shared_global_training_lane(
    tmp_path,
    model_type: str,
) -> None:
    require_torch_runtime()
    rng = np.random.default_rng(31)
    cond = rng.normal(size=(18, 3)).astype(np.float32)
    signal = 0.6 * cond[:, :1] - 0.25 * cond[:, 1:2] + 0.1 * cond[:, 2:3]
    target = np.repeat(signal, 2 * 3 * 2, axis=1).astype(np.float32)
    model_cfg: dict[str, object] = {
        "width": 8,
        "blocks": 1,
        "dropout": 0.0,
        "weight_decay": 0.0,
    }
    if model_type == "global_resmlp":
        model_cfg["residual_scale"] = 1.0
    else:
        model_cfg["growth_rate"] = 4

    model = GlobalVectorMLP(
        model_type=model_type,
        input_dim=3,
        grid_shape=(3, 2),
        out_channels=2,
        output_keys=["density", "potential"],
        model_cfg=model_cfg,
        seed=31,
    )
    output = Trainer(tmp_path / model_type).run_global(
        model,
        cond[:14],
        target[:14],
        cond[14:],
        target[14:],
        epochs=2,
        lr=1.0e-3,
        batch_size_cases=7,
        seed=31,
        output_head_refresh_cfg={
            "enabled": True,
            "every_n_epochs": 1,
            "ridge": 1.0e-3,
        },
        cfg_prefix=f"train.{model_type}",
    )

    assert len(output.history) == 2
    assert all(np.isfinite(float(row["train_loss"])) for row in output.history)
    assert all(np.isfinite(float(row["val_loss"])) for row in output.history)
    assert model.predict_fields(cond[14:])["density"].shape == (4, 1, 3, 2)
    diagnostics_path = tmp_path / model_type / "scalars" / "optimization_diagnostics.csv"
    assert diagnostics_path.exists()
    with diagnostics_path.open("r", encoding="utf-8") as handle:
        diagnostics = list(csv.DictReader(handle))
    assert len(diagnostics) == 2
    assert all(float(row["head_refresh_applied"]) == 1.0 for row in diagnostics)


def test_global_vector_mlp_cli_keeps_routing_options_out_of_model_cfg(
    tmp_path: Path,
) -> None:
    require_torch_runtime()
    run_dir = tmp_path / "run"
    cfg_path = tmp_path / "global_resmlp.yaml"
    cfg = {
        "run_dir": str(run_dir),
        "runtime": runtime_table_only(),
        "dataset": {
            "type": "synthetic",
            "n_cases": 8,
            "height": 4,
            "width": 4,
            "cond_dim": 3,
            "seed": 41,
        },
        "preprocessing": {
            "split": {"seed": 41, "ratios": [0.6, 0.2, 0.2]},
            "axis_schema": {"mode": "steady", "harmonics": 1},
            "scalers": {
                "target_transforms": default_target_transforms_four_field_example(),
            },
        },
        "inference": {
            "single": {"enabled": False},
            "batch": {"enabled": False},
            "optimize": {"enabled": False},
        },
        "seed": 41,
        "models": {
            "global_resmlp": {
                "model_cfg": {
                    "width": 8,
                    "blocks": 1,
                    "dropout": 0.0,
                    "residual_scale": 1.0,
                },
            }
        },
        "train": {"epochs": 1, "lr": 1.0e-3},
    }
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    execute("prepare", cfg_path)
    execute("fit", cfg_path)

    meta = json.loads((run_dir / "checkpoints" / "meta.json").read_text(encoding="utf-8"))
    assert meta["model_type"] == "global_resmlp"
    assert meta["model_cfg"]["width"] == 8
