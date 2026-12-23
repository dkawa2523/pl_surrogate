from __future__ import annotations

import pytest
import json
from pathlib import Path

import numpy as np
import yaml

from plasma_surrogate.cli.main import main
from tests._config_presets import (
    default_target_transforms_four_field_example,
    runtime_table_plus_structure,
)
from tests._runtime_requirements import require_torch_runtime

pytestmark = pytest.mark.torch_runtime


def test_train_deeponet_pde_coupled_smoke(tmp_path: Path):
    require_torch_runtime()
    run_dir = tmp_path / "deeponet_pde_train"
    cfg = {
        "run_dir": str(run_dir),
        "runtime": runtime_table_plus_structure(feature_profile="geom_v1_mainline", adapter_mode="auto"),
        "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "cond_dim": 3, "seed": 9},
        "preprocessing": {
            "split": {"seed": 1, "ratios": [0.6, 0.2, 0.2]},
            "scalers": {
                "target_transforms": default_target_transforms_four_field_example(),
            },
            "coord_features": {
                "enabled": True,
                "channels_from_profile": "geom_v1_mainline",
            },
            "sampling": {
                "deeponet": {
                    "tasks": {
                        "poisson_head": {"n_sensors": 8, "n_queries": 64, "seed": 5},
                        "boundary_operator": {
                            "n_sensors": 12,
                            "n_queries": 16,
                            "seed": 6,
                            "primary_qoi_key": "Gamma_i",
                        },
                    }
                }
            },
        },
        "inference": {
            "single": {"enabled": True, "cond": {"c0": 0.3, "c1": 0.4, "c2": 0.5}},
            "qoi": {"uniformity": {"target": "ne"}},
        },
        "models": {
            "deeponet_plasma": {
                "phi_mode": "deeponet_poisson",
                "stage1": {"epochs": 2, "lr": 0.01, "freeze_poisson_head": True, "freeze_boundary_operator": True},
                "stage2": {"epochs": 2, "lr": 0.005, "freeze_poisson_head": False, "freeze_boundary_operator": False},
            }
        },
        "train": {
            "epochs": 4,
            "lr": 0.01,
            "physics": {
                "enabled": True,
                "terms": {
                    "poisson": {"weight": 0.02},
                    "boundary_operator": {"weight": 0.01},
                },
                "boundary_operator": {
                    "enabled": True,
                    "mode": "operator_prior",
                    "primary_qoi_key": "Gamma_i",
                    "sample_idx_source": "boundary_operator.sensor_indices",
                },
            },
        },
    }
    cfg_path = tmp_path / "train_deeponet_pde.yaml"
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    assert main(["prepare", "--config", str(cfg_path)]) == 0
    assert main(["fit", "--config", str(cfg_path)]) == 0
    assert main(["predict", "--config", str(cfg_path)]) == 0
    assert main(["evaluate", "--config", str(cfg_path)]) == 0

    with (run_dir / "checkpoints" / "meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["model_type"] == "deeponet_plasma"
    for stage, trainable in [("stage1", False), ("stage2", True)]:
        audit = json.loads((run_dir / "train" / f"trainable_params_{stage}.json").read_text(encoding="utf-8"))
        names = {item["name"] for item in audit["trainable_params"]}
        assert ("boundary_operator.bias" in names) == trainable
        assert any(name.startswith("poisson_head.net.") for name in names) == trainable
    # The unfrozen boundary operator must have been included in AdamW.
    with np.load(run_dir / "checkpoints" / "weights.npz") as state:
        bias = state["torch::boundary_operator.bias"].item()
    assert bias != 0.0
    assert bias == meta["boundary_operator"]["bias"]
    assert (run_dir / "train" / "scalars" / "physics_terms.csv").exists()
    assert (run_dir / "train" / "scalars" / "optimization_diagnostics.csv").exists()
    fields_path = next((run_dir / "inference" / "single").glob("*/fields_phys.npz"))
    with np.load(fields_path) as fields:
        assert fields["phi"].shape == (1, 8, 8)
        assert np.all(np.isfinite(fields["phi"]))
        assert "rho_grid_proxy" in fields
        assert "rho_eff" not in fields
