from __future__ import annotations

import csv
from pathlib import Path
import subprocess
import sys

import pytest

from plasma_surrogate.core.config import read_config
from plasma_surrogate.pipeline.runtime_context import model_names
from scripts import prepare_gec_ccp_nn_operator_comparison_v1_configs as module
from tests._runtime_requirements import require_torch_runtime


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "prepare_gec_ccp_nn_operator_comparison_v1_configs.py"
MODELS = (
    "global_mlp",
    "global_resmlp",
    "global_densemlp",
    "unet",
    "fno",
    "ffno",
    "u_no",
    "deeponet_pod",
)


SPATIAL_FEATURES = [
    "x", "y", "mask_plasma", "distance_signed", "distance_any", "normal_x", "normal_y",
    "curvature_proxy", "boundary_band", "part_sdf_nearest", "part_sdf_second", "part_gap_proxy",
    "solid_proximity",
]


def test_comparison_config_defaults_are_the_frozen_three_seed_matrix(monkeypatch) -> None:
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])

    args = module._parse_args()

    assert tuple(module.MODELS) == MODELS
    assert args.seeds == [411, 412, 413]
    assert args.out_config_root == (
        "configs/experimental/gec_ccp_nn_operator_comparison_v1"
    )
    assert args.run_root == "runs/gec_ccp_nn_operator_comparison_v1"
    assert args.protocol_prefix == "gec_ccp_nn_operator_comparison_v1"


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    directory = tmp_path_factory.mktemp("comparison")
    output = directory / "configs"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out-config-root", str(output),
         "--run-root", str(directory / "runs"), "--dataset-root", str(directory / "dataset"),
         "--seeds", "412", "--protocol-prefix", "gec_ccp_nn_operator_comparison_v2",
         "--models", *MODELS, "deeponet_plasma", "cno", "unetpp"],
        cwd=directory, check=True, capture_output=True, text=True,
    )
    with (output / "config_matrix.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["model_id"] for row in rows] == [*MODELS, "deeponet_plasma", "cno", "unetpp"]
    configs = {}
    for row in rows:
        model = row["model_id"]
        assert row["selection_split"] == "interp_validation_only"
        assert row["test_metrics_used_for_config"] == "False"
        assert row["protocol_prefix"] == "gec_ccp_nn_operator_comparison_v2"
        cfg = read_config(row["config"])
        assert Path(cfg["run_dir"]) == directory / "runs" / "seed_412" / "n78" / model
        assert Path(cfg["dataset"]["root"]) == directory / "dataset"
        configs[model] = cfg
    return configs


def test_prepare_comparison_configs_share_spatial_protocol_and_input_contracts(generated) -> None:
    for model, benchmark in generated.items():
        assert model_names(benchmark) == [model]
        assert benchmark["task_spec"]["grid_spec"]["coord_units"] == {"r": "m", "z": "m"}
        assert benchmark["seed"] == 412
        assert benchmark["dataset"]["index_csv"] == "index_78.csv"
        assert benchmark["dataset"]["cond_columns"] == ["PP0", "Td", "gamma", "PA"]
        preprocessing = benchmark["preprocessing"]
        assert preprocessing["coord_features"]["scaling"]["channel_modes"]["solid_proximity"] == "zscore"
        assert preprocessing["split"]["seed"] == 7
        assert preprocessing["split"]["interp_mode"] == "marginal"
        assert benchmark["eval_protocol"] == {"mode": "primary_axis", "primary_split": "interp"}
        assert benchmark["eval"]["protocol_variant"] == f"{model}_gec_ccp_nn_operator_comparison_v2_n78_seed412"

        loss = benchmark["train"]["loss"]
        assert loss["protocol"] == "plasma_surrogate_v3"
        assert loss["supervised"]["type"] == "huber"
        assert loss["supervised"]["mask"] == "plasma_only"
        assert loss["supervised"]["normalization"] == "sample_mean"
        assert loss["supervised"]["spatial"] == {
            "gradient_weight": 0.1,
            "gradient_spacing": [1.0, 1.0],
            "multiscale_weight": 0.05,
            "multiscale_scales": [2, 4],
            "boundary_weight": 0.25,
            "boundary_band_px": 2.0,
            "boundary_distance_channels": ["distance_any", "part_sdf_nearest"],
        }
        assert loss["group_weighting"] == {"mode": "uniform_by_group"}

        section = benchmark["models"][model]
        assert section["selection"]["mode"] == "best_val_spatial_objective"
        assert section["selection"]["weights"] == {
            "ne": 0.25,
            "ni": 0.25,
            "Te": 0.25,
            "phi": 0.25,
        }
        runtime = benchmark["runtime"]
        structure = runtime["structure"]
        if model.startswith("global_"):
            assert benchmark["preprocessing"]["coord_features"]["usage"] == "supervision_only"
            assert runtime["input_mode"] == "table_only"
            assert structure["adapter_mode"] == "none"
            assert "early_stopping" not in section["selection"]
        elif model == "deeponet_pod":
            assert runtime["input_mode"] == "table_plus_structure"
            assert structure["adapter_mode"] == "descriptor_branch"
            assert structure["descriptor_profile"] == "struct_desc_v2"
        else:
            assert runtime["input_mode"] == "table_plus_structure"
            expected = "coord_pack" if model == "deeponet_plasma" else "grid_pack"
            assert structure["adapter_mode"] == expected
            assert section["input_features"]["features"] == SPATIAL_FEATURES


def test_comparison_model_specific_settings_match_the_frozen_design(generated) -> None:
    def section(model: str) -> dict:
        return generated[model]["models"][model]

    assert section("global_mlp")["model_cfg"]["hidden"] == [128, 128]
    assert section("global_mlp")["lr"] == pytest.approx(6.0e-4)

    res = section("global_resmlp")
    assert res["epochs"] == 220
    assert res["model_cfg"] == {
        "backend": "torch",
        "width": 48,
        "blocks": 3,
        "activation": "gelu",
        "dropout": 0.02,
        "weight_decay": 1.0e-4,
        "residual_scale": 0.5,
    }
    dense = section("global_densemlp")
    assert dense["model_cfg"]["width"] == 48
    assert dense["model_cfg"]["blocks"] == 3
    assert dense["model_cfg"]["growth_rate"] == 12

    unet = section("unet")
    assert unet["model_cfg"]["conv_cfg"]["base_channels"] == 48
    assert unet["model_cfg"]["conv_cfg"]["upsample_mode"] == "resize_conv"

    fno = section("fno")
    assert fno["epochs"] == 200
    assert fno["model_cfg"]["n_modes"] == 12
    assert fno["model_cfg"]["spectral_cfg"]["width"] == 96

    ffno = section("ffno")
    assert ffno["model_cfg"]["n_modes"] == 16
    assert ffno["model_cfg"]["spectral_cfg"]["factorized_cfg"] == {
        "enabled": True,
        "mode": "separable_1d",
        "share_weights": False,
    }

    uno = section("u_no")
    assert uno["model_cfg"]["n_modes"] == 12
    assert uno["model_cfg"]["uno_cfg"]["width"] == 96

    pod = section("deeponet_pod")
    assert pod["epochs"] == 260
    assert pod["model_cfg"]["hidden"] == [192, 192]
    assert pod["model_cfg"]["branch"] == module.POD_BRANCH
    assert pod["model_cfg"]["basis"] == {
        "rank": 24,
        "min_rank": 6,
        "energy_threshold": pytest.approx(0.99999),
        "coeff_std_floor_rel": pytest.approx(0.01),
        "fit_scope": "train_only",
        "per_var": True,
        "center": True,
    }
    for name, epochs, lr in (("deeponet_plasma", 160, 8e-4), ("unetpp", 120, 4e-4), ("cno", 80, 8e-4)):
        assert section(name)["epochs"] == epochs
        assert section(name)["lr"] == pytest.approx(lr)
    plasma = section("deeponet_plasma")["model_cfg"]
    assert plasma["branch_mode"] == "cond_only"
    assert "sensor_pool_mode" not in plasma


@pytest.mark.torch_runtime
def test_committed_comparison_model_configs_construct_the_registered_models() -> None:
    require_torch_runtime()
    from plasma_surrogate.models.factory import build_model_from_name
    from plasma_surrogate.models.deeponet.pod_deeponet_torch import (
        normalize_pod_deeponet_model_cfg,
    )

    config_root = (
        ROOT
        / "configs"
        / "experimental"
        / "gec_ccp_nn_operator_comparison_v1"
        / "seed_412"
        / "n78"
    )
    for model in MODELS:
        path = config_root / f"{model}.yaml"
        model_cfg = read_config(path)["models"][model]["model_cfg"]
        if model == "deeponet_pod":
            normalized = normalize_pod_deeponet_model_cfg(
                model_cfg,
            )
            assert normalized["basis"]["rank"] == 24
            continue
        built = build_model_from_name(
            model_name=model,
            input_dim=4,
            grid_shape=(20, 20),
            model_cfg=model_cfg,
            seed=412,
            out_channels=4,
            output_keys=["ne", "ni", "Te", "phi"],
            unet_feature_channels=(
                SPATIAL_FEATURES if model not in {"global_mlp", "global_resmlp", "global_densemlp"} else None
            ),
        )
        assert built is not None
