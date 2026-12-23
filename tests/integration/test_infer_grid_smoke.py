"""Round-trip spatial models through the real CLI and their fitted transforms."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from plasma_surrogate.cli.main import main
from plasma_surrogate.models.checkpoint import load_checkpoint
from plasma_surrogate.models.cno.simple_cno import CNOBaseline
from plasma_surrogate.models.uno.simple_uno import UNOBaseline
from tests._config_presets import runtime_table_plus_structure
from tests._runtime_requirements import require_torch_runtime

pytestmark = pytest.mark.torch_runtime

CHANNELS = ["x", "y", "mask_plasma", "distance_signed", "distance_any"]
CONV = {"base_channels": 8, "depth": 2, "upsample_mode": "bilinear", "nested_skip": True}
COORD = {"cond_hidden": [16, 16], "latent_dim": 12, "decoder_hidden": [24, 24]}


def _ffno(local_skip):
    return {
        "n_modes": 3,
        "spectral_cfg": {
            "width": 16, "n_layers": 2, "dealias_ratio": 0.67, "taper_alpha": 4.0,
            "skip_filter": "match_spectral",
            "factorized_cfg": {"enabled": True, "mode": "separable_1d", "share_weights": False},
            "local_skip_cfg": {"enabled": local_skip, "init_scale": 0.0},
        },
    }


@pytest.mark.parametrize("name,model_cfg", [
    ("cno", {"cno_cfg": {"width": 16, "n_layers": 2, "dropout": 0.0, "kernel_size": 3}}),
    ("u_no", {"n_modes": 3, "uno_cfg": {"width": 16, "n_layers": 2, "dropout": 0.0}}),
    ("ffno", _ffno(False)),
    ("ffno", _ffno(True)),
    ("unetpp", {"conv_cfg": CONV, "output_heads": {"mode": "shared"}}),
    ("unetpp_attn", {
        "conv_cfg": {**CONV, "attention_cfg": {"enabled": True, "reduction": 2, "gate_activation": "sigmoid"}},
        "output_heads": {"mode": "shared"},
    }),
    ("coord_mlp_fourier", {
        **COORD, "decoder_activation": "gelu",
        "embedding": {"type": "fourier", "n_frequencies": 4, "include_raw": True, "frequency_scale": 10.0},
    }),
    ("coord_mlp_siren", {
        **COORD, "embedding": {"type": "none"},
        "siren": {
            "enabled": True, "fusion": "split_add", "w0_initial": 10.0, "w0_hidden": 1.0,
            "fusion_cfg": {"cond_gain_init": 0.7, "point_gain_init": 1.3, "branch_norm": True},
        },
    }),
])
def test_grid_checkpoint_and_cli_inference(tmp_path: Path, name: str, model_cfg: dict):
    require_torch_runtime()
    run = tmp_path / name
    transforms = {
        key: {"value_transform": "identity", "scaler": "zscore", "fit_scope": "all", "clip": {"mode": "none"}}
        for key in ("ne", "ni", "Te", "phi")
    }
    fit = {"enabled": True, "fit_scope": "train_split", "mask_scope": "plasma_plus_band"}
    features = {"enabled": True, "channels_from_profile": "geom_v1_mainline", "distance_transform_stats": fit}
    settings = {
        "target_family": "allvars",
        "input_features": {
            "mode": "geom_feature_pack", "features": CHANNELS, "distance_transform": {"mode": "raw"},
        },
        "model_cfg": dict(model_cfg),
    }
    if name == "unetpp_attn":
        settings["kind"] = "unetpp"
    if name.startswith("coord_mlp"):
        features["scaling"] = {**fit, "mode": "zscore"}
    else:
        settings["selection"] = {"mode": "best_val_loss"}
        settings["model_cfg"]["backend"] = "torch"
    cfg = {
        "run_dir": str(run), "runtime": runtime_table_plus_structure(adapter_mode="auto"),
        "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "cond_dim": 3,
                    "seed": 9 if name in {"cno", "u_no"} else 5},
        "preprocessing": {
            "split": {"seed": 1, "ratios": [0.6, 0.2, 0.2]},
            "scalers": {"target_transforms": transforms}, "coord_features": features,
        },
        "models": {name: settings},
        "train": {
            "epochs": 2, "lr": 0.01, "physics": {"enabled": False},
            "unet_like": {"batch_size_cases": 4, "shuffle_cases": True},
        },
        "inference": {
            "single": {"enabled": True, "cond": {"c0": 0.3, "c1": 0.4, "c2": 0.5}},
            "qoi": {"uniformity": {"target": "ne"}},
        },
    }
    path = tmp_path / "request.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for command in ("prepare", "fit", "predict"):
        assert main([command, "--config", str(path)]) == 0

    loaded = load_checkpoint(run / "checkpoints")
    assert loaded.model_type == settings.get("kind", name)
    assert loaded.input_feature_channels == CHANNELS
    if name in {"cno", "u_no"}:
        assert isinstance(loaded, CNOBaseline if name == "cno" else UNOBaseline)
    if name.startswith("coord_mlp"):
        assert loaded.model_cfg["embedding"]["type"] == model_cfg["embedding"]["type"]
        if name == "coord_mlp_siren":
            assert "decoder_activation" not in loaded.model_cfg
            assert loaded.model_cfg["embedding"] == {"type": "none"}
    case, = (run / "inference/single").iterdir()
    for filename in ("fields_model.npz", "fields_phys.npz"):
        with np.load(case / filename) as fields:
            for target in transforms:
                assert fields[target].shape == (1, 8, 8)
                assert np.isfinite(fields[target]).all()
