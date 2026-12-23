from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from plasma_surrogate.cli.main import main
from plasma_surrogate.core.config import read_config, write_config
from tests._config_presets import (
    default_target_transforms_four_field_example,
    runtime_table_only,
    runtime_table_plus_structure,
)
from tests._runtime_requirements import require_torch_runtime


@pytest.mark.torch_runtime
@pytest.mark.parametrize(
    ("name", "model_cfg", "bad"),
    [
        ("global_mlp", {"hidden": [6], "dropout": 0.0}, {"droput": 0.4}),
        ("fno", {"n_modes": 2, "spectral_cfg": {"width": 8, "n_layers": 1}}, {"spectral_cfg": {"dropuot": 0.4}}),
        (
            "deeponet_pod",
            {"hidden": [6, 4], "basis": {"rank": 2}, "coeff_loss_weight": 0.2},
            {"coeff_loss_weigth": 0.4},
        ),
    ],
)
def test_cli_rejects_unused_settings_then_trains_and_reuses_valid_settings(
    tmp_path: Path, monkeypatch, name, model_cfg, bad
):
    require_torch_runtime()
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    run = tmp_path / name
    cfg = {
        "run_dir": str(run),
        "runtime": runtime_table_plus_structure(feature_profile="geom_v1_mainline", adapter_mode="grid_pack")
        if name == "fno"
        else runtime_table_only(),
        "dataset": {"type": "synthetic", "n_cases": 10, "height": 8, "width": 8, "cond_dim": 3, "seed": 3},
        "preprocessing": {
            "split": {"seed": 1, "ratios": [0.6, 0.2, 0.2]},
            "scalers": {"target_transforms": default_target_transforms_four_field_example()},
            "coord_features": {
                "enabled": name == "fno",
                **({"channels_from_profile": "geom_v1_mainline"} if name == "fno" else {}),
            },
        },
        "inference": {"single": {"cond": {"c0": 0.3, "c1": 0.4, "c2": 0.5}}, "qoi": {"enabled": False}},
        "seed": 7,
        "models": {name: {"epochs": 1, "lr": 0.001, "model_cfg": model_cfg}},
    }
    path = tmp_path / f"{name}.yaml"
    write_config(path, cfg, base_dir=tmp_path)
    assert main(["prepare", "--config", str(path)]) == 0
    invalid = deepcopy(cfg)
    invalid["models"][name]["model_cfg"].update(bad)
    write_config(path, invalid, base_dir=tmp_path)
    with pytest.raises(ValueError, match=r"model_cfg.*(droput|dropuot|coeff_loss_weigth)"):
        main(["fit", "--config", str(path)])
    assert not (run / "checkpoints" / "weights.npz").exists()
    invalid = deepcopy(cfg)
    invalid["models"][name]["epocs"] = 200
    write_config(path, invalid, base_dir=tmp_path)
    with pytest.raises(ValueError, match=r"models\..*epocs"):
        main(["fit", "--config", str(path)])
    assert not (run / "checkpoints" / "weights.npz").exists()
    for key in (
        "model_cfg",
        "selection",
        *(("grad_scale", "grad_clip", "output_head_refresh") if name == "global_mlp" else ()),
    ):
        invalid = deepcopy(cfg)
        invalid["models"][name][key] = []
        write_config(path, invalid, base_dir=tmp_path)
        with pytest.raises(ValueError, match=rf"models\.{name}\.{key} must be a mapping"):
            main(["fit", "--config", str(path)])
    cfg["seed"] = 91
    write_config(path, cfg, base_dir=tmp_path)
    assert main(["fit", "--config", str(path)]) == 0
    assert main(["predict", "--config", str(path)]) == 0
    meta = json.loads((run / "checkpoints" / "meta.json").read_text())
    assert read_config(run / "resolved_config.yaml")["seed"] == meta["effective_seed"] == 91
    if name == "global_mlp":
        assert meta["model_cfg"]["hidden"] == [6] and meta["model_cfg"]["dropout"] == 0.0
    elif name == "fno":
        assert meta["model_cfg"]["spectral_cfg"]["width"] == 8 and meta["model_cfg"]["spectral_cfg"]["n_layers"] == 1
    else:
        assert meta["model_cfg"]["hidden"] == [6, 4] and meta["model_cfg"]["coeff_loss_weight"] == 0.2
    fields = next((run / "inference" / "single").glob("*/fields_phys.npz"))
    with np.load(fields) as arrays:
        assert {"ne", "ni", "Te", "phi"}.issubset(arrays.files)
        assert all(np.all(np.isfinite(arrays[key])) for key in arrays.files)
