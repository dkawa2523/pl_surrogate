from __future__ import annotations

import sys
from pathlib import Path

import pytest

from experiments.icp_stage4.scripts.generate_icp_unetpp_bohm_case_v1 import RECIPES, make_config
from experiments.icp_stage4.scripts import (
    run_icp_unetpp_bohm_case_v1 as study, run_icp_unetpp_learned_stem_v1 as learned,
)
from experiments.icp_stage4.scripts.generate_icp_unetpp_learned_stem_v1 import make_learned_stem_config
from plasma_surrogate.core.config import read_config


def test_generated_config_preserves_icp_contract_and_switches_model() -> None:
    recipe = RECIPES["unetpp_attn"][1]
    cfg = make_config(
        representation="sdf", model="unetpp_attn", recipe=recipe, stage="tuning"
    )
    train = cfg["models"]["unetpp_attn"]
    conv = train["model_cfg"]["conv_cfg"]
    assert list(cfg["models"]) == ["unetpp_attn"]
    assert train["kind"] == "unetpp"
    assert cfg["eval_protocol"]["primary_split"] == "structure_holdout"
    assert train["epochs"] == 60
    assert train["selection"]["mode"] == "best_val_loss"
    assert conv["architecture"] == "response_scale"
    assert conv["response_scale_cfg"]["radial_padding_mode"] == "axisymmetric_neumann"
    assert conv["attention_cfg"]["reduction"] == 4
    assert cfg["runtime"]["structure"]["feature_profile"] == "icp_coil_sdf_source_mean_v3"


def test_dimension_input_contract_is_unchanged() -> None:
    cfg = make_config(
        representation="dimension",
        model="unetpp",
        recipe=RECIPES["unetpp"][0],
        stage="full",
    )
    assert cfg["dataset"]["cond_columns"] == ["llcoil", "rrc", "nncoil", "rrce", "zzc", "pp", "pp0"]
    assert cfg["models"]["unetpp"]["epochs"] == 120


def test_learned_stem_keeps_the_selected_attention_recipe():
    cfg = make_learned_stem_config(model="unetpp_attn", stage="smoke")
    conv = cfg["models"]["unetpp_attn"]["model_cfg"]["conv_cfg"]
    assert conv["response_scale_cfg"]["downsampling_stem"] == "learned_stride2_v1"
    assert conv["attention_cfg"]["reduction"] == 2


def test_bohm_ties_use_recipe_order_and_require_valid_loss(tmp_path, monkeypatch):
    study.write_configs(tmp_path)

    def verify(run, *, config):
        assert read_config(config)["run_dir"] == str(run)

    monkeypatch.setattr(study, "execution_seconds", verify)
    for model, recipes in RECIPES.items():
        for representation in ("dimension", "sdf"):
            for index, recipe in enumerate(recipes):
                run = tmp_path / "tuning" / representation / model / recipe["recipe"]
                run.mkdir(parents=True)
                table = run / "leaderboard.csv"
                table.write_text(
                    "validation_selection_metric,validation_selection_mode,validation_selection_reliable,"
                    f"validation_selection_value,surrogate_quality_score\nval_loss,min,true,0.2,{10 - index}\n"
                )
    study._select(tmp_path)
    for (_, model), winner in study._selected_full_runs(tmp_path).items():
        assert winner.name == RECIPES[model][0]["recipe"]
        verify(winner, config=study.config_path(tmp_path, winner))
    table.write_text(table.read_text().replace("true", "false"))
    with pytest.raises(ValueError, match="unreliable"):
        study._validation_loss(run)


@pytest.mark.parametrize("runner, stage, args", [(study, "smoke", ["--stages", "smoke"]), (learned, "full", [])])
def test_unetpp_studies_refuse_to_overwrite_unrecorded_runs(tmp_path, monkeypatch, runner, stage, args):
    configs = runner.write_configs(tmp_path)
    first = next(path for path in configs if path.is_relative_to(tmp_path / "configs" / stage))
    run = Path(read_config(first)["run_dir"])
    run.mkdir(parents=True)
    weights = run / "weights.npz"
    weights.write_bytes(b"previous experiment")
    monkeypatch.setattr(sys, "argv", ["study", "--run-root", str(tmp_path), *args])
    with pytest.raises(FileExistsError, match="new or empty"):
        runner.main()
    assert weights.read_bytes() == b"previous experiment"
    assert not (run.parent / ".records").exists()
