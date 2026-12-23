from __future__ import annotations

from experiments.icp_stage4.scripts.generate_regular_layout_representation_v1 import make_config


def test_representation_configs_are_fair_except_for_input_representation() -> None:
    dimension = make_config(representation="dimension", smoke=False)
    sdf = make_config(representation="union_sdf", smoke=False)

    assert dimension["dataset"]["root"] == sdf["dataset"]["root"]
    assert dimension["dataset"]["index_csv"] == sdf["dataset"]["index_csv"] == "index_ignited.csv"
    assert dimension["preprocessing"]["split"] == sdf["preprocessing"]["split"]
    assert dimension["models"]["unet"]["epochs"] == sdf["models"]["unet"]["epochs"] == 70
    assert dimension["train"]["unet_like"]["batch_size_cases"] == sdf["train"]["unet_like"]["batch_size_cases"] == 16
    assert dimension["models"]["unet"]["model_cfg"] == sdf["models"]["unet"]["model_cfg"]
    assert dimension["train"]["loss"] == sdf["train"]["loss"]
    assert dimension["dataset"]["cond_columns"][-2:] == sdf["dataset"]["cond_columns"] == ["pp", "pp0"]


def test_smoke_changes_only_execution_scale() -> None:
    smoke = make_config(representation="union_sdf", smoke=True)
    full = make_config(representation="union_sdf", smoke=False)

    assert smoke["models"]["unet"]["epochs"] == 2
    assert full["models"]["unet"]["epochs"] == 70
    assert smoke["train"]["unet_like"]["batch_size_cases"] == full["train"]["unet_like"]["batch_size_cases"]
