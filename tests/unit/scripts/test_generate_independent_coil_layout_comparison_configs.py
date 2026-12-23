from __future__ import annotations

from experiments.icp_stage4.scripts.generate_independent_coil_layout_comparison_configs import build_configs


def test_paired_configs_differ_only_in_structure_representation_contract() -> None:
    configs = build_configs()
    dimension = configs["icp_stage4_independent_coil_layout_v1_dimension"]
    sdf = configs["icp_stage4_independent_coil_layout_v1_union_sdf"]

    assert dimension["models"]["unet"]["epochs"] == sdf["models"]["unet"]["epochs"] == 70
    assert dimension["models"]["unet"]["model_cfg"] == sdf["models"]["unet"]["model_cfg"]
    assert dimension["train"]["loss"] == sdf["train"]["loss"]
    assert dimension["preprocessing"]["split"] == sdf["preprocessing"]["split"]
    assert dimension["dataset"]["split_group_column"] == "layout_id"
    assert dimension["preprocessing"]["split"]["structure_holdout"]["group_key"] == "split_group"
    assert dimension["dataset"]["root"] == sdf["dataset"]["root"]
    assert dimension["dataset"]["cond_columns"][-2:] == ["pp", "pp0"]
    assert sdf["dataset"]["cond_columns"] == ["pp", "pp0"]
    assert dimension["runtime"]["structure"]["feature_profile"] == "geom_v1_mainline"
    assert sdf["runtime"]["structure"]["feature_profile"] == "icp_coil_union_sdf_v1"
