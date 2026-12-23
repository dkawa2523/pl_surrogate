from experiments.icp_stage4.scripts.generate_icp_stage4_axisymmetric_neumann_v4 import (
    make_config,
)


def test_axisymmetric_neumann_v4_changes_only_boundary_and_epoch_budget() -> None:
    benchmark = make_config(smoke=False)

    assert benchmark["models"]["unet"]["epochs"] == 120
    assert benchmark["models"]["unet"]["model_cfg"]["conv_cfg"][
        "response_scale_cfg"
    ]["radial_padding_mode"] == "axisymmetric_neumann"
    assert benchmark["dataset"]["cond_columns"] == ["pp", "pp0"]
    assert benchmark["runtime"]["structure"]["feature_profile"] == (
        "icp_coil_sdf_source_mean_v3"
    )
    assert benchmark["preprocessing"]["split"]["structure_holdout"]["seed"] == 51
    assert benchmark["metadata"]["formal_model_name"] == (
        "ICP Axisymmetric Response-Scale U-Net v4"
    )
    assert benchmark["metadata"]["formal_status"] == "adopted_current_icp_unet"
    assert benchmark["metadata"]["formal_specification"] == "README_ICP.md"
    assert "epoch_budget_changed" in benchmark["metadata"]["comparison_control"]


def test_axisymmetric_neumann_v4_smoke_remains_short() -> None:
    assert make_config(smoke=True)["models"]["unet"]["epochs"] == 2
