from experiments.icp_stage4.scripts.generate_icp_stage4_axisymmetric_dimension_v4 import (
    DIMENSION_COLUMNS,
    make_config,
)
from experiments.icp_stage4.scripts.generate_icp_stage4_axisymmetric_neumann_v4 import (
    make_config as make_union_sdf,
)


def test_dimension_v4_changes_only_the_input_representation() -> None:
    dimension = make_config(smoke=False)
    sdf = make_union_sdf(smoke=False)

    assert dimension["dataset"]["cond_columns"] == DIMENSION_COLUMNS
    assert dimension["models"]["unet"]["input_features"]["features"] == [
        "x", "y", "mask_plasma", "distance_signed", "distance_any",
    ]
    assert dimension["runtime"]["structure"]["provider_mode"] == "fixed"
    assert dimension["runtime"]["structure"]["feature_profile"] == "geom_v1_mainline"
    assert dimension["models"]["unet"]["epochs"] == sdf["models"]["unet"]["epochs"] == 120
    assert dimension["train"]["unet_like"]["batch_size_cases"] == sdf["train"]["unet_like"]["batch_size_cases"]
    assert dimension["models"]["unet"]["model_cfg"] == sdf["models"]["unet"]["model_cfg"]
    assert dimension["train"]["loss"] == sdf["train"]["loss"]
    assert dimension["preprocessing"]["split"] == sdf["preprocessing"]["split"]
    assert dimension["metadata"]["comparison_change"] == "input_representation_only"


def test_dimension_v4_smoke_keeps_the_matched_contract() -> None:
    benchmark = make_config(smoke=True)
    assert benchmark["models"]["unet"]["epochs"] == 2
    assert benchmark["dataset"]["cond_columns"] == DIMENSION_COLUMNS
    assert benchmark["models"]["unet"]["model_cfg"]["conv_cfg"][
        "response_scale_cfg"
    ]["radial_padding_mode"] == "axisymmetric_neumann"
