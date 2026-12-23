from experiments.icp_stage4.scripts.generate_icp_stage4_count_neutral_sdf_v3 import (
    COUNT_COVERAGE_SEED,
    make_config,
)
from plasma_surrogate.preprocessing.runner import _is_mask_like_channel


def test_count_neutral_sdf_v3_contract() -> None:
    cfg = make_config(smoke=False)

    assert cfg["dataset"]["cond_columns"] == ["pp", "pp0"]
    assert cfg["models"]["unet"]["input_features"]["features"][-2:] == [
        "part_sdf_union",
        "part_source_mean",
    ]
    assert cfg["runtime"]["structure"]["feature_profile"] == (
        "icp_coil_sdf_source_mean_v3"
    )
    assert cfg["preprocessing"]["split"]["structure_holdout"]["seed"] == COUNT_COVERAGE_SEED
    assert cfg["models"]["unet"]["epochs"] == 70
    assert cfg["train"]["unet_like"]["batch_size_cases"] == 16


def test_count_mean_source_uses_bounded_no_scale_contract() -> None:
    assert _is_mask_like_channel("part_source_mean")
    assert not _is_mask_like_channel("part_source_sum")
