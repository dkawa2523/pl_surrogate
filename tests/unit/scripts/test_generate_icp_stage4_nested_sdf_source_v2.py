from experiments.icp_stage4.scripts.generate_icp_stage4_nested_sdf_source_v2 import make_config


def test_nested_sdf_source_contract() -> None:
    cfg = make_config(smoke=False)
    assert cfg["dataset"]["cond_columns"] == ["nncoil", "pp", "pp0"]
    assert cfg["models"]["unet"]["input_features"]["features"][-2:] == [
        "part_sdf_union",
        "part_source_sum",
    ]
    assert cfg["runtime"]["structure"]["feature_profile"] == "icp_coil_sdf_source_v2"
