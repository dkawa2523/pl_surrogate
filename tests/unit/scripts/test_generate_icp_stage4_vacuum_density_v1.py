from __future__ import annotations

from experiments.icp_stage4.scripts.generate_icp_stage4_vacuum_density_v1 import (
    build_config,
)


def test_vacuum_conditions_keep_linear_targets_and_change_only_declared_contract() -> None:
    control = build_config(condition="occupancy_control")
    point = build_config(condition="vacuum_point")
    spatial = build_config(condition="vacuum_spatial")

    for bench in (control, point, spatial):
        assert bench["dataset"]["index_csv"] == "index_ignited.csv"
        assert [row["id"] for row in bench["dataset"]["targets"]] == ["ne", "ni", "Te", "phi"]
        for transform in bench["preprocessing"]["scalers"]["target_transforms"].values():
            assert transform["value_transform"] == "identity"
            assert transform["scaler"] == "zscore"
            assert transform["clip"] == {"mode": "none"}
        assert bench["models"]["unet"]["selection"] == {"mode": "best_val_loss"}

    assert point["models"]["unet"]["input_features"]["features"] == [
        "x", "y", "mask_plasma", "distance_signed", "distance_any",
        "vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit",
    ]
    point_spatial = point["train"]["loss"]["supervised"]["spatial"]
    final_spatial = spatial["train"]["loss"]["supervised"]["spatial"]
    assert point_spatial["gradient_weight"] == 0.0
    assert point_spatial["multiscale_weight"] == 0.0
    assert final_spatial["gradient_weight"] == 0.05
    assert final_spatial["multiscale_weight"] == 0.02
