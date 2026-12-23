"""Generate the three-condition ICP vacuum-field learning study."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


from plasma_surrogate.core.config import write_config


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.icp_stage4.scripts.generate_icp_stage4_response_inventory_v1 import field_protocol

OUT = ROOT / "configs/experimental/icp_stage4/generated_vacuum_density_v1"


def build_config(*, condition: str, smoke: bool = False) -> dict[str, Any]:
    if condition not in {"occupancy_control", "vacuum_point", "vacuum_spatial"}:
        raise ValueError(f"unknown condition: {condition}")
    run_suffix = "_smoke" if smoke else ""
    use_vacuum = condition != "occupancy_control"
    profile = "icp_vacuum_field_v1" if use_vacuum else "icp_coil_source_v1"
    bench = field_protocol(smoke=smoke, profile=profile)
    bench["run_dir"] = f"runs/icp_stage4_vacuum_density_v1/{condition}{run_suffix}/unet"
    bench["dataset"]["root"] = (
        "data/outputs_icp_stage4_enriched_360_csv_npz_vacuum_field_v1"
        if use_vacuum
        else "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1"
    )
    bench["eval"]["protocol_variant"] = f"icp_stage4_vacuum_density_v1_{condition}{run_suffix}"
    spatial = bench["train"]["loss"]["supervised"]["spatial"]
    spatial.update(gradient_normalization="target_rms", gradient_epsilon=0.05)
    if condition == "vacuum_spatial":
        spatial.update(gradient_weight=0.05, multiscale_weight=0.02)
    bench["metadata"] = {
        "study": "icp_stage4_vacuum_density_v1",
        "condition": condition,
        "off_state_policy": "train_ignited_359_and_report_case_g012_op01_separately",
        "target_space": "physical_linear_zscore_no_clip",
        "structure_signal": (
            "deterministic_unit_current_axisymmetric_vacuum_field"
            if use_vacuum
            else "coil_occupancy_control"
        ),
        "no_simulation_output_as_input": True,
        "shape_loss": condition == "vacuum_spatial",
    }
    return bench


def main() -> None:
    for condition in ("occupancy_control", "vacuum_point", "vacuum_spatial"):
        for smoke in (False, True):
            suffix = "_smoke" if smoke else ""
            write_config(
                OUT / f"benchmark_icp_stage4_vacuum_density_v1_{condition}_unet{suffix}.yaml",
                build_config(condition=condition, smoke=smoke), base_dir=ROOT,
            )


if __name__ == "__main__":
    main()
