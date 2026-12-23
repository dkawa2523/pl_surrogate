"""Generate the dimension-input control for the formal axisymmetric U-Net."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any



ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.icp_stage4.scripts.generate_icp_stage4_axisymmetric_neumann_v4 import (
    make_config as make_union_sdf,
)

from experiments.icp_stage4.scripts.generate_icp_stage4_response_inventory_v1 import set_input_profile
from plasma_surrogate.core.config import write_config


OUT = ROOT / "configs/experimental/icp_stage4/generated_axisymmetric_dimension_v4"
STUDY = "icp_stage4_axisymmetric_dimension_v4"
DIMENSION_COLUMNS = ["llcoil", "rrc", "nncoil", "rrce", "zzc", "pp", "pp0"]


def make_config(*, smoke: bool) -> dict[str, Any]:
    benchmark = make_union_sdf(smoke=smoke)
    suffix = "_smoke" if smoke else ""
    case_name = f"{STUDY}{suffix}"

    benchmark["run_dir"] = f"runs/{case_name}"
    benchmark["eval"]["protocol_variant"] = case_name
    benchmark["dataset"]["cond_columns"] = list(DIMENSION_COLUMNS)

    set_input_profile(benchmark, "geom_v1_mainline")

    metadata = benchmark["metadata"]
    metadata.update(
        {
            "study": STUDY,
            "case_name": case_name,
            "formal_model_name": (
                "ICP Axisymmetric Response-Scale U-Net v4 (dimension control)"
            ),
            "formal_status": "matched_dimension_comparison_control",
            "formal_specification": "README_ICP.md",
            "comparison_reference": "icp_stage4_axisymmetric_neumann_v4",
            "comparison_role": "dimension",
            "comparison_change": "input_representation_only",
            "comparison_control": (
                "same_dataset_split_seed_architecture_boundary_loss_optimizer_"
                "epochs_batch"
            ),
            "representation": "complete_regular_layout_dimension_vector",
            "count_input_contract": "explicit_nncoil_condition",
            "structure_signal": "static_chamber_plus_dimension_condition_vector",
        }
    )
    metadata.pop("source_reduction", None)
    metadata.pop("source_scaling", None)
    metadata.pop("structure_holdout_seed_contract", None)
    return benchmark


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for smoke in (True, False):
        suffix = "_smoke" if smoke else ""
        path = OUT / f"benchmark_{STUDY}{suffix}.yaml"
        write_config(path, make_config(smoke=smoke), base_dir=ROOT)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
