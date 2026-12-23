"""Generate the count-neutral union-SDF/source U-Net configuration."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.icp_stage4.scripts.generate_regular_layout_representation_v1 import (
    make_config as make_regular,
)

from experiments.icp_stage4.scripts.generate_icp_stage4_response_inventory_v1 import set_input_profile
from plasma_surrogate.core.config import write_config


OUT = ROOT / "configs/experimental/icp_stage4/generated_count_neutral_sdf_v3"
STUDY = "icp_stage4_count_neutral_sdf_v3"

# The current dataset has 12 structure groups for each coil count (2--6).
# With the existing grouped splitter, seed 51 retains every count in both
# validation and test without introducing a study-specific split algorithm.
COUNT_COVERAGE_SEED = 51


def make_config(*, smoke: bool) -> dict[str, Any]:
    cfg = make_regular(representation="union_sdf", smoke=smoke, batch_size=16)
    suffix = "_smoke" if smoke else ""
    case_name = f"{STUDY}{suffix}"

    cfg["run_dir"] = f"runs/{case_name}"
    cfg["eval"]["protocol_variant"] = case_name
    cfg["dataset"]["cond_columns"] = ["pp", "pp0"]
    cfg["preprocessing"]["split"]["structure_holdout"]["seed"] = COUNT_COVERAGE_SEED

    set_input_profile(cfg, "icp_coil_sdf_source_mean_v3")
    cfg["metadata"].update(
        {
            "study": STUDY,
            "case_name": case_name,
            "representation": "union_sdf_plus_count_mean_coil_source",
            "count_input_contract": "implicit_geometry_only_no_nncoil_condition",
            "source_reduction": "mean_over_active_equal_strength_coils",
            "source_scaling": "none_bounded_channel_contract",
            "structure_holdout_seed_contract": "count_2_to_6_coverage_in_val_and_test",
            "structure_holdout_seed": COUNT_COVERAGE_SEED,
        }
    )
    return cfg


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for smoke in (True, False):
        suffix = "_smoke" if smoke else ""
        path = OUT / f"benchmark_{STUDY}{suffix}.yaml"
        write_config(path, make_config(smoke=smoke), base_dir=ROOT)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
