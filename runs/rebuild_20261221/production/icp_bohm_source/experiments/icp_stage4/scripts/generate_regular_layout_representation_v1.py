"""Generate fair dimension-vs-union-SDF U-Net configs on current ICP data."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.icp_stage4.scripts.generate_icp_stage4_response_inventory_v1 import (
    make_config as make_response_inventory, set_input_profile,
)

from plasma_surrogate.core.config import write_config


OUT = ROOT / "configs/experimental/icp_stage4/generated_regular_layout_representation_v1"
STUDY = "icp_stage4_regular_layout_representation_v1"


def make_config(*, representation: str, smoke: bool, batch_size: int = 16) -> dict[str, Any]:
    if representation not in {"dimension", "union_sdf"}:
        raise ValueError("representation must be dimension or union_sdf")
    cfg = make_response_inventory(smoke=smoke)
    suffix = "_smoke" if smoke else ""
    case_name = f"{STUDY}_{representation}{suffix}"
    cfg["run_dir"] = f"runs/{case_name}"
    cfg["eval"]["protocol_variant"] = case_name
    cfg["train"]["unet_like"]["batch_size_cases"] = int(batch_size)
    cfg["models"]["unet"]["epochs"] = 2 if smoke else 70

    if representation == "dimension":
        cfg["dataset"]["cond_columns"] = ["llcoil", "rrc", "nncoil", "rrce", "zzc", "pp", "pp0"]
        set_input_profile(cfg, "geom_v1_mainline")
    else:
        set_input_profile(cfg, "icp_coil_union_sdf_v1")

    cfg["metadata"].update(
        {
            "study": STUDY,
            "case_name": case_name,
            "comparison_role": representation,
            "representation": (
                "complete_regular_layout_dimension_vector"
                if representation == "dimension"
                else "order_invariant_union_signed_distance_field"
            ),
            "comparison_control": "same_current_dataset_split_seed_architecture_loss_epochs_batch",
            "speed_change": f"batch_size_cases_{batch_size}_from_previous_8",
        }
    )
    return cfg


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for representation in ("dimension", "union_sdf"):
        for smoke in (True, False):
            suffix = "_smoke" if smoke else ""
            path = OUT / f"benchmark_{STUDY}_{representation}{suffix}.yaml"
            write_config(path, make_config(representation=representation, smoke=smoke), base_dir=ROOT)
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
