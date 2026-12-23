"""Generate the count-neutral U-Net with an axisymmetric r=0 boundary."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.icp_stage4.scripts.generate_icp_stage4_count_neutral_sdf_v3 import (
    make_config as make_count_neutral,
)

from plasma_surrogate.core.config import write_config


OUT = ROOT / "configs/experimental/icp_stage4/generated_axisymmetric_neumann_v4"
STUDY = "icp_stage4_axisymmetric_neumann_v4"


def make_config(*, smoke: bool) -> dict[str, Any]:
    # Keep the reference experiment's data, split and objective together.
    benchmark = make_count_neutral(smoke=smoke)
    unet = benchmark["models"]["unet"]
    suffix = "_smoke" if smoke else ""
    case_name = f"{STUDY}{suffix}"

    benchmark["run_dir"] = f"runs/{case_name}"
    benchmark["eval"]["protocol_variant"] = case_name
    unet["epochs"] = 2 if smoke else 120
    response_cfg = unet["model_cfg"]["conv_cfg"][
        "response_scale_cfg"
    ]
    response_cfg["radial_padding_mode"] = "axisymmetric_neumann"
    benchmark["metadata"].update(
        {
            "study": STUDY,
            "case_name": case_name,
            "formal_model_name": "ICP Axisymmetric Response-Scale U-Net v4",
            "formal_status": "adopted_current_icp_unet",
            "formal_specification": "README_ICP.md",
            "radial_boundary_r0": "cell_centered_axisymmetric_neumann_reflection",
            "outer_radial_boundary": "zero_padding_unchanged",
            "axial_boundary": "zero_padding_unchanged",
            "training_epochs": 2 if smoke else 120,
            "comparison_baseline": "icp_stage4_count_neutral_sdf_v3",
            "comparison_change": "r0_padding_and_epoch_budget_only",
            "comparison_control": (
                "same_current_dataset_split_seed_architecture_loss_batch; "
                "radial_padding_and_epoch_budget_changed"
            ),
        }
    )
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
