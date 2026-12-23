"""Generate paired U-Net configs for the independent-coil comparison."""

from __future__ import annotations

import sys
from pathlib import Path


from plasma_surrogate.core.config import write_config


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.icp_stage4.scripts.generate_regular_layout_representation_v1 import make_config

STUDY = "icp_stage4_independent_coil_layout_v1"
OUTPUT = ROOT / "configs/experimental/icp_stage4/generated_independent_coil_layout_v1"
DATASET_ROOT = "data/outputs_icp_stage4_independent_coil_layout_v1_csv_npz"


def build_configs() -> dict[str, dict]:
    configs = {}
    for representation in ("dimension", "union_sdf"):
        cfg = make_config(representation=representation, smoke=False, batch_size=8)
        name = f"{STUDY}_{representation}"
        cfg["run_dir"] = f"runs/{name}"
        cfg["eval"]["protocol_variant"] = name
        dataset = cfg["dataset"]
        dataset.update(
            root=DATASET_ROOT, index_csv="index.csv",
            base_case_id_column="layout_id", split_group_column="layout_id",
        )
        cfg["preprocessing"]["split"]["structure_holdout"]["group_key"] = "split_group"
        metadata = cfg["metadata"]
        metadata.pop("speed_change")
        metadata.update(
            study=STUDY, case_name=name,
            comparison_control="same_dataset_split_seed_architecture_loss_epochs",
            high_fidelity_required=True, targets=["ne", "ni", "Te", "phi"],
            case_varying_structure_maps=representation == "union_sdf",
        )
        if representation == "dimension":
            dataset["cond_columns"] = [
                "nncoil", *(f"coil_r_center_{index:02d}" for index in range(1, 7)),
                "llcoil", "zzc", "pp", "pp0",
            ]
            metadata["representation"] = "complete_padded_dimension_vector"
        else:
            metadata["union_sdf_units"] = "grid_cells_after_dataset_rasterization"
        metadata["structure_condition_columns"] = dataset["cond_columns"][:-2]
        configs[name] = cfg
    return configs


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    configs = build_configs()
    for name, cfg in configs.items():
        path = OUTPUT / f"benchmark_{name}.yaml"
        write_config(path, cfg, base_dir=ROOT)
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
