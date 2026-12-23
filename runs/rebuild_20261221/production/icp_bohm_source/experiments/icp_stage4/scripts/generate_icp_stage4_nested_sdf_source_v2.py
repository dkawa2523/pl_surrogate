"""Generate the topology-aware SDF/source U-Net configuration."""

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


OUT = ROOT / "configs/experimental/icp_stage4/generated_nested_sdf_source_v2"


def make_config(*, smoke: bool) -> dict[str, Any]:
    cfg = make_regular(representation="union_sdf", smoke=smoke, batch_size=16)
    suffix = "_smoke" if smoke else ""
    case_name = f"icp_stage4_nested_sdf_source_v2{suffix}"
    cfg["run_dir"] = f"runs/{case_name}"
    cfg["eval"]["protocol_variant"] = case_name
    cfg["dataset"]["cond_columns"] = ["nncoil", "pp", "pp0"]
    set_input_profile(cfg, "icp_coil_sdf_source_v2")
    cfg["metadata"].update({
        "study": "icp_stage4_nested_sdf_source_v2",
        "case_name": case_name,
        "representation": "union_sdf_plus_additive_coil_source_and_explicit_count",
        "optimization_contract": "nested_active_count_equal_height",
    })
    return cfg


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for smoke in (True, False):
        suffix = "_smoke" if smoke else ""
        path = OUT / f"benchmark_icp_stage4_nested_sdf_source_v2{suffix}.yaml"
        write_config(path, make_config(smoke=smoke), base_dir=ROOT)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
