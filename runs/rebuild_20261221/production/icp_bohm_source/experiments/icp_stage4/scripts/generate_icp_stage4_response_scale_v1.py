"""Generate the skip-free response-scale ICP U-Net replacement."""

from __future__ import annotations

import sys
from pathlib import Path


from plasma_surrogate.core.config import write_config

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.icp_stage4.scripts.generate_icp_stage4_response_inventory_v1 import response_scale_config

OUT = ROOT / "configs/experimental/icp_stage4/generated_response_scale_v1"


def main() -> None:
    for smoke in (False, True):
        suffix = "_smoke" if smoke else ""
        path = OUT / f"benchmark_icp_stage4_response_scale_v1_unet{suffix}.yaml"
        write_config(path, response_scale_config(smoke=smoke), base_dir=ROOT)


if __name__ == "__main__":
    main()
