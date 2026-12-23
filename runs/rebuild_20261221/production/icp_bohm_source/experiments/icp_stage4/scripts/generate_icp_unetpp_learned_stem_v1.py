"""Generate the one-shot SDF learned-downsampling-stem experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.icp_stage4.scripts.generate_icp_unetpp_bohm_case_v1 import (
    RECIPES as CANDIDATES, make_config, write_recipe,
)

RUN_ROOT = ROOT / "runs/icp_unetpp_learned_stem_v1_frozen"
RECIPES = {model: recipes[0] for model, recipes in CANDIDATES.items()}


def make_learned_stem_config(*, model: str, stage: str, run_root: Path = RUN_ROOT) -> dict[str, Any]:
    if model not in RECIPES:
        raise ValueError(f"unsupported model: {model}")
    cfg = make_config(
        representation="sdf", model=model, recipe=RECIPES[model], stage=stage, run_root=run_root,
    )
    model_cfg = cfg["models"][model]
    response_cfg = model_cfg["model_cfg"]["conv_cfg"]["response_scale_cfg"]
    response_cfg["downsampling_stem"] = "learned_stride2_v1"
    recipe = RECIPES[model]["recipe"]
    case_name = f"icp_unetpp_learned_stem_v1_{stage}_sdf_{model}_{recipe}"
    cfg["eval"]["protocol_variant"] = case_name
    cfg["metadata"].update(
        {
            "study": "icp_unetpp_learned_stem_v1",
            "case_name": case_name,
            "improvement": "learned_full_resolution_stride2_stem",
            "one_shot_recipe": True,
            "acceptance_reference": "icp_axisymmetric_dimension_sdf_bohm_model_case_v1_sdf_unet",
        }
    )
    return cfg


def write_configs(run_root: Path = RUN_ROOT) -> list[Path]:
    return [
        write_recipe(run_root, make_learned_stem_config(model=model, stage=stage, run_root=run_root))
        for stage in ("smoke", "full") for model in RECIPES
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    for output in write_configs(parser.parse_args().run_root):
        print(output)
