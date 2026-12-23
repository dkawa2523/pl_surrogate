"""Generate matched dimension/SDF UNet++ Bohm-study configurations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


from plasma_surrogate.core.config import read_config, resolve_config_paths, write_config


ROOT = Path(__file__).resolve().parents[3]
RUN_ROOT = ROOT / "runs/icp_unetpp_bohm_case_v1_frozen"
sys.path.insert(0, str(ROOT))
from experiments.icp_stage4.scripts.generate_icp_stage4_axisymmetric_dimension_v4 import make_config as dimension
from experiments.icp_stage4.scripts.generate_icp_stage4_axisymmetric_neumann_v4 import make_config as union_sdf

BASES = {"dimension": dimension, "sdf": union_sdf}
RECIPES: dict[str, list[dict[str, Any]]] = {
    "unetpp": [
        {"recipe": "ch32_lr3e4", "base_channels": 32, "lr": 3.0e-4},
        {"recipe": "ch40_lr2e4", "base_channels": 40, "lr": 2.0e-4},
    ],
    "unetpp_attn": [
        {"recipe": "ch32_red2_lr3e4", "base_channels": 32, "reduction": 2, "lr": 3.0e-4},
        {"recipe": "ch32_red4_lr3e4", "base_channels": 32, "reduction": 4, "lr": 3.0e-4},
        {"recipe": "ch40_red2_lr2e4", "base_channels": 40, "reduction": 2, "lr": 2.0e-4},
        {"recipe": "ch40_red4_lr2e4", "base_channels": 40, "reduction": 4, "lr": 2.0e-4},
    ],
}


def make_config(
    *, representation: str, model: str, recipe: dict[str, Any], stage: str, run_root: Path = RUN_ROOT,
) -> dict[str, Any]:
    if representation not in BASES or model not in RECIPES:
        raise ValueError(f"unsupported representation/model: {representation}/{model}")
    if stage not in {"smoke", "tuning", "full"}:
        raise ValueError(f"unsupported stage: {stage}")
    # The study fixes the ignited-case split, including the two-epoch smoke check.
    cfg = BASES[representation](smoke=False)
    model_cfg = cfg["models"].pop("unet")
    model_cfg["kind"] = "unetpp"
    cfg["models"][model] = model_cfg
    epochs = {"smoke": 2, "tuning": 60, "full": 120}[stage]
    model_cfg["epochs"] = epochs
    model_cfg["lr"] = float(recipe["lr"])
    model_cfg["optimizer"]["lr"] = float(recipe["lr"])
    conv = model_cfg["model_cfg"]["conv_cfg"]
    conv.update(
        {
            "architecture": "response_scale",
            "base_channels": int(recipe["base_channels"]),
            "depth": 2,
            "upsample_mode": "resize_conv",
            "nested_skip": True,
            "deep_supervision": {"enabled": False},
        }
    )
    if model == "unetpp_attn":
        conv["attention_cfg"] = {
            "enabled": True,
            "reduction": int(recipe["reduction"]),
            "gate_activation": "sigmoid",
        }
    else:
        conv.pop("attention_cfg", None)
    recipe_name = str(recipe["recipe"])
    case_name = f"icp_unetpp_bohm_case_v1_{stage}_{representation}_{model}_{recipe_name}"
    cfg["run_dir"] = str(run_root.resolve() / stage / representation / model / recipe_name)
    cfg["eval"]["protocol_variant"] = case_name
    for key in ("formal_status", "formal_model_name", "formal_specification"):
        cfg["metadata"].pop(key, None)
    cfg["metadata"].update(
        {
            "study": "icp_unetpp_bohm_case_v1",
            "case_name": case_name,
            "stage": stage,
            "comparison_role": representation,
            "architecture_model": model,
            "architecture_recipe": recipe_name,
            "architecture_selection_split": "validation_only",
            "architecture_selection_primary": "validation_selection_value",
            "architecture_selection_tiebreak": "recipe_order",
            "training_epochs": epochs,
        }
    )
    return cfg


def config_path(run_root: Path, run: Path) -> Path:
    return run_root / "configs" / run.relative_to(run_root).with_suffix(".yaml")


def write_recipe(run_root: Path, cfg: dict[str, Any]) -> Path:
    path = config_path(run_root.resolve(), Path(cfg["run_dir"]))
    if not path.exists():
        write_config(path, cfg, base_dir=ROOT)
    elif read_config(path) != resolve_config_paths(cfg, ROOT):
        raise FileExistsError(f"Different recipe at {path}. Choose a new --run-root.")
    return path


def write_configs(run_root: Path = RUN_ROOT) -> list[Path]:
    outputs: list[Path] = []
    for representation in BASES:
        for model, recipes in RECIPES.items():
            for stage, selected_recipes in (
                ("smoke", recipes[:1]),
                ("tuning", recipes),
            ):
                for recipe in selected_recipes:
                    cfg = make_config(representation=representation, model=model, recipe=recipe,
                                      stage=stage, run_root=run_root)
                    outputs.append(write_recipe(run_root, cfg))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    for path in write_configs(parser.parse_args().run_root):
        print(path)


if __name__ == "__main__":
    main()
