"""Build the GEC comparison directly from its common protocol and numerical recipes."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from plasma_surrogate.core.config import write_config

PROTOCOL = yaml.safe_load((ROOT / "configs/benchmarkrun_ext0520/gec.yaml").read_text(encoding="utf-8"))
MODEL_ORDER = tuple(PROTOCOL["recipes"])
DATASET = ROOT / "data/outputs_merged_td_csv_periodic_ext0520_v2"


def build_config(model, size, seed, run_root, dataset_root=DATASET, protocol_prefix="gec_ccp_spatial_v3"):
    cfg = copy.deepcopy(PROTOCOL["common"])
    recipe = copy.deepcopy(PROTOCOL["recipes"][model])
    cfg["run_dir"] = str(Path(run_root).resolve() / f"seed_{seed}" / f"n{size}" / model)
    cfg["seed"] = seed
    cfg["dataset"].update(root=str(Path(dataset_root).resolve()), index_csv=f"index_{size}.csv")
    cfg["eval"]["protocol_variant"] = f"{model}_{protocol_prefix}_n{size}"
    cfg["runtime"] = recipe["runtime"]
    if cfg["runtime"]["input_mode"] == "table_only":
        cfg["preprocessing"]["coord_features"]["usage"] = "supervision_only"
    if "unet_like" in recipe:
        cfg["train"]["unet_like"] = recipe["unet_like"]
    cfg["models"] = {model: recipe["model"]}
    return cfg


def spatial_v3(model: str, size: int, seed: int, run_root: Path, dataset_root=DATASET) -> dict:
    """The frozen three-model repeat changes budgets only, never the comparison population."""
    if size != 78 or model not in ("global_mlp", "deeponet_pod", "fno"):
        raise ValueError("The spatial-v3 repeat requires n78 and global_mlp, deeponet_pod or fno")
    cfg = build_config(model, size, seed, run_root, dataset_root)
    cfg["eval"]["protocol_variant"] += "_repeat"
    options = cfg["models"][model]
    selection = options["selection"]
    selection.update(eval_every_n_epochs=2, warmup_epochs=8)
    options.update(epochs=200, lr=0.0006)
    if model != "global_mlp":
        selection["early_stopping"] = {"enabled": True, "patience_epochs": 32, "min_delta": 0.0}
        options["lr"] = options["optimizer"]["lr"] = 0.0003
        if model == "deeponet_pod":
            options["epochs"] = 160
            options["model_cfg"]["basis"]["rank"] = 24
        else:
            options["optimizer"]["weight_decay"] = 0.0003
            options["model_cfg"]["spectral_cfg"]["width"] = 96
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--dataset-root", type=Path, default=DATASET)
    parser.add_argument("--sizes", nargs="+", type=int, choices=[27, 54, 78])
    parser.add_argument("--seeds", nargs="+", type=int, default=[411, 412, 413])
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER)
    parser.add_argument("--study", choices=["matrix", "spatial_v3"], default="matrix")
    args = parser.parse_args()
    build = spatial_v3 if args.study == "spatial_v3" else build_config
    if args.study == "spatial_v3":
        args.models = ["global_mlp", "deeponet_pod", "fno"] if args.models is None else args.models
        args.sizes = [78] if args.sizes is None else args.sizes
    else:
        args.models = args.models or MODEL_ORDER
        args.sizes = args.sizes or [27, 54, 78]
    if min(args.seeds) < 0 or any(len(set(v)) != len(v) for v in (args.seeds, args.sizes, args.models)):
        parser.error("Use nonnegative seeds and unique values within each list")
    for seed in args.seeds:
        for size in args.sizes:
            directory = args.run_root / "configs" / f"seed_{seed}" / f"n{size}"
            directory.mkdir(parents=True, exist_ok=True)
            for model in args.models:
                cfg = build(model, size, seed, args.run_root, args.dataset_root)
                write_config(directory / f"{model}.yaml", cfg, base_dir=ROOT)


if __name__ == "__main__":
    main()
