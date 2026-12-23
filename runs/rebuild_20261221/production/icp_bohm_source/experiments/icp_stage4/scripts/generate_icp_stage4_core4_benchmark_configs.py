from __future__ import annotations

import argparse
import sys
from copy import deepcopy

import yaml
from pathlib import Path
from typing import Any


from plasma_surrogate.core.config import read_config, resolve_config_paths, write_config
from plasma_surrogate.features.structure_feature_registry import resolve_spatial_channels_for_feature_profile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.icp_stage4.scripts.generate_icp_stage4_response_inventory_v1 import set_inference_defaults


CORE_MODELS = (
    "global_mlp",
    "deeponet_pod",
    "unet",
    "unetpp",
    "unetpp_attn",
    "fno",
    "ffno",
    "cno",
    "cno_operator_unet",
)
DEFAULT_MODELS = ("global_mlp", "unet", "ffno", "cno_operator_unet")
LEGACY_COND_COLUMNS = ["llcoil", "rrc", "nncoil", "rrce", "zzc", "pp", "pp0"]
PROCESS_COND_COLUMNS = ["pp", "pp0"]
DATASET_ROOT = "data/outputs_icp_stage4_enriched_360_csv_npz_core4_linear"
STRUCT_SPATIAL_DATASET_ROOT = "data/outputs_icp_stage4_enriched_360_csv_npz_core4_struct_spatial_v1"
PART_SDF_LITE_DATASET_ROOT = "data/outputs_icp_stage4_enriched_360_csv_npz_core4_part_sdf_lite_v1"
PROTOCOL = ROOT / "configs/benchmarkrun_ext0520/gec.yaml"
DEFAULT_RUN_ROOT = Path("runs/icp_stage4_core4_frozen")
DEFAULT_OUT_ROOT = DEFAULT_RUN_ROOT / "configs"


INDEX = {"smoke": "index_smoke.csv", "full": "index.csv"}


def config_path(root: Path, size: str, model: str) -> Path:
    return root / size / f"benchmark_icp_stage4_core4_{size}_{model}.yaml"


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ICP Stage4 Core4 benchmark configs.")
    parser.add_argument("--sizes", nargs="+", choices=tuple(INDEX), default=list(INDEX))
    parser.add_argument("--models", nargs="+", choices=CORE_MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--dataset-root", help="Override dataset root.")
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--structure-spatial-v1", dest="profile", action="store_const", const="icp_struct_spatial_v1")
    profiles.add_argument("--part-sdf-lite-v1", dest="profile", action="store_const", const="icp_part_sdf_lite_v1")
    profiles.add_argument("--part-lite-v1", dest="profile", action="store_const", const="part_lite_v1")
    parser.add_argument("--smoke-epochs", type=int, default=1)
    parser.add_argument(
        "--full-epochs",
        type=int,
        default=0,
        help="Override full-run epochs when >0; by default template epochs are preserved.",
    )
    parser.add_argument(
        "--primary-metric",
        default="",
        help="Optional eval.primary_metric override; default preserves the template value.",
    )
    parser.add_argument(
        "--objective-mode",
        choices=("", "min", "max"),
        default="",
        help="Optional eval.objective_mode override used with --primary-metric.",
    )
    parser.add_argument(
        "--dual-axis",
        action="store_true",
        help="Keep dual-axis interp+extrap training. Default runs only eval_protocol.primary_split.",
    )
    parser.add_argument(
        "--primary-split",
        choices=("", "interp", "extrap", "structure_holdout"),
        default="",
        help=(
            "Optional primary split override. Structural single-axis studies default to "
            "structure_holdout so validation/test coil groups are unseen during training."
        ),
    )
    parser.add_argument(
        "--linear-target-preprocessing",
        action="store_true",
        help="Keep the old identity/zscore target preprocessing instead of the ICP Stage4 structure defaults.",
    )
    parser.add_argument(
        "--enable-optimize",
        action="store_true",
        help="Write an enabled two_stage inference.optimize block into generated configs.",
    )
    args = parser.parse_args(argv)
    if args.smoke_epochs <= 0 or args.full_epochs < 0:
        parser.error("Expected positive epoch counts (0 selects the full protocol default)")
    return args


def _set_structure_transforms(scalers: dict[str, Any]) -> None:
    scalers["cond"] = "robust"
    for name, spec in scalers["target_transforms"].items():
        spec["clip"] = {"mode": "quantile", "q_low": 0.001, "q_high": 0.999}
        if name in ("ne", "ni"):
            spec.update(value_transform="log10_floor", floor=1e-30)
        elif name == "Te":
            spec.update(value_transform="log1p", floor=0.0, scaler="robust")
        elif name == "phi":
            spec.update(value_transform="signed_log1p", scaler="robust")


def _lightweight_model(model, family, train):
    network = family["model_cfg"]
    if model == "global_mlp":
        family["batch_size_cases"] = 1
        network["hidden"] = [16]
        family["output_head_refresh"].update(enabled=True, every_n_epochs=1)
        return
    train["unet_like"]["batch_size_cases"] = 1
    if model == "deeponet_pod":
        network.update(hidden_dim=32, latent_dim=32, coeff_loss_weight=0.1)
        network["basis"]["rank"] = 8
    elif model in {"unet", "unetpp", "unetpp_attn"}:
        network["conv_cfg"].update(base_channels=8, depth=1 if model == "unet" else 2)
    elif model in {"fno", "ffno"}:
        network["n_modes"] = 4
        network["spectral_cfg"].update(width=16, n_layers=1)
    elif model == "cno":
        network["cno_cfg"].update(width=16, n_layers=1)
    elif model == "cno_operator_unet":
        network["cno_operator_unet_cfg"].update(width=16, depth=2, blocks_per_level=1)


def _build_config(protocol, args, *, size, model):
    cfg = deepcopy(protocol["common"])
    recipe = deepcopy(protocol["recipes"][model])
    cfg["run_dir"] = str((args.run_root / size / model).resolve())
    cfg["seed"] = 411
    # ICP coordinates span r=0..30 and z=0..22 cm on a cell-centred grid.
    cfg.setdefault("task_spec", {}).setdefault("grid_spec", {})["coord_units"] = {"r": "cm", "z": "cm"}
    family = recipe["model"]
    cfg["models"] = {model: family}
    cfg["runtime"] = recipe["runtime"]
    train = cfg["train"]
    if "unet_like" in recipe:
        train["unet_like"] = recipe["unet_like"]

    evaluation = cfg["eval"]
    evaluation["save_test_predictions"] = True
    evaluation["protocol_variant"] = f"icp_stage4_core4_{size}_{model}"
    evaluation["spatial_distribution_audit"] = {
        "enabled": True, "vars": "density", "top_fraction": 0.10, "plot_worst_cases": 2,
    }
    if args.primary_metric:
        evaluation["primary_metric"] = args.primary_metric
    if args.objective_mode:
        evaluation["objective_mode"] = args.objective_mode
    metric = evaluation["primary_metric"]
    split = args.primary_split or next(
        (key for key in ("interp", "extrap", "structure_holdout") if f"_{key}" in metric),
        "structure_holdout" if args.profile and not args.dual_axis else "interp",
    )
    if args.dual_axis:
        cfg["eval_protocol"]["primary_split"] = split
    else:
        cfg["eval_protocol"] = {"mode": "primary_axis", "primary_split": split}
        if metric.endswith("_dual"):
            evaluation["primary_metric"] = metric.removesuffix("_dual") + f"_{split}"
    cfg["eval_protocol"].update(min_primary_test_cases=3, min_primary_test_groups=3)

    data = cfg["dataset"]
    # The ICP index has no GEC pressure check or per-structure provenance columns.
    for key in ("validation", "structure_base_name_column", "structure_output_key_column", "structure_source_path_column"):
        data.pop(key, None)
    data["index_csv"] = INDEX[size]
    data["cond_columns"] = PROCESS_COND_COLUMNS if args.profile else LEGACY_COND_COLUMNS
    default_root = {
        None: DATASET_ROOT, "icp_struct_spatial_v1": STRUCT_SPATIAL_DATASET_ROOT,
        "part_lite_v1": "data/outputs_icp_stage4_enriched_360_csv_npz_core4_part_lite_v2",
        "icp_part_sdf_lite_v1": PART_SDF_LITE_DATASET_ROOT,
    }
    data["root"] = str(Path(args.dataset_root).resolve() if args.dataset_root else ROOT / default_root[args.profile])
    pre = cfg["preprocessing"]
    pre["split"] = {"seed": 7, "ratios": [0.8, 0.1, 0.1], "interp_mode": "marginal"}
    pre["scalers"]["fit_split"] = split
    if args.profile:
        pre["split"]["structure_holdout"] = {"enabled": True, "required": True, "group_key": "base_case_id"}
        if not args.linear_target_preprocessing:
            _set_structure_transforms(pre["scalers"])
    else:
        data.pop("structure_npz_column")
    profile = args.profile or "geom_v1_mainline"
    features = pre["coord_features"]
    features["channels_from_profile"] = profile
    features["require_case_variation"] = bool(args.profile)
    if profile != "part_lite_v1":
        features["scaling"].pop("channel_modes", None)
        train["loss"]["supervised"]["spatial"]["boundary_distance_channels"] = ["distance_any"]
    if model == "global_mlp":
        features["usage"] = "supervision_only"
    else:
        structure = cfg["runtime"]["structure"]
        structure["feature_profile"] = profile
        structure["provider_mode"] = "parametric_parts" if "part" in profile else "fixed"
        if model != "deeponet_pod":
            family["input_features"]["features"] = list(resolve_spatial_channels_for_feature_profile(profile))
        if args.profile:
            # Each density target receives one half of the density group.
            train["loss"]["group_weighting"] = {
                "mode": "weighted_by_group",
                "weights": {"density": 2.0, "temperature": 1.2, "electrostatic": 0.5},
            }
            if model in {"fno", "ffno"}:
                family["model_cfg"]["spectral_cfg"]["width"] = 48 if model == "fno" else 64
                train["unet_like"]["batch_size_cases"] = 2
            elif model == "cno_operator_unet":
                train["unet_like"]["batch_size_cases"] = 4
    set_inference_defaults(cfg, enable_optimize=args.enable_optimize, size=size)
    epochs = args.smoke_epochs if size == "smoke" else args.full_epochs
    if epochs:
        family["epochs"] = epochs
        if "optimizer" in family:
            family["optimizer"]["warmup_epochs"] = 0
        family["selection"].update(eval_every_n_epochs=1, warmup_epochs=0)
    if size == "smoke":
        _lightweight_model(model, family, train)
    return cfg


def main() -> int:
    args = _parse_args()
    protocol = yaml.safe_load(args.protocol.read_text(encoding="utf-8"))
    for size in args.sizes:
        for model in args.models:
            config = _build_config(protocol, args, size=size, model=model)
            path = config_path(args.out_root, size, model)
            if not path.exists():
                write_config(path, config, base_dir=ROOT)
            elif read_config(path) != resolve_config_paths(config, ROOT):
                raise FileExistsError(f"Different configuration at {path}. Choose a new --out-root.")
            print(path.as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
