"""Generate continuity-aware FFNO tuning, training, and optimization configs.

Stage 1 selects spectral resolution.  Stage 2 balances a smooth global
spectral path with one unfiltered local 3x3 residual path.  This keeps the
search small and gives every setting a clear architectural meaning.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any


from plasma_surrogate.core.config import read_config, write_config


ROOT = Path(__file__).resolve().parents[3]
SDF_ROOT = ROOT / "configs/experimental/icp_stage4/generated_axisymmetric_energy_weighted_v1"
DIM_ROOT = ROOT / "configs/experimental/icp_stage4/generated_dimension_parameter_v1"
SDF_OPT_ROOT = ROOT / "configs/experimental/icp_stage4/generated_simple_bohm_wafer_opt_v1"
DIM_OPT_ROOT = ROOT / "configs/experimental/icp_stage4/generated_dimension_parameter_bohm_opt_v1"

OUT_ROOT = ROOT / "configs/experimental/icp_stage4/generated_ffno_continuity_v1"
TUNING_ROOT = OUT_ROOT / "tuning"
MODES = (8, 10, 12, 16)
RECIPES = {
    "global_only": {
        "dealias_ratio": 0.67,
        "taper_alpha": 4.0,
        "local_skip_enabled": False,
        "local_skip_init_scale": 0.0,
    },
    "global_local_01": {
        "dealias_ratio": 0.85,
        "taper_alpha": 1.5,
        "local_skip_enabled": True,
        "local_skip_init_scale": 0.1,
    },
    "global_local_05": {
        "dealias_ratio": 0.85,
        "taper_alpha": 1.5,
        "local_skip_enabled": True,
        "local_skip_init_scale": 0.5,
    },
    "capacity_m16": {
        "dealias_ratio": 0.85,
        "taper_alpha": 1.5,
        "skip_filter": "none",
        "local_skip_enabled": True,
        "local_skip_init_scale": 0.0,
        "width": 64,
        "lr": 8.0e-4,
        "axis_mix_enabled": False,
    },
    "stable_h1_m16": {
        "dealias_ratio": 0.85,
        "taper_alpha": 1.5,
        "skip_filter": "none",
        "local_skip_enabled": True,
        "local_skip_init_scale": 0.0,
        "width": 64,
        "lr": 4.0e-4,
        "axis_mix_enabled": False,
    },
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-modes", type=int, choices=MODES, default=10)
    parser.add_argument("--selected-recipe", choices=tuple(RECIPES), default="global_local_01")
    parser.add_argument("--tuning-epochs", type=int, default=30)
    parser.add_argument("--balance-tuning-epochs", type=int, default=12)
    parser.add_argument("--full-epochs", type=int, default=70)
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    payload = read_config(path) or {}
    if not isinstance(payload, dict) or not isinstance(payload.get("benchmark"), dict):
        raise ValueError(f"invalid benchmark config: {path}")
    return payload


def _dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_config(path, payload, base_dir=ROOT)


def _model_label(*, recipe: str, modes: int) -> str:
    cfg = RECIPES[recipe]
    width = int(cfg.get("width", 48))
    lr = float(cfg.get("lr", 3.0e-4))
    return f"ffno_{recipe}_m{modes}_w{width}_l4_lr{lr:.0e}"


def _ffno_family(
    *, source_family: dict[str, Any], modes: int, epochs: int, recipe: str = "global_only"
) -> dict[str, Any]:
    recipe_cfg = RECIPES[recipe]
    lr = float(recipe_cfg.get("lr", 3.0e-4))
    return {
        "batch_size_cases": 2,
        "epochs": int(epochs),
        "lr": lr,
        "optimizer": {
            "type": "adamw",
            "lr": lr,
            "weight_decay": 1.0e-4,
            "betas": [0.9, 0.999],
            "eps": 1.0e-8,
            "schedule": "cosine",
            "warmup_epochs": 0,
        },
        "target_family": "allvars",
        "target_vars": ["ne", "ni", "Te", "phi"],
        "input_features": deepcopy(source_family["input_features"]),
        "selection": {"mode": "best_val_loss"},
        "model_cfg": {
            "backend": "torch",
            "n_modes": int(modes),
            "spectral_cfg": {
                "width": int(recipe_cfg.get("width", 48)),
                "n_layers": 4,
                "dropout": 0.0,
                "dealias_ratio": float(recipe_cfg["dealias_ratio"]),
                "taper_alpha": float(recipe_cfg["taper_alpha"]),
                "skip_filter": str(recipe_cfg.get("skip_filter", "match_spectral")),
                "factorized_cfg": {
                    "enabled": True,
                    "mode": "separable_1d",
                    "share_weights": False,
                },
                "local_skip_cfg": {
                    "enabled": bool(recipe_cfg["local_skip_enabled"]),
                    "init_scale": float(recipe_cfg["local_skip_init_scale"]),
                },
                "axis_mix_cfg": {
                    "enabled": bool(recipe_cfg.get("axis_mix_enabled", True)),
                    "init_h": 1.0,
                    "init_w": 1.0,
                },
            },
        },
    }


def _as_ffno(
    source: dict[str, Any],
    *,
    representation: str,
    modes: int,
    epochs: int,
    output_dir: str,
    protocol_variant: str,
    tuning: bool,
    recipe: str = "global_only",
    smoke_dataset: bool = True,
) -> dict[str, Any]:
    cfg = deepcopy(source)
    bench = cfg["benchmark"]
    train = bench["train"]
    source_family = train.pop("unet")
    train.pop("u_no", None)
    train["unet_like"]["batch_size_cases"] = 2
    train["ffno"] = _ffno_family(
        source_family=source_family, modes=modes, epochs=epochs, recipe=recipe
    )
    if recipe == "stable_h1_m16":
        supervised = train["loss"]["supervised"]
        supervised["type"] = "huber"
        supervised["huber_delta"] = 1.0
        supervised["spatial"] = {
            "gradient_weight": 0.02,
            "multiscale_weight": 0.0,
            "multiscale_scales": [2, 4],
        }
    bench["profile"] = "m7_ffno_isolated"
    bench["output_dir"] = output_dir
    bench["eval"]["protocol_variant"] = protocol_variant
    bench["eval"]["primary_metric"] = "surrogate_quality_score"
    bench["eval"]["objective_mode"] = "min"
    bench["eval_protocol"]["scope"] = "ffno_isolated"
    metadata = bench.setdefault("metadata", {})
    metadata.update(
        {
            "study": "icp_stage4_ffno_continuity_v1",
            "representation": representation,
            "comparison_model": _model_label(recipe=recipe, modes=modes),
            "continuity_controls": recipe,
            "tuning_run": bool(tuning),
        }
    )
    if tuning and smoke_dataset:
        bench["dataset"]["index_csv"] = "index_smoke.csv"
        bench["split"]["ratios"] = [0.5, 1.0 / 6.0, 1.0 / 3.0]
        bench["eval_protocol"]["min_primary_test_cases"] = 6
        bench["eval_protocol"]["min_primary_test_groups"] = 1
    return cfg


def _optimization_config(
    source: dict[str, Any], *, representation: str, modes: int, recipe: str
) -> dict[str, Any]:
    cfg = deepcopy(source)
    bench = cfg["benchmark"]
    model_key = "ffno"
    source_train = bench["train"]
    source_family = source_train.pop("unet")
    source_train.pop("u_no", None)
    source_train["unet_like"]["batch_size_cases"] = 2
    source_train[model_key] = _ffno_family(
        source_family=source_family, modes=modes, epochs=70, recipe=recipe
    )
    bench["profile"] = "m7_ffno_isolated"
    bench["eval_protocol"]["scope"] = "ffno_isolated"
    bench["output_dir"] = f"runs/icp_stage4_ffno_continuity_v1/{representation}/ffno"
    bench["metadata"].update(
        {
            "study": "icp_stage4_ffno_continuity_v1",
            "optimization_case_name": f"icp_stage4_{representation}_bohm_opt_v1_ffno",
            "comparison_model": _model_label(recipe=recipe, modes=modes),
            "continuity_controls": recipe,
        }
    )
    return cfg


def main() -> None:
    args = _args()
    selected = int(args.selected_modes)
    selected_recipe = str(args.selected_recipe)
    sdf = _load(SDF_ROOT / "benchmark_icp_stage4_axisymmetric_energy_weighted_v1_unet.yaml")
    dim = _load(DIM_ROOT / "benchmark_icp_stage4_dimension_parameter_v1_unet.yaml")

    for modes in MODES:
        tuning = _as_ffno(
            sdf,
            representation="sdf",
            modes=modes,
            epochs=int(args.tuning_epochs),
            output_dir=f"runs/icp_stage4_ffno_continuity_v1/tuning/sdf/m{modes}",
            protocol_variant=f"icp_stage4_ffno_continuity_v1_tuning_sdf_m{modes}",
            tuning=True,
            recipe="global_only",
        )
        _dump(TUNING_ROOT / f"benchmark_icp_stage4_ffno_continuity_v1_sdf_m{modes}.yaml", tuning)

    # A full-dataset short run is required here: the small smoke dataset can
    # select modes, but cannot judge whether local geometry response survives.
    for recipe in ("global_local_01", "global_local_05"):
        balance = _as_ffno(
            sdf,
            representation="sdf",
            modes=selected,
            epochs=int(args.balance_tuning_epochs),
            output_dir=f"runs/icp_stage4_ffno_continuity_v1/tuning_balance/sdf/{recipe}",
            protocol_variant=f"icp_stage4_ffno_continuity_v1_balance_{recipe}",
            tuning=True,
            recipe=recipe,
            smoke_dataset=False,
        )
        _dump(
            TUNING_ROOT / f"benchmark_icp_stage4_ffno_continuity_v1_sdf_{recipe}.yaml",
            balance,
        )

    capacity = _as_ffno(
        sdf,
        representation="sdf",
        modes=16,
        epochs=int(args.balance_tuning_epochs),
        output_dir="runs/icp_stage4_ffno_continuity_v1/tuning_balance/sdf/capacity_m16",
        protocol_variant="icp_stage4_ffno_continuity_v1_balance_capacity_m16",
        tuning=True,
        recipe="capacity_m16",
        smoke_dataset=False,
    )
    _dump(
        TUNING_ROOT / "benchmark_icp_stage4_ffno_continuity_v1_sdf_capacity_m16.yaml",
        capacity,
    )

    stable_h1 = _as_ffno(
        sdf,
        representation="sdf",
        modes=16,
        epochs=int(args.balance_tuning_epochs),
        output_dir="runs/icp_stage4_ffno_continuity_v1/tuning_balance/sdf/stable_h1_m16",
        protocol_variant="icp_stage4_ffno_continuity_v1_balance_stable_h1_m16",
        tuning=True,
        recipe="stable_h1_m16",
        smoke_dataset=False,
    )
    _dump(
        TUNING_ROOT / "benchmark_icp_stage4_ffno_continuity_v1_sdf_stable_h1_m16.yaml",
        stable_h1,
    )

    full_cases = (
        ("sdf", sdf, "icp_stage4_axisymmetric_energy_weighted_v1_ffno"),
        ("dimension_parameter", dim, "icp_stage4_dimension_parameter_v1_ffno"),
    )
    for representation, source, case_name in full_cases:
        full = _as_ffno(
            source,
            representation=representation,
            modes=selected,
            epochs=int(args.full_epochs),
            output_dir=f"runs/icp_stage4_ffno_continuity_v1/{representation}/ffno",
            protocol_variant=case_name,
            tuning=False,
            recipe=selected_recipe,
        )
        full["benchmark"]["metadata"]["case_name"] = case_name
        _dump(OUT_ROOT / f"benchmark_{case_name}.yaml", full)

    sdf_opt = _load(SDF_OPT_ROOT / "benchmark_icp_stage4_simple_bohm_wafer_opt_v1_unet.yaml")
    dim_opt = _load(DIM_OPT_ROOT / "benchmark_icp_stage4_dimension_parameter_bohm_opt_v1_unet.yaml")
    _dump(
        OUT_ROOT / "benchmark_icp_stage4_simple_bohm_wafer_opt_v1_ffno.yaml",
        _optimization_config(
            sdf_opt, representation="sdf", modes=selected, recipe=selected_recipe
        ),
    )
    _dump(
        OUT_ROOT / "benchmark_icp_stage4_dimension_parameter_bohm_opt_v1_ffno.yaml",
        _optimization_config(
            dim_opt,
            representation="dimension_parameter",
            modes=selected,
            recipe=selected_recipe,
        ),
    )
    print(f"generated FFNO continuity configs under {OUT_ROOT.relative_to(ROOT)}")
    print(f"selected modes for full cases: {selected}")
    print(f"selected continuity recipe for full cases: {selected_recipe}")


if __name__ == "__main__":
    main()
