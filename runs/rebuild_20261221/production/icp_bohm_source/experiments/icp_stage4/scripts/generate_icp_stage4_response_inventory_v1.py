"""Generate the response-scale U-Net with explicit density shape/inventory loss."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from plasma_surrogate.core.config import write_config
from plasma_surrogate.features.structure_feature_registry import resolve_spatial_channels_for_feature_profile

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "configs/experimental/icp_stage4/generated_response_inventory_v1"
TARGET_UNITS = {"ne": "m^-3", "ni": "m^-3", "Te": "eV", "phi": "V"}


def set_inference_defaults(cfg: dict[str, Any], *, enable_optimize: bool, size: str) -> None:
    inf = cfg["inference"]
    if enable_optimize:
        inf["benchmark_probe"] = {"enabled": True}
    inf["qoi"] = {
        "uniformity": {
            "target": "ne",
            "preferred_targets": ["ne", "ni", "Te"],
            "region": "plasma_mid_height",
            "mid_height_band_px": 2,
        }
    }
    inf["postprocess"] = {"positive_vars": ["ne", "ni", "Te"], "positive_floor": 1.0e-30}
    n_trials = 32 if size == "smoke" else 512
    inf["optimize"] = {
        "enabled": bool(enable_optimize),
        "backend": "two_stage",
        "n_trials": n_trials,
        "backend_cfg": {
            "n_initial": 16 if size == "smoke" else 256,
            "top_k": 4 if size == "smoke" else 16,
            "local_trials_per_seed": 4 if size == "smoke" else 16,
            "local_radius_frac": 0.25,
        },
        "objective": {
            "mode": "weighted_sum",
            "terms": [
                {"key": "uniformity", "direction": "min", "weight": 1.0},
                {
                    "key": "potential_grid_laplacian_mae",
                    "direction": "min",
                    "weight": 0.05,
                    "transform": "log1p_abs",
                    "scale": 1.0,
                },
                {"key": "boundary_gamma_uniformity", "direction": "min", "weight": 0.1},
            ],
        },
    }


def set_input_profile(cfg: dict[str, Any], profile: str) -> None:
    """Keep the preprocessing pack, runtime source and ordered model channels aligned."""
    structure = cfg["runtime"]["structure"]
    structure["feature_profile"] = profile
    features = cfg["preprocessing"]["coord_features"]
    features["channels_from_profile"] = profile
    cfg["models"]["unet"]["input_features"]["features"] = list(resolve_spatial_channels_for_feature_profile(profile))
    if profile == "geom_v1_mainline":
        structure["provider_mode"] = "fixed"
        for key in ("static_output", "case_structure_output", "require_case_variation"):
            features.pop(key, None)
    else:
        structure["provider_mode"] = "parametric_parts"


def field_protocol(*, smoke: bool, profile: str) -> dict[str, Any]:
    """Shared ignited-case study with physical linear targets and unseen coil groups."""
    cfg = {
        "seed": 411,
        "boundary_operator": {"primary_qoi_key": "Gamma_i"},
        "eval_protocol": {"mode": "primary_axis", "primary_split": "structure_holdout"},
        "eval": {
            "mask_metrics": "plasma_only", "interp_mode": "marginal",
            "target_vars_for_score": list(TARGET_UNITS),
            "primary_metric": "surrogate_quality_score", "objective_mode": "min",
            "region_bands": {"mode": "fixed_px", "boundary_in_px": 2.0, "deep_plasma_px": 10.0},
            "spatial_distribution_audit": {
                "enabled": True, "vars": "all", "top_fraction": 0.1,
                "plot_worst_cases": 3, "plot_representative_cases": True,
            },
            "quality_score": {
                "mode": "spatial_huber", "target_aggregation": "uniform_by_target",
                "delta": 1.0, "boundary_alpha": 0.0, "avgpool_lambda": 0.05, "gradient_lambda": 0.1,
                "multiscale_scales": [2, 4], "p90_weight": 0.25, "worst_weight": 0.1,
            },
        },
        "dataset": {
            "type": "csv_npz", "index_csv": "index_smoke.csv" if smoke else "index_ignited.csv",
            "targets": [
                {"id": name, "source_key": name, "value_transform": "identity", "units": units, "dtype": "float32"}
                for name, units in TARGET_UNITS.items()
            ],
            "cond_columns": ["pp", "pp0"], "axis_column": "axis", "fields_npz_column": "fields_npz",
            "case_id_column": "case_id", "base_case_id_column": "base_case_id", "split_group_column": "split_group",
            "geometry_root": "geometry", "structure_npz_column": "structure_npz",
        },
        "runtime": {
            "input_mode": "table_plus_structure",
            "structure": {
                "descriptor_profile": "none",
                "adapter_mode": "auto",
            },
        },
        "preprocessing": {
            "split": {
                "seed": 7, "ratios": [0.5, 1 / 6, 1 / 3] if smoke else [0.8, 0.1, 0.1],
                "structure_holdout": {"enabled": True, "required": True, "group_key": "base_case_id"},
            },
            "scalers": {
                "cond": "robust", "fit_split": "structure_holdout", "y_fit_policy": "plasma_only",
                "target_transforms": {
                    name: {"value_transform": "identity", "scaler": "zscore",
                           "fit_scope": "plasma_only", "clip": {"mode": "none"}}
                    for name in TARGET_UNITS
                },
            },
            "distance_contract": {"require_negative_outside": "error"},
            "coord_grid_source": "rz_linear",
            "coord_features": {
                "enabled": True, "require_case_variation": True,
                "output": "features/coord_feature_pack.npz",
                "static_output": "features/static_spatial_feature_pack.npz",
                "case_structure_output": "features/case_structure_feature_pack.npz",
                "distance_transform_stats": {
                    "enabled": True, "fit_scope": "train_split", "mask_scope": "plasma_plus_band",
                    "chamber_band_px": 2.0, "signed_quantile": 0.45, "proximity_quantile": 0.25,
                },
                "scaling": {"enabled": True, "mode": "zscore", "fit_scope": "train_split", "mask_scope": "plasma_plus_band"},
            },
        },
        "train": {
            "unet_like": {"batch_size_cases": 8, "shuffle_cases": True},
            "physics": {"enabled": False},
            "loss": {
                "supervised": {
                    "type": "huber", "mask": "plasma_only", "huber_delta": 1.0, "normalization": "sample_mean",
                    "nan_region_policy": "mask_only", "target_weights": dict.fromkeys(TARGET_UNITS, 1.0),
                    "spatial": {"gradient_weight": 0.0, "multiscale_weight": 0.0, "multiscale_scales": [2, 4]},
                },
                "multitask": {"weighting": "fixed", "fixed_weights_by_var": dict.fromkeys(TARGET_UNITS, 1.0)},
            },
        },
        "models": {"unet": {
            "epochs": 2 if smoke else 70, "lr": 3e-4, "phi_mode": "direct",
            "optimizer": {
                "type": "adamw", "lr": 3e-4, "weight_decay": 1e-4,
                "betas": [0.9, 0.999], "eps": 1e-8, "schedule": "cosine", "warmup_epochs": 0,
            },
            "target_family": "allvars", "target_vars": list(TARGET_UNITS),
            "input_features": {
                "mode": "geom_feature_pack",
                "distance_transform": {
                    "mode": "bounded_auto", "signed_tanh_tau": 8.0, "proximity_tau": 6.0, "replace_distance_any": True,
                },
            },
            "selection": {"mode": "best_val_loss"},
            "model_cfg": {
                "backend": "torch", "output_heads": {"mode": "shared"},
                "conv_cfg": {"base_channels": 32, "depth": 2, "upsample_mode": "deconv"},
            },
        }},
        "inference": {
            "axis": {"mode": "steady", "value": 0.0},
            "ood": {"physics": {"enabled": True, "symbols": {"density": "ne", "temperature": "Te", "potential": "phi"}}},
        },
    }
    set_input_profile(cfg, profile)
    set_inference_defaults(cfg, enable_optimize=False, size="full")
    return cfg


def response_scale_config(*, smoke: bool) -> dict[str, Any]:
    cfg = field_protocol(smoke=smoke, profile="icp_coil_source_v1")
    suffix = "_smoke" if smoke else ""
    cfg["run_dir"] = f"runs/icp_stage4_response_scale_v1/unet{suffix}"
    cfg["eval"]["protocol_variant"] = f"icp_stage4_response_scale_v1{suffix}"
    cfg["dataset"]["root"] = "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1"
    cfg["models"]["unet"]["model_cfg"]["conv_cfg"] = {
        "architecture": "response_scale",
        "base_channels": 32,
        "response_scale_cfg": {"density_imbalance_fraction": 0.05},
    }
    cfg["metadata"] = {
        "study": "icp_stage4_response_scale_v1",
        "architecture": "skip_free_coarse_response_encoder_decoder",
        "density_head": "positive_common_amplitude_shape_plus_bounded_charge_imbalance",
        "density_imbalance_fraction": 0.05,
        "native_response_resolution": "quarter_grid_then_fixed_bilinear",
        "target_space": "physical_linear_zscore_no_clip",
        "structure_signal": "coil_occupancy_without_raw_vacuum_field",
        "off_state_policy": "train_ignited_359_and_report_case_g012_op01_separately",
        "spatial_loss": False,
    }
    return cfg


def make_config(*, smoke: bool) -> dict[str, Any]:
    cfg = response_scale_config(smoke=smoke)
    suffix = "_smoke" if smoke else ""
    cfg["run_dir"] = f"runs/icp_stage4_response_inventory_v1/unet{suffix}"
    cfg["eval"]["protocol_variant"] = f"icp_stage4_response_inventory_v1{suffix}"
    cfg["train"]["loss"]["supervised"]["density_decomposition"] = {
        "enabled": True,
        "targets": ["ne", "ni"],
        "shape_weight": 1.0,
        "inventory_weight": 1.0,
        "epsilon_fraction": 1.0e-6,
    }
    cfg["metadata"].update(
        {
            "study": "icp_stage4_response_inventory_v1",
            "density_objective": "physical_linear_shape_plus_case_inventory",
            "density_shape_normalization": "detached_plasma_mean",
            "density_inventory_error": "bounded_symmetric_relative_huber",
        }
    )
    return cfg


def main() -> None:
    for smoke in (False, True):
        suffix = "_smoke" if smoke else ""
        path = OUT / f"benchmark_icp_stage4_response_inventory_v1_unet{suffix}.yaml"
        write_config(path, make_config(smoke=smoke), base_dir=ROOT)


if __name__ == "__main__":
    main()
