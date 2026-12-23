"""Generate causal electromagnetic-to-plasma U-Net configs for ICP stage 4."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


from plasma_surrogate.core.config import read_config, write_config


ROOT = Path(__file__).resolve().parents[3]
SOURCE = (
    ROOT
    / "configs/experimental/icp_stage4/generated_coil_structure_v1"
    / "benchmark_icp_stage4_coil_structure_v1_unet.yaml"
)
OUT = ROOT / "configs/experimental/icp_stage4/generated_causal_em_v1"


def _load() -> dict[str, Any]:
    payload = read_config(SOURCE) or {}
    if not isinstance(payload.get("benchmark"), dict):
        raise ValueError(f"invalid source benchmark: {SOURCE}")
    return payload


def _target(target_id: str, *, units: str) -> dict[str, Any]:
    return {
        "id": target_id,
        "source_key": target_id,
        "value_transform": "identity",
        "units": units,
        "dtype": "float32",
    }


def build_config(*, include_pabs: bool, smoke: bool) -> dict[str, Any]:
    cfg = deepcopy(_load())
    bench = cfg["benchmark"]
    driver_targets = ["Aphi_real", "Aphi_imag"]
    dataset_suffix = "causal_em_v1"
    if include_pabs:
        driver_targets.append("P_abs")
        dataset_suffix = "causal_em_pabs_v1"
    response_targets = ["ne", "ni", "Te", "phi"]
    all_targets = [*response_targets, *driver_targets]
    target_units = {
        "ne": "m^-3",
        "ni": "m^-3",
        "Te": "eV",
        "phi": "V",
        "Aphi_real": "Wb/m",
        "Aphi_imag": "Wb/m",
        "P_abs": "W/m^3",
    }

    variant = "aphi_pabs" if include_pabs else "aphi"
    run_suffix = "_smoke" if smoke else ""
    bench["output_dir"] = f"runs/icp_stage4_causal_em_v1/{variant}{run_suffix}/unet"
    bench["eval"]["protocol_variant"] = f"icp_stage4_causal_em_v1_{variant}{run_suffix}"
    bench["eval"]["target_vars_for_score"] = list(response_targets)
    bench["eval"]["primary_metric"] = "surrogate_quality_score"
    bench["eval"]["objective_mode"] = "min"
    bench["dataset"]["root"] = f"data/outputs_icp_stage4_enriched_360_csv_npz_{dataset_suffix}"
    bench["dataset"]["index_csv"] = "index_smoke.csv" if smoke else "index.csv"
    bench["dataset"]["targets"] = [
        _target(target_id, units=target_units[target_id]) for target_id in all_targets
    ]

    transforms = bench["preprocessing"]["scalers"]["target_transforms"]
    transforms.clear()
    for target_id in all_targets:
        transforms[target_id] = {
            "value_transform": "identity",
            "scaler": "zscore",
            "fit_scope": "plasma_only",
            "clip": {"mode": "none"},
        }
    coord = bench["preprocessing"]["coord_features"]
    coord["channels_from_profile"] = "icp_coil_source_v1"
    coord["require_case_variation"] = True

    train = bench["train"]
    train["unet_like"]["batch_size_cases"] = 2
    unet = train["unet"]
    unet["batch_size_cases"] = 2
    unet["epochs"] = 2 if smoke else 70
    unet["lr"] = 3.0e-4
    unet["optimizer"]["lr"] = 3.0e-4
    unet["target_vars"] = list(all_targets)
    unet["input_features"] = {
        "mode": "geom_feature_pack",
        "features": [
            "x",
            "y",
            "mask_plasma",
            "distance_signed",
            "distance_any",
            "mask_coil",
        ],
        "require_pack": "error",
        "distance_transform": {
            "mode": "bounded_auto",
            "signed_tanh_tau": 8.0,
            "proximity_tau": 6.0,
            "replace_distance_any": True,
        },
    }
    unet["selection"] = {"mode": "best_val_loss"}
    unet["model_cfg"] = {
        "backend": "torch",
        "conv_cfg": {
            "base_channels": 32,
            "depth": 2,
            "upsample_mode": "deconv",
        },
        "output_heads": {
            "mode": "causal_em",
            "driver_targets": list(driver_targets),
            "response_targets": list(response_targets),
            "hidden_channels": 32,
            "detach_driver": False,
        },
    }

    weights = {target_id: 1.0 for target_id in response_targets}
    weights.update({target_id: 0.2 / len(driver_targets) for target_id in driver_targets})
    train["loss"] = {
        "supervised": {
            "type": "huber",
            "mask": "plasma_only",
            "huber_delta": 1.0,
            "nan_region_policy": "mask_only",
            "normalization": "sample_mean",
            "target_weights": dict(weights),
            "spatial": {"gradient_weight": 0.0, "multiscale_weight": 0.0},
        },
        "multitask": {"weighting": "fixed", "fixed_weights_by_var": dict(weights)},
    }
    if smoke:
        bench["split"]["ratios"] = [0.5, 1.0 / 6.0, 1.0 / 3.0]
        bench["eval_protocol"]["min_primary_test_cases"] = 6
        bench["eval_protocol"]["min_primary_test_groups"] = 1
    bench["runtime"]["structure"]["feature_profile"] = "icp_coil_source_v1"
    bench["metadata"] = {
        "study": "icp_stage4_causal_em_v1",
        "variant": variant,
        "causal_chain": "coil_occupancy_to_loaded_aphi_to_plasma",
        "driver_targets": list(driver_targets),
        "response_targets": list(response_targets),
        "target_space": "physical_linear_zscore",
        "pabs_source": "-0.5_real_Jel_dot_conj_E" if include_pabs else "none",
        "requires_new_power_absorption_export": False,
    }
    return cfg


def _dump(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_config(path, payload, base_dir=ROOT)


def main() -> None:
    for include_pabs, name in ((False, "aphi"), (True, "aphi_pabs")):
        _dump(
            OUT / f"benchmark_icp_stage4_causal_em_v1_{name}_unet.yaml",
            build_config(include_pabs=include_pabs, smoke=False),
        )
        _dump(
            OUT / f"benchmark_icp_stage4_causal_em_v1_{name}_unet_smoke.yaml",
            build_config(include_pabs=include_pabs, smoke=True),
        )


if __name__ == "__main__":
    main()
