#!/usr/bin/env python3
"""Prepare common n78 GEC-CCP NN/operator comparison configs.

The authoritative ext0520 generator supplies the dataset, preprocessing,
spatial-loss, and evaluation contracts.  This script narrows that product
matrix to eight representative architectures and changes only:

- the common comparison to the 54/11/13 interpolation lane;
- the learning seed/output provenance; and
- architecture-specific capacity and optimizer settings.

The POD coefficient branch uses the validation-adopted architecture.
No test metric is used while producing these files.
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from generate_benchmarkrun_ext0520_configs import build_config
from plasma_surrogate.core.config import write_config
from plasma_surrogate.core.model_input_policy import resolve_effective_adapter_mode


SIZE = 78
DEFAULT_SEEDS = (411, 412, 413)
MODELS = (
    "global_mlp",
    "global_resmlp",
    "global_densemlp",
    "unet",
    "fno",
    "ffno",
    "u_no",
    "deeponet_pod",
)
ADDITION_MODELS = (
    "deeponet_plasma",
    "cno",
    "unetpp",
)
SUPPORTED_MODELS = MODELS + ADDITION_MODELS
GLOBAL_MODELS = frozenset({"global_mlp", "global_resmlp", "global_densemlp"})
PROTOCOL_PREFIX = "gec_ccp_nn_operator_comparison_v1"
POD_BRANCH = {
    "activation": "gelu",
    "activate_last_hidden": True,
    "descriptor": {
        "mode": "raw",
        "condition_dim": 4,
        "dim": 114,
        "normalization": "none",
    },
}

MODEL_MANIFEST = {
    "global_mlp": {
        "family": "vector_nn",
        "role": "current Global-MLP reference",
        "input_contract": "table_only",
        "setting_status": "current_reference",
    },
    "global_resmlp": {
        "family": "vector_nn",
        "role": "capacity-constrained residual MLP",
        "input_contract": "table_only",
        "setting_status": "initial_validation_candidate",
    },
    "global_densemlp": {
        "family": "vector_nn",
        "role": "capacity-constrained dense-connectivity MLP",
        "input_contract": "table_only",
        "setting_status": "initial_validation_candidate",
    },
    "unet": {
        "family": "convolutional_nn",
        "role": "local multiscale CNN reference",
        "input_contract": "table_plus_structure:grid_pack",
        "setting_status": "architecture_aware_candidate",
    },
    "fno": {
        "family": "neural_operator",
        "role": "current spectral-operator reference",
        "input_contract": "table_plus_structure:grid_pack",
        "setting_status": "current_reference",
    },
    "ffno": {
        "family": "neural_operator",
        "role": "factorized spectral operator",
        "input_contract": "table_plus_structure:grid_pack",
        "setting_status": "architecture_aware_candidate",
    },
    "u_no": {
        "family": "neural_operator",
        "role": "multiscale spectral operator",
        "input_contract": "table_plus_structure:grid_pack",
        "setting_status": "architecture_aware_candidate",
    },
    "deeponet_pod": {
        "family": "pod_neural_operator",
        "role": "validation-adopted POD-DeepONet reference",
        "input_contract": "table_plus_structure:descriptor_branch",
        "setting_status": "validation_adopted_reference",
    },
    "deeponet_plasma": {
        "family": "neural_operator",
        "role": "branch/trunk coordinate-operator reference",
        "input_contract": "table_plus_structure:coord_pack",
        "setting_status": "existing_reference_single_run",
    },
    "cno": {
        "family": "neural_operator",
        "role": "local convolutional-operator reference",
        "input_contract": "table_plus_structure:grid_pack",
        "setting_status": "existing_reference_single_run",
    },
    "unetpp": {
        "family": "convolutional_nn",
        "role": "nested-skip convolutional reference",
        "input_contract": "table_plus_structure:grid_pack",
        "setting_status": "existing_reference_single_run",
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        default="data/outputs_merged_td_csv_periodic_ext0520_v2",
    )
    parser.add_argument(
        "--out-config-root",
        default="configs/experimental/gec_ccp_nn_operator_comparison_v1",
    )
    parser.add_argument(
        "--run-root",
        default="runs/gec_ccp_nn_operator_comparison_v1",
    )
    parser.add_argument("--protocol-prefix", default=PROTOCOL_PREFIX)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--models",
        nargs="+",
        choices=SUPPORTED_MODELS,
        default=list(MODELS),
        help="Models to generate. Defaults select the eight-model matrix.",
    )
    return parser.parse_args()


def comparison_config(
    model: str, seed: int, run_root: Path, dataset_root: Path, protocol_prefix: str
) -> dict[str, Any]:
    """Apply only the validation-adopted differences to the ext0520 recipes."""
    cfg = build_config(model, SIZE, seed, run_root, dataset_root, protocol_prefix)
    cfg["eval"]["protocol_variant"] += f"_seed{seed}"
    cfg["eval_protocol"] = {"mode": "primary_axis", "primary_split": "interp"}
    runtime = cfg["runtime"]
    structure = runtime["structure"]
    structure["adapter_mode"] = resolve_effective_adapter_mode(
        model, runtime["input_mode"], structure["adapter_mode"]
    )

    section = cfg["models"][model]
    options = section["model_cfg"]
    selection = section["selection"]
    selection.update(eval_every_n_epochs=2, warmup_epochs=8)
    if model in GLOBAL_MODELS:
        if model == "global_mlp":
            section.update(epochs=200, lr=6e-4)
        else:
            section.update(epochs=220, lr=4e-4)
            section["layer_lr_multiplier"]["output"] = 10.0
            section["output_head_refresh"]["ridge"] = 3e-4
            options.update(width=48, blocks=3, dropout=0.02, weight_decay=1e-4)
            if model == "global_resmlp":
                options["residual_scale"] = 0.5
            else:
                options["growth_rate"] = 12
        return cfg

    selection["early_stopping"] = {
        "enabled": True,
        "patience_epochs": 32 if model == "fno" else 40,
        "min_delta": 0.0,
    }
    if model == "deeponet_pod":
        section["epochs"] = 260
        section["optimizer"].update(lr=section["lr"], weight_decay=1e-4, betas=[0.9, 0.999], eps=1e-8)
        basis = options["basis"]
        basis.update(rank=24, min_rank=6, energy_threshold=0.99999, coeff_std_floor_rel=0.01)
        section["model_cfg"] = {
            "hidden": [192, 192],
            "coeff_loss_weight": 0.02,
            "basis": basis,
            "branch": deepcopy(POD_BRANCH),
        }
    elif model == "deeponet_plasma":
        options["branch_mode"] = "cond_only"
        del options["sensor_pool_mode"]
        section["input_features"]["distance_transform"].update(signed_tanh_tau=8.0, proximity_tau=6.0)
    elif model in {"unet", "fno", "ffno", "u_no"}:
        section.update(epochs=200 if model == "fno" else 220, lr=3e-4)
        section["optimizer"].update(
            lr=section["lr"], weight_decay=3e-4, warmup_epochs=8 if model in {"unet", "u_no"} else 5
        )
        if model == "unet":
            options["conv_cfg"].update(base_channels=48, upsample_mode="resize_conv")
        elif model == "u_no":
            options["uno_cfg"].update(width=96, padding_fraction=0.05, padding_mode="reflect")
        else:
            options["spectral_cfg"]["width"] = 96
            if model == "ffno":
                options["n_modes"] = 16
                options["spectral_cfg"]["local_skip_cfg"]["kernel_size"] = 3
    return cfg


def _manifest_row(
    *,
    model: str,
    seed: int,
    config_path: Path,
    run_root: Path,
    payload: dict[str, Any],
    protocol_prefix: str,
) -> dict[str, Any]:
    section = payload["models"][model]
    metadata = MODEL_MANIFEST[model]
    return {
        "seed": int(seed),
        "dataset_size": SIZE,
        "model_id": model,
        "family": metadata["family"],
        "role": metadata["role"],
        "input_contract": metadata["input_contract"],
        "setting_status": metadata["setting_status"],
        "protocol_prefix": str(protocol_prefix),
        "epochs": int(section["epochs"]),
        "lr": float(section["lr"]),
        "selection_split": "interp_validation_only",
        "test_metrics_used_for_config": False,
        "config": config_path.as_posix(),
        "output_dir": (
            run_root / f"seed_{seed}" / f"n{SIZE}" / model
        ).as_posix(),
    }


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("refusing to write an empty config manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = _parse_args()
    seeds = [int(seed) for seed in args.seeds]
    models = tuple(str(model) for model in args.models)
    if not seeds or len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError("--seeds must contain unique non-negative integers")
    if not models or len(models) != len(set(models)):
        raise ValueError("--models must contain unique model identifiers")

    out_root = Path(args.out_config_root)
    run_root = Path(args.run_root)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for model in models:
            payload = comparison_config(
                model, seed, run_root, Path(args.dataset_root), args.protocol_prefix
            )
            config_path = (
                out_root / f"seed_{seed}" / f"n{SIZE}" / f"{model}.yaml"
            )
            write_config(config_path, payload, base_dir=ROOT)
            rows.append(_manifest_row(
                model=model, seed=seed, config_path=config_path, run_root=run_root,
                payload=payload, protocol_prefix=args.protocol_prefix,
            ))
            print(config_path)
    _write_manifest(out_root / "config_matrix.csv", rows)
    print(out_root / "config_matrix.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
