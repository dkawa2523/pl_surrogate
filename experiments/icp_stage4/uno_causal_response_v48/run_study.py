#!/usr/bin/env python
"""Generate and execute the fixed 957-case, 200-epoch, three-seed v48 study."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import yaml



HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from plasma_surrogate.cli.main import main as _cli_import_guard  # noqa: E402,F401
from causal_uno import CausalEMUNOBaseline  # noqa: E402


SEEDS = (411, 823, 1237)
EPOCHS = 200
DATASET = ROOT / "data/outputs_icp_stage4_plus_v43_vacuum_q3_v45"
RUN_ROOT = ROOT / "runs/icp_uno_causal_response_v48"
CONFIG_ROOT = HERE / "configs"
ASSET_ROOT = RUN_ROOT / "assets"

FORMAL_CONFIGS = {
    "D0_formal_dimension": ROOT
    / "experiments/icp_stage4/uno_epoch500_four_model_protocol_v47/configs/generated/formal_200epoch/formal_dimension.yaml",
    "E0_formal_sdf": ROOT
    / "experiments/icp_stage4/uno_epoch500_four_model_protocol_v47/configs/generated/formal_200epoch/formal_sdf.yaml",
}
CURRENT_INITIAL = {
    "D0_formal_dimension": ROOT
    / "configs/experimental/icp_stage4/conference_continuity_v45/initial_weights/conference_dimension_seed1237.npz",
    "E0_formal_sdf": ROOT
    / "configs/experimental/icp_stage4/conference_continuity_v45/initial_weights/conference_sdf_seed1237.npz",
}
OLD_FAMILY = {
    "D0_formal_dimension": "dimension",
    "E0_formal_sdf": "union_sdf",
}
PREEXISTING = {
    ("D0_formal_dimension", 1237): ROOT
    / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch/formal_dimension/seed_1237",
    ("E0_formal_sdf", 1237): ROOT
    / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch/formal_sdf/seed_1237",
}
FORMAL_SDF_CHECKPOINT_META = PREEXISTING[("E0_formal_sdf", 1237)] / (
    "models/u_no/eval_protocol/interp/checkpoints/meta.json"
)

STATIC = ("x", "y", "mask_plasma", "distance_signed", "distance_any")
CAUSAL_FEATURES = (
    *STATIC,
    "part_sdf_union",
    "part_source_mean",
    "vacuum_aphi_unit",
    "vacuum_br_unit",
    "vacuum_bz_unit",
    "vacuum_bmag_unit",
    *(f"sdf_coil_{slot:02d}" for slot in range(1, 7)),
)

VARIANTS: dict[str, dict[str, Any]] = {
    "D0_formal_dimension": {
        "kind": "formal",
        "question": "Dimension-parameter control under the identical 957-case protocol.",
    },
    "E0_formal_sdf": {
        "kind": "formal",
        "question": "Adopted Formal SDF control under the identical 957-case protocol.",
    },
    "E1_causal_em": {
        "kind": "causal",
        "em_aux_weight": 0.15,
        "absolute_cvar_weight": 0.0,
        "pair_response_weight": 0.0,
        "inventory_modulation": False,
        "question": "Does a supervised Aphi/Pabs bottleneck make the SDF-to-plasma path causally useful?",
    },
    "E2_causal_em_pair": {
        "kind": "causal",
        "em_aux_weight": 0.15,
        "absolute_cvar_weight": 0.03,
        "pair_response_weight": 0.10,
        "inventory_modulation": False,
        "question": "Does matched structural-response training improve geometry sensitivity and tail cases?",
    },
    "E3_causal_em_pair_inventory": {
        "kind": "causal",
        "em_aux_weight": 0.15,
        "absolute_cvar_weight": 0.03,
        "pair_response_weight": 0.10,
        "inventory_modulation": True,
        "question": "Does a global density-inventory modulation recover amplitude after the causal bottleneck?",
    },
}


def _read_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid YAML payload: {path}")
    return payload


def _old_checkpoint(variant: str, seed: int) -> Path:
    family = OLD_FAMILY[variant]
    return ROOT / (
        f"runs/icp_axisymmetric_operator_case_v1/final/{family}/u_no/seed_{seed}/"
        "models/u_no/eval_protocol/structure_holdout/checkpoints/weights.npz"
    )


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as stored:
        return {key: np.asarray(stored[key], dtype=np.float32) for key in stored.files}


def _formal_initial(variant: str, seed: int) -> tuple[Path, dict[str, Any]]:
    old_path = _old_checkpoint(variant, seed)
    current_path = CURRENT_INITIAL[variant]
    old = _load_npz(old_path)
    current = _load_npz(current_path)
    if set(old) != set(current):
        raise ValueError(f"formal warm-start key mismatch for {variant}, seed={seed}")
    replaced: list[str] = []
    for key in old:
        if old[key].shape != current[key].shape:
            raise ValueError(f"formal warm-start shape mismatch: {variant}, {seed}, {key}")
        if key.endswith(("density_means", "density_scales", "density_reference_scale")):
            old[key] = current[key].copy()
            replaced.append(key)
    out = CONFIG_ROOT / "initial_weights" / f"{variant}_seed{seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **old)
    metadata = {
        "schema": "icp-v48-formal-warm-start-v1",
        "variant": variant,
        "seed": seed,
        "source_seed_checkpoint": str(old_path.relative_to(ROOT)),
        "current_957_case_density_buffers": str(current_path.relative_to(ROOT)),
        "replaced_density_buffers": replaced,
        "independent_seed_state": True,
    }
    out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out, metadata


def _causal_model(source_cfg: dict[str, Any], variant: str, spec: dict[str, Any], seed: int):
    model_cfg = deepcopy(source_cfg["train"]["u_no"]["model_cfg"])
    checkpoint_meta = json.loads(FORMAL_SDF_CHECKPOINT_META.read_text(encoding="utf-8"))
    model_cfg["operator_response_cfg"] = deepcopy(checkpoint_meta["operator_response_cfg"])
    uno_cfg = dict(model_cfg["uno_cfg"])
    uno_cfg.update(
        {
            "experimental_variant": variant,
            "em_aux_weight": float(spec["em_aux_weight"]),
            "absolute_cvar_weight": float(spec["absolute_cvar_weight"]),
            "absolute_cvar_fraction": 0.20,
            "inventory_modulation": bool(spec["inventory_modulation"]),
        }
    )
    return CausalEMUNOBaseline(
        input_dim=2,
        grid_shape=(440, 600),
        out_channels=4,
        output_keys=["ne", "ni", "Te", "phi"],
        seed=int(seed),
        with_rho_eff_head=False,
        n_modes=int(model_cfg.get("n_modes", 16)),
        head_mlp=dict(model_cfg.get("head_mlp", {})),
        input_feature_channels=list(CAUSAL_FEATURES),
        uno_cfg=uno_cfg,
        backend="torch",
        output_heads=dict(model_cfg.get("output_heads", {})),
        target_role_schema=dict(model_cfg.get("target_role_schema", {})),
        operator_response_cfg=dict(model_cfg["operator_response_cfg"]),
    )


def _copy_same_shape(
    target: dict[str, np.ndarray], source: dict[str, np.ndarray], target_key: str, source_key: str
) -> int:
    if target_key not in target or source_key not in source:
        return 0
    if target[target_key].shape != source[source_key].shape:
        return 0
    target[target_key] = source[source_key].copy()
    return int(target[target_key].size)


def _causal_initial(
    variant: str, spec: dict[str, Any], seed: int, source_cfg: dict[str, Any], formal_sdf: Path
) -> tuple[Path, dict[str, Any]]:
    model = _causal_model(source_cfg, variant, spec, seed)
    state = model.state_dict_numpy()
    source = _load_npz(formal_sdf)
    copied = 0
    copied_keys: list[str] = []
    for key in ("torch::density_means", "torch::density_scales", "torch::density_reference_scale"):
        count = _copy_same_shape(state, source, key, key)
        if count:
            copied += count
            copied_keys.append(key)
    suffixes = (
        "global_mix.weight_pos",
        "global_mix.weight_neg",
        "local_mix.0.weight",
        "local_mix.0.bias",
        "local_mix.2.weight",
        "local_mix.2.bias",
        "skip.weight",
        "skip.bias",
        "norm.weight",
        "norm.bias",
    )
    for block in range(3):
        for suffix in suffixes:
            target_key = f"torch::backbone.carrier_blocks.{block}.{suffix}"
            source_key = f"torch::backbone.blocks.{block}.{suffix}"
            count = _copy_same_shape(state, source, target_key, source_key)
            if count:
                copied += count
                copied_keys.append(target_key)
    for block in range(2):
        for suffix in suffixes:
            target_key = f"torch::backbone.response_blocks.{block}.{suffix}"
            source_key = f"torch::backbone.blocks.{block + 3}.{suffix}"
            count = _copy_same_shape(state, source, target_key, source_key)
            if count:
                copied += count
                copied_keys.append(target_key)
    for key in tuple(state):
        if key.startswith("torch::backbone.post."):
            count = _copy_same_shape(state, source, key, key)
            if count:
                copied += count
                copied_keys.append(key)
    out = CONFIG_ROOT / "initial_weights" / f"{variant}_seed{seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **state)
    trainable = int(
        sum(
            value.size
            for key, value in state.items()
            if not key.endswith(("density_means", "density_scales", "density_reference_scale"))
        )
    )
    metadata = {
        "schema": "icp-v48-causal-warm-start-v1",
        "variant": variant,
        "seed": seed,
        "source_formal_sdf": str(formal_sdf.relative_to(ROOT)),
        "copied_keys": sorted(copied_keys),
        "copied_parameter_elements_lower_bound": copied,
        "target_parameter_elements": trainable,
        "copied_fraction_lower_bound": float(copied / max(trainable, 1)),
        "new_causal_modules_randomly_initialized": True,
        "all_layers_trainable": True,
    }
    out.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    del model
    return out, metadata


def _base_benchmark(variant: str) -> dict[str, Any]:
    source_name = variant if variant in FORMAL_CONFIGS else "E0_formal_sdf"
    payload = _read_yaml(FORMAL_CONFIGS[source_name])
    return deepcopy(payload["benchmark"])


def _config_for(
    variant: str,
    spec: dict[str, Any],
    seed: int,
    epochs: int,
    initial_weights: Path,
    suffix: str,
) -> dict[str, Any]:
    cfg = _base_benchmark(variant)
    run_dir = RUN_ROOT / suffix / variant / f"seed_{seed}"
    cfg["output_dir"] = run_dir.relative_to(ROOT).as_posix()
    cfg["seed"] = int(seed)
    cfg["dataset"]["root"] = DATASET.relative_to(ROOT).as_posix()
    cfg["dataset"]["index_csv"] = "index.csv"
    # The response controls pp/pp0 are common.  D0 additionally retains its
    # formal dimension-vector inputs; replacing those by the SDF condition
    # schema would invalidate the representation comparison.
    if variant != "D0_formal_dimension":
        cfg["dataset"]["cond_columns"] = ["pp", "pp0"]
    cfg["split"]["fixed_interp"] = {
        "path": (DATASET / "split_membership.json").relative_to(ROOT).as_posix(),
        "allow_unassigned": False,
    }
    cfg["split"]["structure_holdout"] = {"enabled": False, "required": False}
    cfg["eval_protocol"]["primary_split"] = "interp"
    cfg["eval_protocol"]["scope"] = "u_no_isolated"
    train = cfg["train"]["u_no"]
    train["epochs"] = int(epochs)
    train["batch_size_cases"] = 16
    train["initial_weights_path"] = initial_weights.relative_to(ROOT).as_posix()
    # All five variants use the exact same main loss, optimizer, validation
    # cadence, and checkpoint-selection objective.  Only the declared model
    # representation/auxiliary objective changes.
    train["selection"]["warmup_epochs"] = min(5, max(0, int(epochs) // 4))
    train["selection"]["eval_every_n_epochs"] = 1
    if spec["kind"] == "causal":
        train["input_features"]["features"] = list(CAUSAL_FEATURES)
        model_cfg = deepcopy(train["model_cfg"])
        checkpoint_meta = json.loads(FORMAL_SDF_CHECKPOINT_META.read_text(encoding="utf-8"))
        model_cfg["operator_response_cfg"] = deepcopy(checkpoint_meta["operator_response_cfg"])
        model_cfg["uno_cfg"].update(
            {
                "experimental_variant": variant,
                "em_aux_weight": float(spec["em_aux_weight"]),
                "absolute_cvar_weight": float(spec["absolute_cvar_weight"]),
                "absolute_cvar_fraction": 0.20,
                "inventory_modulation": bool(spec["inventory_modulation"]),
            }
        )
        train["model_cfg"] = model_cfg
        coord = cfg["preprocessing"]["coord_features"]
        coord["channels_from_profile"] = "icp_coil_sdf_source_mean_vacuum_structure_v1"
        coord["static_output"] = "features/static_spatial_feature_pack.npz"
        coord["case_structure_output"] = "features/case_structure_feature_pack.npz"
        coord["require_case_variation"] = True
        cfg["runtime"]["structure"]["feature_profile"] = "icp_coil_sdf_source_mean_vacuum_structure_v1"
        cfg["runtime"]["structure"]["provider_mode"] = "parametric_parts"
    cfg["eval"]["protocol_variant"] = f"icp_v48_{variant}_seed{seed}"
    cfg.setdefault("metadata", {}).update(
        {
            "study": "icp_uno_causal_response_v48",
            "experimental_only": spec["kind"] == "causal",
            "formal_conference_model_untouched": True,
            "v48_variant": variant,
            "hypothesis": spec["question"],
            "seed": int(seed),
            "epochs": int(epochs),
            "current_dataset_case_count": 957,
            "fixed_split_path": "data/outputs_icp_stage4_plus_v43_vacuum_q3_v45/split_membership.json",
            "selection_contract": "identical formal spatial objective",
            "test_usage": "final evaluation only; never training or checkpoint selection",
        }
    )
    if spec["kind"] == "causal":
        cfg["metadata"].update(
            {
                "experimental_profile_channels": list(CAUSAL_FEATURES),
                "aux_target_path": (ASSET_ROOT / "aux_targets_native.npy").relative_to(ROOT).as_posix(),
                "aux_target_metadata_path": (ASSET_ROOT / "aux_targets_native.json").relative_to(ROOT).as_posix(),
                "pair_map_path": (ASSET_ROOT / "matched_pairs.json").relative_to(ROOT).as_posix(),
                "pair_response_weight": float(spec["pair_response_weight"]),
                "pair_cases_per_epoch": 128,
            }
        )
    return {"benchmark": cfg}


def _validate_contract(manifest: list[dict[str, Any]], epochs: int) -> None:
    rows = list(__import__("csv").DictReader((DATASET / "index.csv").open("r", encoding="utf-8-sig")))
    split = json.loads((DATASET / "split_membership.json").read_text(encoding="utf-8"))
    assigned = [case for name in ("train", "val", "test") for case in split[name]]
    if len(rows) != 957 or len(assigned) != 957 or len(set(assigned)) != 957:
        raise ValueError("v48 requires exactly 957 uniquely assigned cases")
    expected = {(variant, seed) for variant in VARIANTS for seed in SEEDS}
    actual = {(str(item["variant"]), int(item["seed"])) for item in manifest}
    if actual != expected:
        raise ValueError("v48 manifest must contain every variant x seed combination exactly once")
    if any(int(item["epochs"]) != int(epochs) for item in manifest):
        raise ValueError("v48 manifest epoch count is inconsistent")
    contract = {
        "schema": "icp-v48-comparison-contract-v1",
        "dataset": DATASET.relative_to(ROOT).as_posix(),
        "case_count": len(rows),
        "fixed_split": (DATASET / "split_membership.json").relative_to(ROOT).as_posix(),
        "split_counts": {name: len(split[name]) for name in ("train", "val", "test")},
        "epochs": int(epochs),
        "seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "shared": [
            "same 957 cases",
            "same fixed train/val/test membership",
            "same 200 epoch budget in final study",
            "same main supervised objective",
            "same optimizer and learning-rate schedule",
            "same validation checkpoint-selection objective",
            "test is evaluation-only",
        ],
    }
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    (CONFIG_ROOT / "comparison_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def generate(epochs: int, smoke: bool) -> list[dict[str, Any]]:
    if not (ASSET_ROOT / "aux_targets_native.npy").is_file():
        raise FileNotFoundError("run prepare_assets.py before generating v48 configs")
    suffix = "smoke" if smoke else "final"
    effective_epochs = 2 if smoke else int(epochs)
    source_sdf = _base_benchmark("E0_formal_sdf")
    formal_initials: dict[tuple[str, int], Path] = {}
    formal_meta: dict[tuple[str, int], dict[str, Any]] = {}
    for variant in ("D0_formal_dimension", "E0_formal_sdf"):
        for seed in SEEDS:
            path, metadata = _formal_initial(variant, seed)
            formal_initials[(variant, seed)] = path
            formal_meta[(variant, seed)] = metadata
    manifest: list[dict[str, Any]] = []
    for variant, spec in VARIANTS.items():
        for seed in SEEDS:
            if spec["kind"] == "formal":
                initial = formal_initials[(variant, seed)]
                warm_meta = formal_meta[(variant, seed)]
            else:
                initial, warm_meta = _causal_initial(
                    variant, spec, seed, source_sdf, formal_initials[("E0_formal_sdf", seed)]
                )
            payload = _config_for(variant, spec, seed, effective_epochs, initial, suffix)
            path = CONFIG_ROOT / suffix / variant / f"seed_{seed}.yaml"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
            reuse = None if smoke else PREEXISTING.get((variant, seed))
            run_path = reuse or (ROOT / payload["benchmark"]["output_dir"])
            manifest.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "epochs": effective_epochs,
                    "config": path.relative_to(ROOT).as_posix(),
                    "run": run_path.relative_to(ROOT).as_posix(),
                    "preexisting_exact_run": bool(reuse),
                    "question": spec["question"],
                    "warm_start": warm_meta,
                }
            )
    _validate_contract(manifest, effective_epochs)
    manifest_path = CONFIG_ROOT / f"manifest_{suffix}.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def run(manifest: list[dict[str, Any]], selected: set[str], selected_seeds: set[int]) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    python = ROOT / ".venv-torch/Scripts/python.exe"
    entry = HERE / "run_entry.py"
    for item in manifest:
        if selected and item["variant"] not in selected:
            continue
        if selected_seeds and int(item["seed"]) not in selected_seeds:
            continue
        run_dir = ROOT / item["run"]
        if bool(item["preexisting_exact_run"]) or (run_dir / "leaderboard.csv").is_file():
            print(f"SKIP completed {item['variant']} seed={item['seed']}: {run_dir}", flush=True)
            continue
        command = [
            str(python),
            str(entry),
            "benchmark",
            "run",
            "--config",
            str(ROOT / item["config"]),
        ]
        print(f"RUN {item['variant']} seed={item['seed']} ({item['epochs']} epochs)", flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("generate", "run", "all"), default="generate")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--variants", nargs="*", choices=tuple(VARIANTS), default=[])
    parser.add_argument("--seeds", nargs="*", type=int, choices=SEEDS, default=[])
    args = parser.parse_args()
    manifest = generate(max(1, int(args.epochs)), bool(args.smoke))
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    if args.stage in {"run", "all"}:
        run(manifest, set(args.variants), set(args.seeds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
