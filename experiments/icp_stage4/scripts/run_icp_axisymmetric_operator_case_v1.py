"""Generate and run the staged ICP axisymmetric operator comparison v1."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import subprocess
import time
from copy import deepcopy
from pathlib import Path
from typing import Any


from plasma_surrogate.core.config import write_config


ROOT = Path(__file__).resolve().parents[3]
MODELS = ("u_no", "cno", "ffno", "fno")
REPRESENTATIONS = ("dimension", "union_sdf")
SEEDS = (411, 823, 1237)
sys.path.insert(0, str(ROOT))
from experiments.foundation.run_frozen_task import fit_comparison, execution_seconds
from experiments.icp_stage4.scripts.generate_icp_stage4_axisymmetric_dimension_v4 import make_config as dimension
from experiments.icp_stage4.scripts.generate_icp_stage4_axisymmetric_neumann_v4 import make_config as union_sdf

SOURCES = {"dimension": dimension, "union_sdf": union_sdf}
CANDIDATES: dict[str, tuple[dict[str, Any], ...]] = {
    "u_no": (
        {"n_modes": 8, "uno_cfg": {"width": 32, "n_layers": 4, "dropout": 0.0}, "native_scale": 4, "spatial_loss": False},
        {"n_modes": 12, "uno_cfg": {"width": 48, "n_layers": 4, "dropout": 0.0}, "native_scale": 4, "spatial_loss": True},
        {"n_modes": 16, "uno_cfg": {"width": 64, "n_layers": 5, "dropout": 0.0}, "native_scale": 4, "spatial_loss": True},
    ),
    "fno": (
        {"n_modes": 8, "spectral_cfg": {"width": 32, "n_layers": 4, "dropout": 0.0, "dealias_ratio": 0.67, "taper_alpha": 4.0, "skip_filter": "match_spectral"}, "native_scale": 4, "spatial_loss": False},
        {"n_modes": 12, "spectral_cfg": {"width": 48, "n_layers": 4, "dropout": 0.0, "dealias_ratio": 0.67, "taper_alpha": 4.0, "skip_filter": "match_spectral"}, "native_scale": 4, "spatial_loss": True},
        {"n_modes": 16, "spectral_cfg": {"width": 64, "n_layers": 4, "dropout": 0.0, "dealias_ratio": 0.67, "taper_alpha": 4.0, "skip_filter": "match_spectral"}, "native_scale": 4, "spatial_loss": True},
    ),
    "ffno": (
        {"n_modes": 8, "spectral_cfg": {"width": 32, "n_layers": 4, "dropout": 0.0, "dealias_ratio": 0.85, "taper_alpha": 1.5, "skip_filter": "none", "factorized_cfg": {"enabled": True, "mode": "separable_1d", "share_weights": False}, "local_skip_cfg": {"enabled": True, "init_scale": 0.1}, "axis_mix_cfg": {"enabled": True, "init_h": 1.0, "init_w": 1.0}}, "native_scale": 4, "spatial_loss": False},
        {"n_modes": 12, "spectral_cfg": {"width": 48, "n_layers": 4, "dropout": 0.0, "dealias_ratio": 0.85, "taper_alpha": 1.5, "skip_filter": "none", "factorized_cfg": {"enabled": True, "mode": "separable_1d", "share_weights": False}, "local_skip_cfg": {"enabled": True, "init_scale": 0.1}, "axis_mix_cfg": {"enabled": True, "init_h": 1.0, "init_w": 1.0}}, "native_scale": 4, "spatial_loss": True},
        {"n_modes": 16, "spectral_cfg": {"width": 64, "n_layers": 4, "dropout": 0.0, "dealias_ratio": 0.85, "taper_alpha": 1.5, "skip_filter": "none", "factorized_cfg": {"enabled": True, "mode": "separable_1d", "share_weights": False}, "local_skip_cfg": {"enabled": True, "init_scale": 0.1}, "axis_mix_cfg": {"enabled": True, "init_h": 1.0, "init_w": 1.0}}, "native_scale": 4, "spatial_loss": True},
    ),
    "cno": (
        {"cno_cfg": {"width": 32, "n_layers": 4, "dropout": 0.0, "kernel_size": 3}, "native_scale": 4, "spatial_loss": False},
        {"cno_cfg": {"width": 48, "n_layers": 4, "dropout": 0.0, "kernel_size": 5, "dilation_cycle": [1, 2], "multiresolution": True}, "native_scale": 4, "spatial_loss": True},
        {"cno_cfg": {"width": 64, "n_layers": 5, "dropout": 0.0, "kernel_size": 7, "dilation_cycle": [1, 2, 4], "multiresolution": True}, "native_scale": 4, "spatial_loss": True},
    ),
}


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config-root", type=Path, default=ROOT / "configs/experimental/icp_stage4/generated_axisymmetric_operator_case_v1")
    p.add_argument("--run-root", type=Path, default=ROOT / "runs/icp_axisymmetric_operator_case_v1")
    p.add_argument("--unet-root", type=Path, help="Include both matched U-Net controls at this root")
    p.add_argument("--stage", choices=("generate", "screen", "final", "optimize", "all"), default="generate")
    p.add_argument("--poll-seconds", type=int, default=60)
    p.add_argument("--idle-checks", type=int, default=3)
    p.add_argument("--max-gpu-util", type=float, default=10.0)
    p.add_argument("--max-gpu-mem-mib", type=float, default=2200.0)
    p.add_argument("--wait-command-absent", action="append", default=[])
    p.add_argument("--smoke", action="store_true")
    return p.parse_args()


def _family_cfg(base: dict[str, Any], *, model: str, candidate: int, epochs: int, seed: int, output_dir: Path) -> dict[str, Any]:
    cfg = deepcopy(base)
    cfg["run_dir"] = str(output_dir.resolve())
    cfg["seed"] = int(seed)
    cfg["metadata"].update(study="icp_axisymmetric_operator_case_v1", model=model,
                           candidate=candidate, seed=seed, training_epochs=epochs)
    family = cfg["models"].pop("unet")
    recipe = deepcopy(CANDIDATES[model][candidate])
    spatial_loss = bool(recipe.pop("spatial_loss"))
    native_scale = int(recipe.pop("native_scale"))
    family["epochs"] = int(epochs)
    family["lr"] = 3.0e-4
    family["optimizer"] = {"type": "adamw", "lr": 3.0e-4, "betas": [0.9, 0.999], "eps": 1.0e-8, "weight_decay": 1.0e-4, "schedule": "cosine", "warmup_epochs": 0}
    model_cfg = {"backend": "torch", "output_heads": {"mode": "shared"}, **recipe}
    model_cfg["operator_response_cfg"] = {"enabled": True, "density_imbalance_fraction": 0.05, "radial_padding_mode": "axisymmetric_neumann", "native_scale": native_scale, "padding_cells": 2}
    family["model_cfg"] = model_cfg
    family["selection"] = {"mode": "best_val_spatial_objective", "eval_every_n_epochs": 1, "warmup_epochs": min(5, max(0, epochs // 4)), "spatial": {"point_weight": 1.0, "gradient_weight": 0.10, "gradient_normalization": "target_rms", "gradient_epsilon": 0.05, "boundary_weight": 0.0}, "case_aggregation": {"median_weight": 1.0, "p90_weight": 0.25, "worst_weight": 0.05}}
    cfg["models"][model] = family
    supervised = cfg["train"]["loss"]["supervised"]
    # The adopted physical density shape/inventory decomposition is mutually
    # exclusive with supervised gradient/multiscale terms.  Spatial gradients
    # remain part of validation checkpoint selection, so the learning contract
    # stays physical while model selection still rewards smooth accurate fields.
    supervised["spatial"] = {"gradient_weight": 0.0, "gradient_normalization": "target_rms", "gradient_epsilon": 0.05, "multiscale_weight": 0.0, "multiscale_scales": [2, 4]}
    cfg["metadata"]["supervised_spatial_loss_requested"] = spatial_loss
    cfg["metadata"]["supervised_spatial_loss_effective"] = False
    cfg["eval"]["protocol_variant"] = f"icp_operator_v1_{model}_{candidate}_seed{seed}"
    return cfg


def generate(args: argparse.Namespace) -> list[dict[str, Any]]:
    args.config_root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for representation in REPRESENTATIONS:
        base = SOURCES[representation](smoke=args.smoke)
        if args.unet_root is not None:
            control = deepcopy(base)
            control["run_dir"] = str((args.unet_root / representation).resolve())
            write_config(args.config_root / "unet" / f"{representation}.yaml", control, base_dir=ROOT)
        for model in MODELS:
            for candidate in range(len(CANDIDATES[model])):
                run = args.run_root / "screen" / representation / model / f"candidate_{candidate}"
                path = args.config_root / "screen" / representation / model / f"candidate_{candidate}.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                cfg = _family_cfg(base, model=model, candidate=candidate, epochs=2 if args.smoke else 20, seed=411, output_dir=run)
                write_config(path, cfg, base_dir=ROOT)
                manifest.append({"stage": "screen", "representation": representation, "model": model, "candidate": candidate, "seed": 411, "config": str(path), "run": str(run)})
    (args.config_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _gpu_state() -> tuple[float, float]:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    mem, util = out.strip().splitlines()[0].split(",", 1)
    return float(mem), float(util)


def _blocked(patterns: list[str]) -> bool:
    if not patterns or os.name != "nt":
        return False
    ps = "Get-CimInstance Win32_Process | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    text = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, stderr=subprocess.DEVNULL)
    try:
        rows = json.loads(text) if text.strip() else []
    except json.JSONDecodeError:
        return False
    if isinstance(rows, dict):
        rows = [rows]
    self_script = Path(__file__).name.lower()
    needles = [str(pattern).strip().lower() for pattern in patterns if str(pattern).strip()]
    for row in rows:
        command = str(dict(row).get("CommandLine") or "")
        lower = command.lower()
        if self_script in lower:
            continue
        if any(needle in lower for needle in needles):
            return True
    return False


def wait_idle(args: argparse.Namespace) -> None:
    count = 0
    while count < args.idle_checks:
        mem, util = _gpu_state()
        idle = mem <= args.max_gpu_mem_mib and util <= args.max_gpu_util and not _blocked(args.wait_command_absent)
        count = count + 1 if idle else 0
        print(f"[GPU GATE] idle={idle} consecutive={count}/{args.idle_checks} memory={mem:.0f}MiB util={util:.0f}%", flush=True)
        if count < args.idle_checks:
            time.sleep(max(5, args.poll_seconds))


def _run_config(args: argparse.Namespace, config: Path, run: Path) -> None:
    if not (run / "summary.json").is_file():
        wait_idle(args)
    fit_comparison(config, run.resolve())


def _score(run: Path) -> float:
    with (run / "leaderboard.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"Expected a single candidate at {run}")
    row = rows[0]
    if (row["validation_selection_metric"] != "selected_epoch_score"
            or row["validation_selection_mode"] != "min"
            or row["validation_selection_reliable"].lower() != "true"):
        raise ValueError(f"Missing reliable validation spatial objective at {run}")
    value = float(row["validation_selection_value"])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite validation spatial objective at {run}")
    return value


def generate_final(args: argparse.Namespace, manifest: list[dict[str, Any]]) -> list[dict[str, Any]]:
    final: list[dict[str, Any]] = []
    for representation in REPRESENTATIONS:
        base = SOURCES[representation](smoke=args.smoke)
        for model in MODELS:
            candidates = [x for x in manifest if x["representation"] == representation and x["model"] == model]
            winner = min(candidates, key=lambda x: (_score(Path(x["run"])), int(x["candidate"])))
            for seed in SEEDS:
                run = args.run_root / "final" / representation / model / f"seed_{seed}"
                path = args.config_root / "final" / representation / model / f"seed_{seed}.yaml"
                path.parent.mkdir(parents=True, exist_ok=True)
                cfg = _family_cfg(base, model=model, candidate=int(winner["candidate"]), epochs=2 if args.smoke else 120, seed=seed, output_dir=run)
                write_config(path, cfg, base_dir=ROOT)
                final.append({"stage": "final", "representation": representation, "model": model, "candidate": winner["candidate"], "seed": seed, "config": str(path), "run": str(run)})
    (args.config_root / "final_manifest.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return final


def _best_run(final: list[dict[str, Any]], model: str, representation: str) -> str:
    runs = [row for row in final if row["model"] == model and row["representation"] == representation]
    if sorted(row["seed"] for row in runs) != list(SEEDS):
        raise ValueError(f"Missing final runs for {model}/{representation}")
    return min(runs, key=lambda row: (_score(Path(row["run"])), row["seed"]))["run"]


def main() -> int:
    args = _args()
    if args.stage == "optimize":
        final = json.loads((args.config_root / "final_manifest.json").read_text(encoding="utf-8"))
        for item in final:
            execution_seconds(Path(item["run"]), config=Path(item["config"]))
    else:
        manifest = generate(args)
        if args.stage == "generate":
            print(args.config_root / "manifest.json")
            return 0
        if args.unet_root:
            for representation in REPRESENTATIONS:
                config = args.config_root / "unet" / f"{representation}.yaml"
                _run_config(args, config, args.unet_root / representation)
        for item in manifest:
            _run_config(args, Path(item["config"]), Path(item["run"]))
        final = generate_final(args, manifest)
        if args.stage == "screen":
            return 0
        for item in final:
            _run_config(args, Path(item["config"]), Path(item["run"]))
    if args.stage in {"optimize", "all"}:
        for model in MODELS:
            dimension_best = Path(_best_run(final, model, "dimension")).resolve()
            sdf_best = Path(_best_run(final, model, "union_sdf")).resolve()
            wait_idle(args)
            out = args.run_root.resolve() / "optimization" / model
            command = [sys.executable, str(ROOT / "experiments/icp_stage4/scripts/optimize_bohm_flux_hybrid_cmaes_lbfgs_v1.py"), "--dimension-run", str(dimension_best), "--sdf-run", str(sdf_best), "--out-dir", str(out), "--coil-counts", "2", "3", "4", "5", "6", "--wafer-layers", "10", "--radial-min", "0", "--radial-max", "20", "--radial-bins", "200", "--radial-binning", "uniform_radius", "--population-size", "48", "--cma-generations", "35", "--cma-restarts", "4", "--lbfgs-candidates", "6", "--budget-reference-coils", "2", "--population-growth-per-coil", "8", "--generation-growth-per-coil", "10", "--restart-growth-per-coil", "1", "--lbfgs-growth-per-coil", "1"]
            if args.smoke:
                command.append("--smoke")
            subprocess.run(command, cwd=ROOT, env=dict(os.environ), check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
