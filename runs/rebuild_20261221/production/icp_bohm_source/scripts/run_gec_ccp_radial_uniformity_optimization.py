"""Optimize the trained conference GEC-CCP FFNO for radial ne uniformity."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.gec_ccp.assimilation import (
    case_inputs,
    load_cases,
    load_interpolation_predictor,
    sample_profile,
)


DEFAULT_RUN = Path("runs/rebuild_20261221/production/gec_selection/seed_412/n78/ffno")
DEFAULT_OUT = Path("runs/gec_ccp_radial_uniformity_r0_50_conference_v1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--case-id", default="case_td003_pp0_3_gamma_004__steady")
    parser.add_argument("--z-mm", type=float, default=12.7)
    parser.add_argument("--r-max-mm", type=float, default=50.0)
    parser.add_argument("--r-step-mm", type=float, default=1.0)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument("--cpu-threads", type=int, default=min(os.cpu_count() or 1, 20))
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, args.cpu_threads))
    torch.set_num_interop_threads(1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cases = load_cases(args.run_root)
    case = cases[args.case_id]
    geom, axis = case_inputs(case)
    engine = load_interpolation_predictor(args.run_root, "ffno")
    geom_ctx = engine.geometry(geom, axis=axis)
    radii_m = 1e-3 * np.arange(0.0, args.r_max_mm + 0.5 * args.r_step_mm, args.r_step_mm)
    z_m = 1e-3 * args.z_mm
    fixed_td = float(case["cond"]["Td"])
    rows: list[dict[str, float | int]] = []

    def evaluate(pp0: float, pa: float, gamma: float) -> tuple[float, float, float, np.ndarray]:
        result = engine.predict(
            cond={"PP0": pp0, "PA": pa, "gamma": gamma, "Td": fixed_td},
            geom=geom, axis=axis,
        )
        profile = sample_profile(engine, result.fields_phys["ne"], geom_ctx, z_m, radii_m)
        mean = float(np.mean(profile))
        std = float(np.std(profile))
        if not np.isfinite(mean) or mean <= 0.0:
            raise ValueError(f"invalid mean density: {mean}")
        return std / mean, mean, std, profile

    baseline_cond = {"PP0": 3.0, "PA": 0.10, "gamma": 0.04}
    baseline_loss, baseline_mean, baseline_std, baseline_profile = evaluate(**{
        "pp0": baseline_cond["PP0"], "pa": baseline_cond["PA"], "gamma": baseline_cond["gamma"]
    })

    def objective(trial: optuna.Trial) -> float:
        pp0 = trial.suggest_float("PP0", 1.0, 5.0)
        pa = trial.suggest_float("PA", 0.05, 0.20)
        gamma = trial.suggest_float("gamma", 0.04, 0.10)
        loss, mean, std, _ = evaluate(pp0, pa, gamma)
        trial.set_user_attr("mean_density_m-3", mean)
        trial.set_user_attr("std_density_m-3", std)
        return loss

    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=12, multivariate=True)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    started = time.perf_counter()
    study.optimize(objective, n_trials=args.trials)
    elapsed = time.perf_counter() - started
    incumbent = float("inf")
    for trial in study.trials:
        incumbent = min(incumbent, float(trial.value))
        rows.append({
            "trial": trial.number + 1, **{k: float(v) for k, v in trial.params.items()},
            "loss_cv": float(trial.value), "best_loss_cv": incumbent,
            "mean_density_m-3": float(trial.user_attrs["mean_density_m-3"]),
            "std_density_m-3": float(trial.user_attrs["std_density_m-3"]),
        })
    best = {k: float(v) for k, v in study.best_params.items()}
    best_loss, best_mean, best_std, best_profile = evaluate(best["PP0"], best["PA"], best["gamma"])

    with (args.out_root / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    x = np.arange(1, len(rows) + 1)
    ax.scatter(x, [r["loss_cv"] for r in rows], s=15, alpha=0.35, label="Trial loss")
    ax.plot(x, [r["best_loss_cv"] for r in rows], lw=2.2, label="Best so far")
    ax.set(xlabel="Trial", ylabel=r"Loss $\sigma(n_e)/\overline{n_e}$",
           title="GEC-CCP radial electron-density uniformity optimization")
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.out_root / f"loss_history.{suffix}", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(radii_m * 1e3, baseline_profile, label="Conference baseline", lw=2)
    ax.plot(radii_m * 1e3, best_profile, label="Optimized", lw=2)
    ax.set(xlabel="r [mm]", ylabel=r"$n_e$ [m$^{-3}$]", title=f"Radial profile at z={args.z_mm:g} mm")
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(args.out_root / "best_radial_profile.png", dpi=220); plt.close(fig)

    split = json.loads((args.run_root / "preprocessing/split/split_interp_v1.json").read_text(encoding="utf-8"))
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "model": "FFNO",
        "trained_run": str(args.run_root), "training_seed": engine.checkpoint_meta["effective_seed"],
        "training_cases": len(split["train"]),
        "objective": "uniform-radius coefficient of variation: std(ne)/mean(ne)",
        "radial_range_mm": [0.0, args.r_max_mm], "radial_step_mm": args.r_step_mm,
        "z_mm": args.z_mm, "fixed_Td": fixed_td,
        "search_space": {"PP0": [1.0, 5.0], "PA": [0.05, 0.20], "gamma": [0.04, 0.10]},
        "optimizer": "Optuna TPE", "optimizer_seed": args.seed, "trials": args.trials,
        "wall_seconds": elapsed, "baseline_conditions": baseline_cond,
        "baseline_loss": baseline_loss, "baseline_mean_density_m-3": baseline_mean,
        "baseline_std_density_m-3": baseline_std, "best_conditions": best,
        "best_loss": best_loss, "best_mean_density_m-3": best_mean,
        "best_std_density_m-3": best_std,
        "improvement_percent": 100.0 * (baseline_loss - best_loss) / baseline_loss,
    }
    (args.out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
