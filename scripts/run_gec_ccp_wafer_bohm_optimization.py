"""Optimize virtual-wafer Bohm-flux uniformity with the trained GEC-CCP FFNO."""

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
)
from experiments.gec_ccp.wafer import VirtualWafer


RUN_ROOT = Path("runs/rebuild_20261221/production/gec_selection/seed_412/n78/ffno")
OUT_ROOT = Path("runs/gec_ccp_ffno_wafer_bohm_optimization_r0_50_v1")
CASE_ID = "case_td003_pp0_3_gamma_004__steady"


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--case-id", default=CASE_ID)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument("--wafer-radius-mm", type=float, default=50.0)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--flux-floor-ratio", type=float, default=0.90)
    parser.add_argument("--cpu-threads", type=int, default=min(os.cpu_count() or 1, 20))
    args = parser.parse_args()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(max(1, args.cpu_threads))
    torch.set_num_interop_threads(1)
    args.out_root.mkdir(parents=True, exist_ok=True)

    case = load_cases(args.run_root)[args.case_id]
    engine = load_interpolation_predictor(args.run_root, "ffno")
    geom, axis = case_inputs(case)
    wafer = VirtualWafer(engine.geometry(geom, axis=axis), args.wafer_radius_mm, args.wafer_layers)
    fixed_td = float(case["cond"]["Td"])
    baseline_cond = {"PP0": 3.0, "PA": 0.10, "gamma": 0.04, "Td": fixed_td}

    def evaluate(cond: dict[str, float]) -> dict[str, object]:
        result = engine.predict(cond=cond, geom=geom, axis=axis)
        profile, mean_flux = wafer.flux(result.fields_phys)
        rel = profile / mean_flux - 1.0
        max_dev = float(np.max(np.abs(rel)))
        rms_dev = float(np.sqrt(np.sum(wafer.weights * rel * rel)))
        within5 = float(np.sum(wafer.weights[np.abs(rel) <= 0.05]))
        return {
            "profile": profile,
            "mean_flux": mean_flux,
            "max_deviation": max_dev,
            "area_rms_deviation": rms_dev,
            "area_within_5pct": within5,
        }

    baseline = evaluate(baseline_cond)
    minimum_flux = args.flux_floor_ratio * float(baseline["mean_flux"])
    rows: list[dict[str, object]] = []
    started = time.perf_counter()

    def objective(trial: optuna.Trial) -> float:
        cond = {
            "PP0": trial.suggest_float("PP0", 1.0, 5.0),
            "PA": trial.suggest_float("PA", 0.05, 0.20),
            "gamma": trial.suggest_float("gamma", 0.04, 0.10),
            "Td": fixed_td,
        }
        metrics = evaluate(cond)
        deficit = max(0.0, minimum_flux / max(float(metrics["mean_flux"]), 1e-30) - 1.0)
        objective_value = float(metrics["max_deviation"]) + 100.0 * deficit * deficit
        rows.append(
            {
                "trial": trial.number + 1,
                "PP0_W": cond["PP0"],
                "PA_Torr": cond["PA"],
                "gamma": cond["gamma"],
                "max_deviation_pct": 100.0 * float(metrics["max_deviation"]),
                "area_rms_deviation_pct": 100.0 * float(metrics["area_rms_deviation"]),
                "area_within_5pct_pct": 100.0 * float(metrics["area_within_5pct"]),
                "mean_flux_m-2_s-1": float(metrics["mean_flux"]),
                "flux_ratio_to_baseline": float(metrics["mean_flux"]) / float(baseline["mean_flux"]),
                "feasible": float(metrics["mean_flux"]) >= minimum_flux,
                "objective": objective_value,
                "elapsed_s": time.perf_counter() - started,
            }
        )
        return objective_value

    sampler = optuna.samplers.TPESampler(
        seed=args.seed, n_startup_trials=30, multivariate=True
    )
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial({"PP0": 3.0, "PA": 0.10, "gamma": 0.04})
    study.optimize(objective, n_trials=args.trials)
    wall_s = time.perf_counter() - started
    feasible_rows = [row for row in rows if bool(row["feasible"])]
    if not feasible_rows:
        raise ValueError("no trial reached the minimum mean Bohm flux")
    best_row = min(feasible_rows, key=lambda row: float(row["max_deviation_pct"]))
    best_cond = {
        "PP0": float(best_row["PP0_W"]),
        "PA": float(best_row["PA_Torr"]),
        "gamma": float(best_row["gamma"]),
        "Td": fixed_td,
    }
    best = evaluate(best_cond)

    _write_csv(args.out_root / "trials.csv", rows)
    profile_rows = []
    for radius, base_value, best_value in zip(
        1e3 * wafer.r_m,
        np.asarray(baseline["profile"]),
        np.asarray(best["profile"]),
        strict=True,
    ):
        profile_rows.append(
            {
                "r_mm": float(radius),
                "baseline_bohm_flux_m-2_s-1": float(base_value),
                "optimized_bohm_flux_m-2_s-1": float(best_value),
            }
        )
    _write_csv(args.out_root / "radial_profiles.csv", profile_rows)

    losses = np.asarray([float(row["objective"]) for row in rows])
    best_so_far = np.minimum.accumulate(losses)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    scale = 1e20
    ax0.plot(1e3 * wafer.r_m, np.asarray(baseline["profile"]) / scale,
             lw=2.2, color="#7f8c8d", label="Baseline")
    ax0.plot(1e3 * wafer.r_m, np.asarray(best["profile"]) / scale,
             lw=2.4, color="#0068b5", label="Optimized")
    ax0.axhline(float(best["mean_flux"]) / scale, color="#0068b5", ls=":", lw=1.3)
    ax0.set(xlabel="Radius r [mm]", ylabel=r"Bohm ion flux [$10^{20}$ m$^{-2}$ s$^{-1}$]",
            title=f"Virtual wafer profile (r = 0 to {args.wafer_radius_mm:g} mm)")
    ax0.grid(alpha=0.25)
    ax0.legend(frameon=False)
    ax1.scatter(np.arange(1, len(losses) + 1), 100 * losses, s=8, alpha=0.25,
                color="#8da0b3", label="Trial")
    ax1.plot(np.arange(1, len(losses) + 1), 100 * best_so_far, lw=2.2,
             color="#d95f02", label="Best so far")
    ax1.set(xlabel="Trial", ylabel="Penalized objective [%]",
            title="Optimization history", yscale="log")
    ax1.grid(alpha=0.25, which="both")
    ax1.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.out_root / f"gec_ccp_wafer_bohm_optimization.{suffix}", dpi=240)
    plt.close(fig)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "FFNO",
        "model_run": str(args.run_root),
        "training_seed": engine.checkpoint_meta["effective_seed"],
        "model_selection": "fixed FFNO, interpolation checkpoint from the requested run",
        "geometry": geom,
        "fixed_Td": fixed_td,
        "wafer_radius_mm": args.wafer_radius_mm,
        "wafer_layers": args.wafer_layers,
        "wafer_z_range_mm": wafer.z_range_mm,
        "trials": args.trials,
        "optimizer": "Optuna TPE",
        "optimizer_seed": args.seed,
        "wall_time_s": wall_s,
        "search_space": {"PP0_W": [1.0, 5.0], "PA_Torr": [0.05, 0.20], "gamma": [0.04, 0.10]},
        "constraint": {"minimum_mean_flux_ratio_to_baseline": args.flux_floor_ratio},
        "baseline": {
            "conditions": baseline_cond,
            "max_deviation_pct": 100 * float(baseline["max_deviation"]),
            "area_rms_deviation_pct": 100 * float(baseline["area_rms_deviation"]),
            "area_within_5pct_pct": 100 * float(baseline["area_within_5pct"]),
            "mean_flux_m-2_s-1": float(baseline["mean_flux"]),
        },
        "optimized": {
            "trial": int(best_row["trial"]),
            "conditions": best_cond,
            "max_deviation_pct": 100 * float(best["max_deviation"]),
            "area_rms_deviation_pct": 100 * float(best["area_rms_deviation"]),
            "area_within_5pct_pct": 100 * float(best["area_within_5pct"]),
            "mean_flux_m-2_s-1": float(best["mean_flux"]),
            "mean_flux_ratio_to_baseline": float(best["mean_flux"]) / float(baseline["mean_flux"]),
        },
        "interpretation_limit": "Surrogate result for a virtual wafer on the driven electrode; COMSOL confirmation is required.",
    }
    (args.out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
