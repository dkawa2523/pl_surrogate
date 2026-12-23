"""Robust GEC-CCP virtual-wafer Bohm-flux optimization across existing structures."""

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
OUT_ROOT = Path("runs/gec_ccp_ffno_wafer_bohm_optimization_v2")
STRUCTURES = {
    "base4": (0.03, "case_td003_pp0_3_gamma_004__steady"),
    "base3": (0.16, "case_td016_pp0_3_gamma_004__steady"),
    "base2": (0.30, "case_td030_pp0_3_gamma_004__steady"),
}


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def smooth_reflect(values: np.ndarray, sigma_points: float) -> np.ndarray:
    radius = max(1, int(np.ceil(3.0 * sigma_points)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_points) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, radius, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def weighted_percentile(values: np.ndarray, weights: np.ndarray, percentile: float) -> float:
    order = np.argsort(values)
    return float(values[order][np.searchsorted(np.cumsum(weights[order]), percentile / 100.0)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--trials-per-structure", type=int, default=300)
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument("--wafer-radius-mm", type=float, default=50.0)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--smooth-sigma-mm", type=float, default=2.0)
    parser.add_argument("--cpu-threads", type=int, default=min(os.cpu_count() or 1, 20))
    args = parser.parse_args()

    if not np.isfinite(args.smooth_sigma_mm) or args.smooth_sigma_mm <= 0:
        raise ValueError("smoothing scale must be finite and positive")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(max(1, args.cpu_threads))
    torch.set_num_interop_threads(1)
    args.out_root.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.run_root)
    engine = load_interpolation_predictor(args.run_root, "ffno")
    rows: list[dict[str, object]] = []
    winners = {}
    baselines: dict[str, dict[str, object]] = {}
    started = time.perf_counter()

    for structure_index, (structure, (td, case_id)) in enumerate(STRUCTURES.items()):
        case = cases[case_id]
        geom, axis = case_inputs(case)
        wafer = VirtualWafer(engine.geometry(geom, axis=axis), args.wafer_radius_mm, args.wafer_layers)
        weights = wafer.weights
        sigma_points = args.smooth_sigma_mm / wafer.spacing_mm

        def evaluate(cond: dict[str, float]) -> dict[str, object]:
            result = engine.predict(cond=cond, geom=geom, axis=axis)
            raw, mean_flux = wafer.flux(result.fields_phys)
            smooth = smooth_reflect(raw, sigma_points)
            smooth_mean = float(np.sum(weights * smooth))
            raw_rel = raw / mean_flux - 1
            rel = smooth / smooth_mean - 1
            return {
                "raw": raw,
                "smooth": smooth,
                "mean_flux": mean_flux,
                "rms": float(np.sqrt(np.sum(weights * rel**2))),
                "p95": weighted_percentile(np.abs(rel), weights, 95),
                "within2": float(weights[np.abs(rel) <= 0.02].sum()),
                "raw_max": float(np.max(np.abs(raw_rel))),
            }

        baseline_cond = {"PP0": 3.0, "PA": 0.10, "gamma": 0.04, "Td": td}
        baseline = evaluate(baseline_cond)
        baselines[structure] = {"conditions": baseline_cond, **baseline}

        def objective(trial: optuna.Trial) -> float:
            cond = {
                "PP0": trial.suggest_float("PP0", 1.0, 5.0),
                "PA": trial.suggest_float("PA", 0.05, 0.20),
                "gamma": trial.suggest_float("gamma", 0.04, 0.10),
                "Td": td,
            }
            m = evaluate(cond)
            deficit = max(0.0, float(baseline["mean_flux"]) / float(m["mean_flux"]) - 1.0)
            value = float(m["rms"]) + 100.0 * deficit**2
            rows.append({
                "structure": structure,
                "Td": td,
                "trial": trial.number + 1,
                "PP0_W": cond["PP0"],
                "PA_Torr": cond["PA"],
                "gamma": cond["gamma"],
                "smoothed_area_rms_pct": 100 * float(m["rms"]),
                "smoothed_p95_deviation_pct": 100 * float(m["p95"]),
                "smoothed_area_within_2pct_pct": 100 * float(m["within2"]),
                "raw_max_deviation_pct": 100 * float(m["raw_max"]),
                "mean_flux_m-2_s-1": float(m["mean_flux"]),
                "flux_ratio_to_structure_baseline": float(m["mean_flux"]) / float(baseline["mean_flux"]),
                "feasible": float(m["mean_flux"]) >= float(baseline["mean_flux"]),
                "objective": value,
                "elapsed_s": time.perf_counter() - started,
            })
            if rows[-1]["feasible"] and (structure not in winners or m["rms"] < winners[structure]["rms"]):
                winners[structure] = {**m, "row": rows[-1], "cond": cond, "r_m": wafer.r_m}
            return value

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(
                seed=args.seed + structure_index, n_startup_trials=25, multivariate=True
            ),
        )
        study.enqueue_trial({"PP0": 3.0, "PA": 0.10, "gamma": 0.04})
        study.optimize(objective, n_trials=args.trials_per_structure)

        if structure not in winners:
            raise ValueError(f"{structure}: no trial reached the minimum mean Bohm flux")

    best_structure = min(winners, key=lambda name: winners[name]["rms"])
    best = winners[best_structure]
    best_row, best_cond, radii = best["row"], best["cond"], best["r_m"]
    best_td = best_cond["Td"]
    selected_rows = [r for r in rows if r["structure"] == best_structure]
    baseline_selected = baselines[best_structure]
    base_raw, base_smooth = baseline_selected["raw"], baseline_selected["smooth"]
    best_raw, best_smooth = best["raw"], best["smooth"]
    profile_rows = [
        {
            "r_mm": float(1000 * r),
            "baseline_raw_flux": float(a),
            "baseline_smoothed_flux": float(b),
            "optimized_raw_flux": float(c),
            "optimized_smoothed_flux": float(d),
        }
        for r, a, b, c, d in zip(
            radii, base_raw, base_smooth, best_raw, best_smooth, strict=True
        )
    ]
    write_csv(args.out_root / "trials.csv", rows)
    write_csv(args.out_root / "selected_radial_profiles.csv", profile_rows)

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5))
    scale = 1e18
    axes[0].plot(1e3 * radii, base_raw / scale, color="#9aa1a6", alpha=.45, label="Baseline raw")
    axes[0].plot(1e3 * radii, best_raw / scale, color="#79a9d1", alpha=.45, label="Optimized raw")
    axes[0].plot(1e3 * radii, base_smooth / scale, color="#555555", lw=2.2, label="Baseline smoothed")
    axes[0].plot(1e3 * radii, best_smooth / scale, color="#0068b5", lw=2.4, label="Optimized smoothed")
    axes[0].set(xlabel="Radius r [mm]", ylabel=r"Bohm flux [$10^{18}$ m$^{-2}$ s$^{-1}$]",
                title=f"Selected structure: {best_structure} (Td={best_td})")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=.25)
    labels = list(STRUCTURES)
    base_rms = [100 * float(baselines[s]["rms"]) for s in labels]
    best_by_structure = [100 * winners[s]["rms"] for s in labels]
    x = np.arange(len(labels))
    axes[1].bar(x - .18, base_rms, .36, color="#999999", label="Baseline")
    axes[1].bar(x + .18, best_by_structure, .36, color="#0068b5", label="Optimized")
    axes[1].set(xticks=x, xticklabels=labels, ylabel="Smoothed area RMS [%]",
                title="Structure comparison")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=.25)
    losses = np.asarray([float(r["objective"]) for r in selected_rows])
    axes[2].scatter(np.arange(1, len(losses) + 1), 100 * losses, s=9, alpha=.25, color="#8da0b3")
    axes[2].plot(np.arange(1, len(losses) + 1), 100 * np.minimum.accumulate(losses),
                 color="#d95f02", lw=2.2)
    axes[2].set(xlabel="Trial", ylabel="Penalized objective [%]", title="Selected search history", yscale="log")
    axes[2].grid(alpha=.25, which="both")
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.out_root / f"gec_ccp_wafer_bohm_optimization_v2.{suffix}", dpi=240)
    plt.close(fig)

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": "FFNO",
        "model_run": str(args.run_root),
        "training_seed": engine.checkpoint_meta["effective_seed"],
        "objective": "area-weighted RMS deviation of Gaussian-smoothed Bohm-flux profile",
        "smoothing_sigma_mm": args.smooth_sigma_mm,
        "constraint": "mean raw Bohm flux >= structure-specific baseline",
        "trials_per_structure": args.trials_per_structure,
        "total_trials": len(rows),
        "wall_time_s": time.perf_counter() - started,
        "structures": {
            s: {
                "Td": STRUCTURES[s][0],
                "baseline_smoothed_area_rms_pct": 100 * float(baselines[s]["rms"]),
                "best_feasible_smoothed_area_rms_pct": 100 * winners[s]["rms"],
            }
            for s in STRUCTURES
        },
        "selected": {
            "structure": best_structure,
            "trial": int(best_row["trial"]),
            "conditions": best_cond,
            "baseline_smoothed_area_rms_pct": 100 * float(baseline_selected["rms"]),
            "optimized_smoothed_area_rms_pct": float(best_row["smoothed_area_rms_pct"]),
            "optimized_smoothed_p95_deviation_pct": float(best_row["smoothed_p95_deviation_pct"]),
            "optimized_area_within_2pct_pct": float(best_row["smoothed_area_within_2pct_pct"]),
            "optimized_raw_max_deviation_pct": float(best_row["raw_max_deviation_pct"]),
            "mean_flux_ratio_to_structure_baseline": float(best_row["flux_ratio_to_structure_baseline"]),
        },
        "interpretation_limit": "Surrogate optimization; COMSOL confirmation is required.",
    }
    (args.out_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
