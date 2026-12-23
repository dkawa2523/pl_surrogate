"""Tune physical GEC-CCP inputs to one radial electron-density sensor profile.

The benchmark is deliberately small: one held-out COMSOL case, one synthetic
sensor profile, and three CPU optimizers.  PP0, PA, and gamma are searched
directly in physical units.  The loss is the relative L2 error in linear
electron-density space; no logarithm, learned correction coefficient, or
candidate-dependent scale is used.
"""

from __future__ import annotations

import sys

import os

# These must be set before importing torch or checkpoint modules.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.gec_ccp.assimilation import (
    LinearNeProfileAssimilation,
    LinearNeProfileObservation,
    case_inputs,
    load_cases,
    load_interpolation_predictor,
    sample_profile,
)

import run_gec_ccp_ne_profile_assimilation as common


DEFAULT_RUN_ROOT = Path("runs/rebuild_20261221/production/gec_selection/seed_413/n78/fno")
DEFAULT_CASE_ID = "case_td003_pp0_5_gamma_007__steady"
DEFAULT_OUT_ROOT = Path("runs/gec_ccp_sensor_input_optimization_cpu")
METHODS = ("cmaes", "tpe", "random")
COLORS = {"cmaes": "#0072B2", "tpe": "#D55E00", "random": "#009E73"}
SEARCH_SPACE = {"PP0": (1.0, 5.0), "PA": (0.05, 0.20), "gamma": (0.04, 0.10)}


def _condition_error(best: dict[str, float], truth: dict[str, float]) -> float:
    scales = {key: SEARCH_SPACE[key][1] - SEARCH_SPACE[key][0] for key in SEARCH_SPACE}
    return float(
        np.sqrt(np.mean([((float(best[key]) - float(truth[key])) / scales[key]) ** 2 for key in SEARCH_SPACE]))
    )


def _full_field_rel_l2(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    pred_arr = np.squeeze(np.asarray(pred, dtype=np.float64))
    truth_arr = np.squeeze(np.asarray(truth, dtype=np.float64))
    active = np.asarray(mask, dtype=np.float64) > 0.5
    return float(np.linalg.norm((pred_arr - truth_arr)[active]) / np.linalg.norm(truth_arr[active]))


def _plot_loss_history(out_root: Path, trial_rows: list[dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for method in METHODS:
        rows = [row for row in trial_rows if row["method"] == method]
        xs = [int(row["trial"]) for row in rows]
        raw = 100.0 * np.asarray([float(row["loss"]) for row in rows])
        best = 100.0 * np.asarray([float(row["best_loss"]) for row in rows])
        ax.plot(xs, raw, color=COLORS[method], alpha=0.18, linewidth=0.8)
        ax.plot(xs, best, color=COLORS[method], linewidth=2.0, label=method)
    ax.set_xlabel("CPU FNO evaluations")
    ax.set_ylabel("sensor profile relative L2 [%] (log scale)")
    ax.set_yscale("log")
    ax.grid(which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_root / "loss_history.png", dpi=180)
    plt.close(fig)


def _plot_condition_history(
    out_root: Path,
    trial_rows: list[dict[str, Any]],
    truth_cond: dict[str, float],
) -> None:
    labels = {"PP0": "PP0 [W]", "PA": "PA [Torr]", "gamma": r"$\gamma$"}
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.2), sharex=True)
    for ax, key in zip(axes, ("PP0", "PA", "gamma"), strict=True):
        for method in METHODS:
            rows = [row for row in trial_rows if row["method"] == method]
            ax.scatter(
                [int(row["trial"]) for row in rows],
                [float(row[f"best_{key}"]) for row in rows],
                s=11,
                alpha=0.55,
                color=COLORS[method],
                label=method,
            )
        ax.axhline(float(truth_cond[key]), color="black", linestyle="--", linewidth=1.2, label="truth")
        ax.set_ylabel(labels[key])
        ax.grid(alpha=0.22)
    handles, labels_out = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels_out, ncol=4, fontsize=8)
    axes[-1].set_xlabel("trial")
    fig.tight_layout()
    fig.savefig(out_root / "condition_history.png", dpi=180)
    plt.close(fig)


def _plot_search_space(
    out_root: Path,
    trial_rows: list[dict[str, Any]],
    summary_rows: list[dict[str, Any]],
    truth_cond: dict[str, float],
) -> None:
    pairs = (("PP0", "PA"), ("PP0", "gamma"), ("PA", "gamma"))
    labels = {"PP0": "PP0 [W]", "PA": "PA [Torr]", "gamma": r"$\gamma$"}
    losses = np.asarray([100.0 * float(row["loss"]) for row in trial_rows], dtype=np.float64)
    vmax = float(np.quantile(losses, 0.90))
    vmin = float(np.min(losses))
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 3.8))
    image = None
    for ax, (xkey, ykey) in zip(axes, pairs, strict=True):
        for method in METHODS:
            rows = [row for row in trial_rows if row["method"] == method]
            image = ax.scatter(
                [float(row[xkey]) for row in rows],
                [float(row[ykey]) for row in rows],
                c=[100.0 * float(row["loss"]) for row in rows],
                cmap="viridis_r",
                vmin=vmin,
                vmax=vmax,
                s=16,
                alpha=0.55,
            )
        ax.scatter(
            [float(truth_cond[xkey])],
            [float(truth_cond[ykey])],
            marker="*",
            s=115,
            facecolor="white",
            edgecolor="black",
            linewidth=1.0,
            label="truth",
        )
        for row in summary_rows:
            ax.scatter(
                [float(row[xkey])],
                [float(row[ykey])],
                marker="X",
                s=55,
                color=COLORS[str(row["method"])],
                edgecolor="black",
                linewidth=0.5,
            )
        ax.set_xlabel(labels[xkey])
        ax.set_ylabel(labels[ykey])
        ax.grid(alpha=0.2)
    if image is not None:
        fig.colorbar(image, ax=axes, label="sensor profile relative L2 [%]", shrink=0.86)
    fig.subplots_adjust(left=0.07, right=0.94, bottom=0.15, top=0.95, wspace=0.32)
    fig.savefig(out_root / "search_space.png", dpi=180)
    plt.close(fig)


def _plot_best_conditions(
    out_root: Path,
    summary_rows: list[dict[str, Any]],
    truth_cond: dict[str, float],
    initial: dict[str, float],
) -> None:
    labels = {"PP0": "PP0 [W]", "PA": "PA [Torr]", "gamma": r"$\gamma$"}
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5))
    names = ("initial",) + METHODS
    xs = np.arange(len(names))
    for ax, key in zip(axes, ("PP0", "PA", "gamma"), strict=True):
        by_method = {str(row["method"]): float(row[key]) for row in summary_rows}
        values = [float(initial[key])] + [by_method[method] for method in METHODS]
        colors = ["#AAAAAA"] + [COLORS[method] for method in METHODS]
        ax.bar(xs, values, color=colors, alpha=0.85)
        ax.axhline(float(truth_cond[key]), color="black", linestyle="--", linewidth=1.2, label="truth")
        ax.set_xticks(xs, names, rotation=18)
        ax.set_ylabel(labels[key])
        ax.grid(axis="y", alpha=0.22)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_root / "best_conditions.png", dpi=180)
    plt.close(fig)


def _plot_profiles(
    out_root: Path,
    r_m: np.ndarray,
    truth: np.ndarray,
    observed: np.ndarray,
    initial: np.ndarray,
    best_profiles: dict[str, np.ndarray],
) -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.4))
    ax.plot(1000.0 * r_m, truth, color="black", linewidth=2.2, label="COMSOL truth")
    ax.scatter(1000.0 * r_m, observed, s=24, color="#666666", label="sensor")
    ax.plot(1000.0 * r_m, initial, color="#999999", linestyle="--", linewidth=1.4, label="initial FNO")
    for method in METHODS:
        ax.plot(1000.0 * r_m, best_profiles[method], color=COLORS[method], linewidth=1.7, label=method)
    ax.set_xlabel("r [mm]")
    ax.set_ylabel(r"period-averaged $n_e$ [m$^{-3}$]")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_root / "best_profiles.png", dpi=180)
    plt.close(fig)


def _plot_best_field(
    out_root: Path,
    geom_ctx: Any,
    truth_field: np.ndarray,
    initial_field: np.ndarray,
    pred_field: np.ndarray,
    method: str,
    sensor_z_m: float,
) -> None:
    truth = np.squeeze(np.asarray(truth_field, dtype=np.float64))
    initial = np.squeeze(np.asarray(initial_field, dtype=np.float64))
    pred = np.squeeze(np.asarray(pred_field, dtype=np.float64))
    mask = np.asarray(geom_ctx.mask_plasma, dtype=np.float64) > 0.5
    coords = np.asarray(geom_ctx.coord_grid, dtype=np.float64)
    r_mm = 1000.0 * coords[0]
    z_mm = 1000.0 * coords[1]
    extent = [float(np.min(r_mm)), float(np.max(r_mm)), float(np.min(z_mm)), float(np.max(z_mm))]
    scale = 1.0e15
    vmax = float(max(np.max(truth[mask]), np.max(initial[mask]), np.max(pred[mask])) / scale)
    denom = max(float(np.max(np.abs(truth[mask]))), 1.0e-30)
    initial_err = (initial - truth) / denom * 100.0
    pred_err = (pred - truth) / denom * 100.0
    err_lim = float(max(np.quantile(np.abs(initial_err[mask]), 0.99), np.quantile(np.abs(pred_err[mask]), 0.99)))
    initial_full_rel = _full_field_rel_l2(initial, truth, mask)
    optimized_full_rel = _full_field_rel_l2(pred, truth, mask)
    fields = (
        (np.where(mask, truth / scale, np.nan), "COMSOL truth", "viridis", 0.0, vmax),
        (
            np.where(mask, initial / scale, np.nan),
            f"initial FNO (full-field L2={100.0 * initial_full_rel:.2f}%)",
            "viridis",
            0.0,
            vmax,
        ),
        (
            np.where(mask, pred / scale, np.nan),
            f"best FNO {method} (full-field L2={100.0 * optimized_full_rel:.2f}%)",
            "viridis",
            0.0,
            vmax,
        ),
        (np.where(mask, initial_err, np.nan), "initial signed error [%]", "coolwarm", -err_lim, err_lim),
        (np.where(mask, pred_err, np.nan), "optimized signed error [%]", "coolwarm", -err_lim, err_lim),
        (
            np.where(mask, np.abs(initial_err) - np.abs(pred_err), np.nan),
            "absolute-error reduction [%p]",
            "PiYG",
            -err_lim,
            err_lim,
        ),
    )
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 7.2), constrained_layout=True)
    for ax, (field, title, cmap, vmin, local_vmax) in zip(axes.ravel(), fields, strict=True):
        im = ax.imshow(field, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=vmin, vmax=local_vmax)
        ax.set_title(title)
        ax.set_xlabel("r [mm]")
        ax.set_ylabel("z [mm]")
        ax.axhline(1000.0 * float(sensor_z_m), color="white", linestyle=":", linewidth=1.0, alpha=0.85)
        fig.colorbar(im, ax=ax, shrink=0.84)
    for ax in axes[0]:
        ax.text(0.02, 0.98, r"$n_e$ [$10^{15}$ m$^{-3}$]", transform=ax.transAxes, va="top")
    fig.savefig(out_root / "best_ne_field.png", dpi=180)
    plt.close(fig)


def _write_index(
    out_root: Path,
    *,
    case_id: str,
    z_mm: float,
    trials: int,
    truth_cond: dict[str, float],
    initial: dict[str, float],
    summary_rows: list[dict[str, Any]],
    initial_metrics: dict[str, float],
    truth_input_metrics: dict[str, float],
    point_noise_rel: float,
    calibration_noise_rel: float,
    realized_sensor_noise_rel: float,
    total_wall_s: float,
) -> None:
    lines = [
        "# GEC-CCP sensor-based physical-input optimization (CPU FNO)",
        "",
        "- 単一のheld-out COMSOLケースから電子密度センサーprofileを生成しました。",
        "- PP0・PA・gammaを物理単位のまま直接探索し、人工的な補正係数は使用していません。",
        "- lossは線形電子密度profileのrelative L2で、対数変換は使用していません。",
        "- loss_history.pngのみ、収束過程を見やすくするため縦軸を対数表示しています。",
        "- FNOはCUDAを不可視化してCPUのみで実行しました。",
        f"- synthetic point noise: {100.0 * point_noise_rel:.3g}% (fixed for every trial)",
        f"- synthetic calibration noise: {100.0 * calibration_noise_rel:.3g}%",
        f"- realized sensor-profile noise: {100.0 * realized_sensor_noise_rel:.4f}%",
        f"- case: `{case_id}`",
        f"- sensor height: z={z_mm:.3g} mm",
        f"- truth: PP0={truth_cond['PP0']:.4g} W, PA={truth_cond['PA']:.4g} Torr, gamma={truth_cond['gamma']:.4g}",
        f"- common initial point: PP0={initial['PP0']:.4g} W, PA={initial['PA']:.4g} Torr, gamma={initial['gamma']:.4g}",
        f"- budget: {trials} CPU FNO evaluations per optimizer",
        f"- initial sensor-profile loss: {100.0 * initial_metrics['sensor_loss']:.4f}%",
        f"- initial full-field truth error: {100.0 * initial_metrics['fullfield_truth_rel_l2']:.4f}%",
        f"- true-input FNO sensor-profile loss: {100.0 * truth_input_metrics['sensor_loss']:.4f}%",
        f"- true-input FNO full-field truth error: {100.0 * truth_input_metrics['fullfield_truth_rel_l2']:.4f}%",
        "",
        "## Best conditions",
        "",
        "| method | loss [%] | PP0 [W] | PA [Torr] | gamma | profile truth [%] | full-field truth [%] | time [s] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| `{row['method']}` | {100.0 * float(row['loss']):.4f} | {float(row['PP0']):.6g} | "
            f"{float(row['PA']):.6g} | {float(row['gamma']):.6g} | "
            f"{100.0 * float(row['profile_truth_rel_l2']):.4f} | "
            f"{100.0 * float(row['fullfield_truth_rel_l2']):.4f} | {float(row['wall_s']):.2f} |"
        )
    lines.extend(
        [
            "",
            f"Total wall time: {total_wall_s:.2f} s",
            "",
            "## Graphs",
            "",
            "- [loss_history.png](loss_history.png)",
            "- [condition_history.png](condition_history.png)",
            "- [search_space.png](search_space.png)",
            "- [best_conditions.png](best_conditions.png)",
            "- [best_profiles.png](best_profiles.png)",
            "- [best_ne_field.png](best_ne_field.png)",
            "",
            "## Tables",
            "",
            "- [summary.csv](summary.csv)",
            "- [trials.csv](trials.csv)",
            "- [observations.csv](observations.csv)",
            "- [run_metadata.json](run_metadata.json)",
        ]
    )
    (out_root / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--case-id", default=DEFAULT_CASE_ID)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--z-mm", type=float, default=12.7)
    parser.add_argument("--r-max-mm", type=float, default=90.0)
    parser.add_argument("--r-step-mm", type=float, default=5.0)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--optimizer-seed", type=int, default=20260715)
    parser.add_argument("--noise-seed", type=int, default=20260715)
    parser.add_argument("--point-noise-rel", type=float, default=0.0)
    parser.add_argument("--calibration-noise-rel", type=float, default=0.0)
    parser.add_argument("--cpu-threads", type=int, default=min(os.cpu_count() or 1, 20))
    args = parser.parse_args()
    if args.trials < 2:
        raise ValueError("--trials must be >= 2")
    if args.r_step_mm <= 0.0 or args.r_max_mm <= 0.0:
        raise ValueError("radial sampling limits must be positive")

    started_total = time.perf_counter()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    torch.set_num_threads(max(1, int(args.cpu_threads)))
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("CPU-only run requested but CUDA remains visible")

    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.run_root)
    if args.case_id not in cases:
        raise KeyError(f"case not found: {args.case_id}")
    split = common._read_json(args.run_root / "preprocessing" / "split" / "split_interp_v1.json")
    if args.case_id not in set(split.get("test", [])):
        raise ValueError(f"pseudo-sensor case must be held-out interp test; got={args.case_id!r}")

    load_started = time.perf_counter()
    engine = load_interpolation_predictor(args.run_root, "fno")
    load_s = time.perf_counter() - load_started
    case = cases[args.case_id]
    truth_cond = {str(key): float(value) for key, value in dict(case["cond"]).items()}
    geom, axis = case_inputs(case)
    geom_ctx = engine.geometry(geom, axis=axis)
    z_m = 1.0e-3 * float(args.z_mm)
    r_m = 1.0e-3 * np.arange(0.0, args.r_max_mm + 0.5 * args.r_step_mm, args.r_step_mm)
    truth_profile = sample_profile(engine, case["y"]["ne"], geom_ctx, z_m, r_m)

    rng = np.random.default_rng(int(args.noise_seed))
    calibration_draw = float(rng.normal(0.0, args.calibration_noise_rel))
    point_draw = rng.normal(0.0, args.point_noise_rel, size=truth_profile.shape)
    observed = truth_profile * (1.0 + calibration_draw + point_draw)
    if np.any(observed <= 0.0):
        raise ValueError("synthetic sensor noise produced non-positive electron density")

    density_scale = float(np.sqrt(np.mean(observed * observed)))
    observation = LinearNeProfileObservation(
        r_m=r_m,
        z_m=z_m,
        ne_obs=observed,
        density_scale=density_scale,
        covariance_scaled=np.eye(r_m.size, dtype=np.float64),
        case_id=args.case_id,
    )
    assimilation = LinearNeProfileAssimilation(
        engine,
        observation=observation,
        fixed_cond={"Td": truth_cond["Td"]},
        setpoints={},
        nuisance_rel_sigma={},
    )
    initial = {
        "PP0": 0.5 * sum(SEARCH_SPACE["PP0"]),
        "PA": 0.5 * sum(SEARCH_SPACE["PA"]),
        "gamma": 0.5 * sum(SEARCH_SPACE["gamma"]),
    }
    initial_result = assimilation.predict(cond=initial, geom=geom, axis=axis)
    initial_profile = sample_profile(engine, initial_result.fields_phys["ne"], geom_ctx, z_m, r_m)
    initial_metrics = {
        "sensor_loss": float(np.linalg.norm(initial_profile - observed) / np.linalg.norm(observed)),
        "profile_truth_rel_l2": float(
            np.linalg.norm(initial_profile - truth_profile) / np.linalg.norm(truth_profile)
        ),
        "fullfield_truth_rel_l2": _full_field_rel_l2(
            initial_result.fields_phys["ne"], case["y"]["ne"], geom_ctx.mask_plasma
        ),
    }
    truth_search_cond = {key: truth_cond[key] for key in SEARCH_SPACE}
    truth_input_result = assimilation.predict(
        cond=truth_search_cond,
        geom=geom,
        axis=axis,
        save_outputs=False,
    )
    truth_input_profile = sample_profile(engine, truth_input_result.fields_phys["ne"], geom_ctx, z_m, r_m)
    truth_input_metrics = {
        "sensor_loss": float(np.linalg.norm(truth_input_profile - observed) / np.linalg.norm(observed)),
        "profile_truth_rel_l2": float(
            np.linalg.norm(truth_input_profile - truth_profile) / np.linalg.norm(truth_profile)
        ),
        "fullfield_truth_rel_l2": _full_field_rel_l2(
            truth_input_result.fields_phys["ne"], case["y"]["ne"], geom_ctx.mask_plasma
        ),
    }
    realized_sensor_noise_rel = float(
        np.linalg.norm(observed - truth_profile) / np.linalg.norm(truth_profile)
    )

    summary_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    best_profiles: dict[str, np.ndarray] = {}
    best_fields: dict[str, np.ndarray] = {}
    for method in METHODS:
        started = time.perf_counter()
        result = assimilation.optimize(
            method, space=SEARCH_SPACE, initial=initial, geom=geom, axis=axis,
            n_trials=args.trials, seed=args.optimizer_seed,
        )
        wall_s = time.perf_counter() - started
        best_cond = {str(key): float(value) for key, value in result.best_cond.items()}
        best_result = assimilation.predict(cond=best_cond, geom=geom, axis=axis)
        best_profile = sample_profile(engine, best_result.fields_phys["ne"], geom_ctx, z_m, r_m)
        best_field = np.asarray(best_result.fields_phys["ne"], dtype=np.float64)
        best_profiles[method] = best_profile
        best_fields[method] = best_field
        row = {
            "method": method,
            "effective_sampler": str(result.backend_cfg.get("effective_sampler", method)),
            "loss": float(result.objective_value),
            "PP0": best_cond["PP0"],
            "PA": best_cond["PA"],
            "gamma": best_cond["gamma"],
            "PP0_abs_error": abs(best_cond["PP0"] - truth_cond["PP0"]),
            "PA_abs_error": abs(best_cond["PA"] - truth_cond["PA"]),
            "gamma_abs_error": abs(best_cond["gamma"] - truth_cond["gamma"]),
            "condition_normalized_rmse": _condition_error(best_cond, truth_cond),
            "profile_sensor_rel_l2": float(np.linalg.norm(best_profile - observed) / np.linalg.norm(observed)),
            "profile_truth_rel_l2": float(np.linalg.norm(best_profile - truth_profile) / np.linalg.norm(truth_profile)),
            "fullfield_truth_rel_l2": _full_field_rel_l2(
                best_field, case["y"]["ne"], geom_ctx.mask_plasma
            ),
            "wall_s": wall_s,
            "n_trials": len(result.trials),
            "invalid_trials": int(result.invalid_trial_count),
        }
        summary_rows.append(row)
        losses = [float(trial["objective_value"]) for trial in result.trials]
        best_losses = np.minimum.accumulate(losses)
        incumbent_loss = float("inf")
        incumbent = dict(initial)
        for index, (trial, best_loss) in enumerate(zip(result.trials, best_losses, strict=True), start=1):
            cond = dict(trial.get("cond", {}) or {})
            if float(trial["objective_value"]) < incumbent_loss:
                incumbent_loss = float(trial["objective_value"])
                incumbent = {key: float(cond[key]) for key in SEARCH_SPACE}
            trial_rows.append(
                {
                    "method": method,
                    "trial": index,
                    "PP0": float(cond["PP0"]),
                    "PA": float(cond["PA"]),
                    "gamma": float(cond["gamma"]),
                    "best_PP0": incumbent["PP0"],
                    "best_PA": incumbent["PA"],
                    "best_gamma": incumbent["gamma"],
                    "loss": float(trial["objective_value"]),
                    "best_loss": float(best_loss),
                    "feasible": bool(trial.get("feasible", False)),
                }
            )

    best_method = min(summary_rows, key=lambda row: float(row["loss"]))["method"]
    observations = [
        {
            "r_m": float(radius),
            "truth_ne": float(truth_value),
            "sensor_ne": float(sensor_value),
            "point_noise_draw": float(noise_value),
            "calibration_noise_draw": calibration_draw,
        }
        for radius, truth_value, sensor_value, noise_value in zip(
            r_m, truth_profile, observed, point_draw, strict=True
        )
    ]
    common._write_csv(out_root / "summary.csv", summary_rows)
    common._write_csv(out_root / "trials.csv", trial_rows)
    common._write_csv(out_root / "observations.csv", observations)
    _plot_loss_history(out_root, trial_rows)
    _plot_condition_history(out_root, trial_rows, truth_cond)
    _plot_search_space(out_root, trial_rows, summary_rows, truth_cond)
    _plot_best_conditions(out_root, summary_rows, truth_cond, initial)
    _plot_profiles(out_root, r_m, truth_profile, observed, initial_profile, best_profiles)
    _plot_best_field(
        out_root,
        geom_ctx,
        case["y"]["ne"],
        initial_result.fields_phys["ne"],
        best_fields[str(best_method)],
        str(best_method),
        z_m,
    )

    total_wall_s = time.perf_counter() - started_total

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "objective": "linear ne sensor-profile relative L2; fixed observation denominator; no log",
        "device": str(engine.model.device),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_threads": int(torch.get_num_threads()),
        "engine_load_s": load_s,
        "total_wall_s": total_wall_s,
        "run_root": str(args.run_root),
        "weights_sha256": engine.result_metadata["weights_sha256"],
        "checkpoint": str(
            args.run_root / "models" / "fno" / "eval_protocol" / "interp" / "checkpoints"
        ),
        "case_id": args.case_id,
        "case_is_interp_test": True,
        "truth_cond": truth_cond,
        "fixed_cond": {"Td": truth_cond["Td"]},
        "search_space": {key: list(bounds) for key, bounds in SEARCH_SPACE.items()},
        "initial_cond": initial,
        "initial_metrics": initial_metrics,
        "truth_input_metrics": truth_input_metrics,
        "realized_sensor_noise_rel": realized_sensor_noise_rel,
        "z_m": z_m,
        "r_m": r_m.tolist(),
        "trials_per_method": int(args.trials),
        "optimizer_seed": int(args.optimizer_seed),
        "noise_seed": int(args.noise_seed),
        "point_noise_rel": float(args.point_noise_rel),
        "calibration_noise_rel": float(args.calibration_noise_rel),
        "calibration_noise_draw": calibration_draw,
        "best_method_by_sensor_loss": str(best_method),
    }
    common._write_json(out_root / "run_metadata.json", metadata)
    _write_index(
        out_root,
        case_id=args.case_id,
        z_mm=float(args.z_mm),
        trials=int(args.trials),
        truth_cond=truth_cond,
        initial=initial,
        summary_rows=summary_rows,
        initial_metrics=initial_metrics,
        truth_input_metrics=truth_input_metrics,
        point_noise_rel=float(args.point_noise_rel),
        calibration_noise_rel=float(args.calibration_noise_rel),
        realized_sensor_noise_rel=realized_sensor_noise_rel,
        total_wall_s=total_wall_s,
    )
    print(out_root / "index.md")


if __name__ == "__main__":
    main()
