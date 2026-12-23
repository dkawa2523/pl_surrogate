"""CPU-only GEC-CCP electron-density profile assimilation benchmark.

The objective uses physical, linear electron-density residuals. Electron
density is never log-transformed. CMA-ES, TPE, and uniform random search use
the same held-out COMSOL observation, search bounds, initial point, and call
budget.
"""

from __future__ import annotations

import sys

import os

# These must be set before torch or any model module is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import csv
import json
import time
from collections import defaultdict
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
    build_linear_profile_covariance,
    case_inputs,
    load_cases,
    load_interpolation_predictor,
    sample_profile,
)
from plasma_surrogate.infer import Predictor


DEFAULT_RUN_ROOT = Path("runs/rebuild_20261221/production/gec_selection/seed_412/n78/fno")
DEFAULT_CASE_ID = "case_td003_pp0_3_gamma_004__steady"
DEFAULT_OUT_ROOT = Path("runs/gec_ccp_ne_profile_assimilation_linear_cpu")
METHODS = ("cmaes", "tpe", "random")
COLORS = {"cmaes": "#0072B2", "tpe": "#D55E00", "random": "#009E73"}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return dict(json.load(f))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _validation_surrogate_sigma(
    engine: Predictor,
    cases: dict[str, dict[str, Any]],
    val_ids: list[str],
    *,
    geom_id: str,
    z_m: float,
    r_m: np.ndarray,
) -> tuple[np.ndarray, list[dict[str, Any]], list[str]]:
    selected = [case_id for case_id in val_ids if str(cases[case_id].get("geom_id", "")) == geom_id]
    if len(selected) < 2:
        selected = list(val_ids)
    if not selected:
        raise ValueError("A nonempty validation split is required to estimate profile uncertainty")
    residual_rows: list[np.ndarray] = []
    output_rows: list[dict[str, Any]] = []
    for case_id in selected:
        case = cases[case_id]
        geom, axis = case_inputs(case)
        result = engine.predict(case["cond"], geom=geom, axis=axis)
        geom_ctx = engine.geometry(geom, axis=axis)
        truth = sample_profile(engine, case["y"]["ne"], geom_ctx, z_m, r_m)
        pred = sample_profile(engine, result.fields_phys["ne"], geom_ctx, z_m, r_m)
        truth_scale = float(np.sqrt(np.mean(truth * truth)))
        if not np.isfinite(truth_scale) or truth_scale <= 0:
            raise ValueError(f"Invalid validation density scale for {case_id}")
        residual_scaled = (pred - truth) / truth_scale
        residual_rows.append(residual_scaled)
        for radius, residual in zip(r_m, residual_scaled, strict=True):
            output_rows.append(
                {"case_id": case_id, "r_m": float(radius), "residual_scaled_by_truth_rms": float(residual)}
            )
    sigma = np.sqrt(np.mean(np.asarray(residual_rows, dtype=np.float64) ** 2, axis=0))
    return sigma, output_rows, selected


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["method"])].append(row)
    out: list[dict[str, Any]] = []
    for method in METHODS:
        items = grouped[method]
        gamma_error = np.asarray([float(row["gamma_abs_error"]) for row in items])
        out.append(
            {
                "method": method,
                "n_runs": len(items),
                "median_objective": float(np.median([float(row["objective_value"]) for row in items])),
                "median_gamma_hat": float(np.median([float(row["gamma_hat"]) for row in items])),
                "median_gamma_abs_error": float(np.median(gamma_error)),
                "gamma_success_rate_error_le_0p01": float(np.mean(gamma_error <= 0.01)),
                "median_pp0_rel_error": float(np.median([float(row["pp0_rel_error"]) for row in items])),
                "median_pa_rel_error": float(np.median([float(row["pa_rel_error"]) for row in items])),
                "median_profile_truth_rel_l2": float(
                    np.median([float(row["profile_truth_rel_l2"]) for row in items])
                ),
                "median_fullfield_truth_rel_l2": float(
                    np.median([float(row["fullfield_truth_rel_l2"]) for row in items])
                ),
                "gamma_boundary_rate": float(np.mean([bool(row["gamma_at_boundary"]) for row in items])),
                "median_wall_s": float(np.median([float(row["wall_s"]) for row in items])),
            }
        )
    return out


def _plot_results(
    out_root: Path,
    summary_rows: list[dict[str, Any]],
    convergence_rows: list[dict[str, Any]],
    representative: dict[str, dict[str, np.ndarray]],
    scan_rows: list[dict[str, Any]],
    truth_gamma: float,
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for method in METHODS:
        by_trial: dict[int, list[float]] = defaultdict(list)
        for row in convergence_rows:
            if row["method"] == method:
                by_trial[int(row["trial"])].append(float(row["best_objective"]))
        xs = sorted(by_trial)
        ys = [float(np.median(by_trial[x])) for x in xs]
        ax.plot(xs, ys, label=method, color=COLORS[method], linewidth=1.8)
    ax.set_xlabel("CPU FNO evaluations")
    ax.set_ylabel("best linear objective")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_root / "convergence.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    rng = np.random.default_rng(20260715)
    for i, method in enumerate(METHODS):
        vals = [float(row["gamma_hat"]) for row in summary_rows if row["method"] == method]
        x = i + rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(x, vals, s=25, alpha=0.8, color=COLORS[method])
    ax.axhline(truth_gamma, color="black", linestyle="--", linewidth=1.2, label="COMSOL truth")
    ax.set_xticks(range(len(METHODS)), METHODS)
    ax.set_ylabel(r"estimated $\gamma_{eff}$")
    ax.set_ylim(0.037, 0.103)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_root / "gamma_estimates.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    first = representative[METHODS[0]]
    ax.plot(first["r_mm"], first["truth"], color="black", linewidth=2.0, label="COMSOL truth")
    ax.scatter(first["r_mm"], first["obs"], color="#666666", s=22, label="synthetic measurement")
    for method in METHODS:
        item = representative[method]
        ax.plot(item["r_mm"], item["pred"], color=COLORS[method], linewidth=1.5, label=method)
    ax.set_xlabel("r [mm]")
    ax.set_ylabel(r"period-averaged $n_e$ [m$^{-3}$]")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(out_root / "representative_profiles.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(
        [float(row["gamma"]) for row in scan_rows],
        [float(row["objective_value"]) for row in scan_rows],
        color="#6A3D9A",
        linewidth=1.8,
    )
    ax.axvline(truth_gamma, color="black", linestyle="--", linewidth=1.2, label="COMSOL truth")
    ax.set_xlabel(r"$\gamma_{eff}$ (PP0 and PA fixed at setpoints)")
    ax.set_ylabel("linear objective")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_root / "gamma_fixed_setpoint_scan.png", dpi=180)
    plt.close(fig)


def _write_index(
    out_root: Path,
    *,
    case_id: str,
    method_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    truth_cond: dict[str, float],
    validation_cases: list[str],
) -> None:
    lines = [
        "# GEC-CCP linear electron-density assimilation (CPU FNO)",
        "",
        "- 観測・残差は物理単位の電子密度をそのまま使用し、対数変換は使用していません。",
        "- pseudo observationは現行interp splitのheld-out COMSOL testから生成しました。",
        "- FNOはCUDAを不可視化し、CPUのみで逐次実行しました。",
        f"- test case: `{case_id}`",
        f"- truth: PP0={truth_cond['PP0']:.3g} W, PA={truth_cond['PA']:.3g} Torr, "
        f"gamma={truth_cond['gamma']:.3g}, Td={truth_cond['Td']:.3g}",
        f"- profile: z={args.z_mm:.3g} mm, r=0..{args.r_max_mm:.3g} mm / {args.r_step_mm:.3g} mm",
        f"- budget: {args.trials} calls/run; noise seeds={list(args.noise_seeds)}; "
        f"optimizer seeds={list(args.optimizer_seeds)}",
        f"- validation-only surrogate covariance cases: {len(validation_cases)}",
        "",
        "## Method summary",
        "",
        "| method | runs | median objective | median gamma | median |gamma error| | success <=0.01 | "
        "profile truth rel.L2 | full-field truth rel.L2 | median CPU time [s] |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in method_rows:
        lines.append(
            f"| `{row['method']}` | {row['n_runs']} | {row['median_objective']:.5g} | "
            f"{row['median_gamma_hat']:.5f} | {row['median_gamma_abs_error']:.5f} | "
            f"{row['gamma_success_rate_error_le_0p01']:.3f} | {row['median_profile_truth_rel_l2']:.5f} | "
            f"{row['median_fullfield_truth_rel_l2']:.5f} | {row['median_wall_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- [run_summary.csv](run_summary.csv)",
            "- [method_summary.csv](method_summary.csv)",
            "- [trials.csv](trials.csv)",
            "- [convergence.png](convergence.png)",
            "- [gamma_estimates.png](gamma_estimates.png)",
            "- [representative_profiles.png](representative_profiles.png)",
            "- [gamma_fixed_setpoint_scan.png](gamma_fixed_setpoint_scan.png)",
            "",
            "## Interpretation guardrail",
            "",
            "このtestケースの真のgammaは探索下限0.04です。また、現COMSOLデータでのgamma信号は、"
            "設定値不確かさ・計測誤差・サロゲート誤差より小さいため、低いprofile誤差だけをgamma同定成功とは扱いません。",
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
    parser.add_argument("--noise-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--optimizer-seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--point-noise-rel", type=float, default=0.05)
    parser.add_argument("--calibration-noise-rel", type=float, default=0.05)
    parser.add_argument("--error-floor-rel", type=float, default=0.02)
    parser.add_argument("--nuisance-prior-rel-sigma", type=float, default=0.05)
    parser.add_argument("--cpu-threads", type=int, default=min(os.cpu_count() or 1, 20))
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    if args.trials < 2:
        raise ValueError("--trials must be >= 2")
    if args.r_step_mm <= 0.0 or args.r_max_mm <= 0.0:
        raise ValueError("radial sampling limits must be positive")

    torch.set_num_threads(max(1, int(args.cpu_threads)))
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("CPU-only run requested but CUDA remains visible")

    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.run_root)
    if args.case_id not in cases:
        raise KeyError(f"case not found: {args.case_id}")
    split = _read_json(args.run_root / "preprocessing" / "split" / "split_interp_v1.json")
    if args.case_id not in set(split.get("test", [])):
        raise ValueError(f"assimilation pseudo-truth must be held-out interp test; got={args.case_id!r}")

    load_started = time.perf_counter()
    engine = load_interpolation_predictor(args.run_root, "fno")
    load_s = time.perf_counter() - load_started
    case = cases[args.case_id]
    geom, axis = case_inputs(case)
    geom_ctx = engine.geometry(geom, axis=axis)
    r_m = 1.0e-3 * np.arange(0.0, args.r_max_mm + 0.5 * args.r_step_mm, args.r_step_mm)
    z_m = 1.0e-3 * float(args.z_mm)
    truth_profile = sample_profile(engine, case["y"]["ne"], geom_ctx, z_m, r_m)
    truth_cond = {str(k): float(v) for k, v in dict(case["cond"]).items()}

    surrogate_sigma, validation_rows, validation_cases = _validation_surrogate_sigma(
        engine,
        cases,
        [str(value) for value in split.get("val", [])],
        geom_id=str(geom["geom_id"]),
        z_m=z_m,
        r_m=r_m,
    )
    _write_csv(out_root / "validation_profile_residuals.csv", validation_rows)

    search_space = {"PP0": (2.7, 3.3), "PA": (0.09, 0.11), "gamma": (0.04, 0.10)}
    summary_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    convergence_rows: list[dict[str, Any]] = []
    observation_rows: list[dict[str, Any]] = []
    representative: dict[str, dict[str, np.ndarray]] = {}
    first_observation: LinearNeProfileObservation | None = None

    for noise_index, noise_seed in enumerate(args.noise_seeds):
        rng = np.random.default_rng(int(noise_seed))
        calibration_draw = float(rng.normal(0.0, args.calibration_noise_rel))
        point_draw = rng.normal(0.0, args.point_noise_rel, size=truth_profile.shape)
        observed = truth_profile * (1.0 + calibration_draw + point_draw)
        if np.any(observed <= 0.0):
            raise ValueError("synthetic linear-noise observation produced non-positive electron density")
        density_scale, covariance = build_linear_profile_covariance(
            observed,
            point_rel_sigma=args.point_noise_rel,
            calibration_rel_sigma=args.calibration_noise_rel,
            floor_rel_sigma=args.error_floor_rel,
            surrogate_sigma_scaled=surrogate_sigma,
        )
        observation = LinearNeProfileObservation(
            r_m=r_m,
            z_m=z_m,
            ne_obs=observed,
            density_scale=density_scale,
            covariance_scaled=covariance,
            case_id=args.case_id,
        )
        if first_observation is None:
            first_observation = observation
        for radius, truth_value, obs_value, sigma_value in zip(
            r_m, truth_profile, observed, surrogate_sigma, strict=True
        ):
            observation_rows.append(
                {
                    "noise_seed": int(noise_seed),
                    "r_m": float(radius),
                    "truth_ne": float(truth_value),
                    "observed_ne": float(obs_value),
                    "validation_surrogate_sigma_scaled": float(sigma_value),
                    "calibration_draw": calibration_draw,
                }
            )

        assimilation = LinearNeProfileAssimilation(
            engine,
            observation=observation,
            fixed_cond={"Td": truth_cond["Td"]},
            setpoints={"PP0": truth_cond["PP0"], "PA": truth_cond["PA"]},
            nuisance_rel_sigma={
                "PP0": args.nuisance_prior_rel_sigma,
                "PA": args.nuisance_prior_rel_sigma,
            },
        )
        for optimizer_index, optimizer_seed in enumerate(args.optimizer_seeds):
            init_rng = np.random.default_rng(int(optimizer_seed))
            initial = {
                "PP0": truth_cond["PP0"],
                "PA": truth_cond["PA"],
                "gamma": float(init_rng.uniform(0.04, 0.10)),
            }
            order = list(METHODS)
            shift = (noise_index + optimizer_index) % len(order)
            order = order[shift:] + order[:shift]
            for method in order:
                started = time.perf_counter()
                result = assimilation.optimize(
                    method, space=search_space, initial=initial, geom=geom, axis=axis,
                    n_trials=args.trials, seed=optimizer_seed, metric="assimilation_objective_linear",
                )
                wall_s = time.perf_counter() - started
                best_cond = {str(k): float(v) for k, v in result.best_cond.items()}
                best_result = assimilation.predict(
                    cond=best_cond, geom=geom, axis=axis
                )
                best_profile = sample_profile(engine, best_result.fields_phys["ne"], geom_ctx, z_m, r_m)
                truth_field = np.squeeze(np.asarray(case["y"]["ne"], dtype=np.float64))
                pred_field = np.squeeze(np.asarray(best_result.fields_phys["ne"], dtype=np.float64))
                mask = np.asarray(geom_ctx.mask_plasma, dtype=np.float64) > 0.5
                full_rel = float(np.linalg.norm((pred_field - truth_field)[mask]) / np.linalg.norm(truth_field[mask]))
                profile_truth_rel = float(
                    np.linalg.norm(best_profile - truth_profile) / np.linalg.norm(truth_profile)
                )
                gamma_hat = best_cond["gamma"]
                row = {
                    "method": method,
                    "noise_seed": int(noise_seed),
                    "optimizer_seed": int(optimizer_seed),
                    "objective_value": float(result.objective_value),
                    "gamma_hat": gamma_hat,
                    "gamma_truth": truth_cond["gamma"],
                    "gamma_abs_error": abs(gamma_hat - truth_cond["gamma"]),
                    "gamma_at_boundary": bool(
                        np.isclose(gamma_hat, 0.04, atol=1.0e-4) or np.isclose(gamma_hat, 0.10, atol=1.0e-4)
                    ),
                    "pp0_hat": best_cond["PP0"],
                    "pp0_rel_error": abs(best_cond["PP0"] / truth_cond["PP0"] - 1.0),
                    "pa_hat": best_cond["PA"],
                    "pa_rel_error": abs(best_cond["PA"] / truth_cond["PA"] - 1.0),
                    "profile_observation_rel_l2": float(best_result.qoi["profile_linear_rel_l2"]),
                    "profile_truth_rel_l2": profile_truth_rel,
                    "fullfield_truth_rel_l2": full_rel,
                    "profile_linear_chi2": float(best_result.qoi["profile_linear_chi2"]),
                    "nuisance_prior_total": float(best_result.qoi["nuisance_prior_total"]),
                    "wall_s": wall_s,
                    "n_trials": len(result.trials),
                    "invalid_trials": int(result.invalid_trial_count),
                    "effective_sampler": str(result.backend_cfg.get("effective_sampler", method)),
                    "initial_gamma": initial["gamma"],
                }
                summary_rows.append(row)
                objectives = [float(trial["objective_value"]) for trial in result.trials]
                for trial_index, (trial, best_value) in enumerate(
                    zip(result.trials, np.minimum.accumulate(objectives), strict=True), start=1
                ):
                    cond = dict(trial.get("cond", {}) or {})
                    trial_rows.append(
                        {
                            "method": method,
                            "noise_seed": int(noise_seed),
                            "optimizer_seed": int(optimizer_seed),
                            "trial": trial_index,
                            "PP0": cond.get("PP0"),
                            "PA": cond.get("PA"),
                            "gamma": cond.get("gamma"),
                            "objective_value": trial.get("objective_value"),
                            "profile_linear_chi2": trial.get("qoi_profile_linear_chi2"),
                            "profile_linear_rel_l2": trial.get("qoi_profile_linear_rel_l2"),
                            "nuisance_prior_total": trial.get("qoi_nuisance_prior_total"),
                            "feasible": trial.get("feasible"),
                        }
                    )
                    convergence_rows.append(
                        {
                            "method": method,
                            "noise_seed": int(noise_seed),
                            "optimizer_seed": int(optimizer_seed),
                            "trial": trial_index,
                            "best_objective": best_value,
                        }
                    )
                if noise_index == 0 and optimizer_index == 0:
                    representative[method] = {
                        "r_mm": 1000.0 * r_m,
                        "truth": truth_profile,
                        "obs": observed,
                        "pred": best_profile,
                    }

    if first_observation is None:
        raise RuntimeError("no observations were generated")
    scan_engine = LinearNeProfileAssimilation(
        engine,
        observation=first_observation,
        fixed_cond={"Td": truth_cond["Td"]},
        setpoints={"PP0": truth_cond["PP0"], "PA": truth_cond["PA"]},
        nuisance_rel_sigma={"PP0": args.nuisance_prior_rel_sigma, "PA": args.nuisance_prior_rel_sigma},
    )
    scan_rows: list[dict[str, Any]] = []
    for gamma in np.linspace(0.04, 0.10, 41):
        scan = scan_engine.predict(
            cond={"PP0": truth_cond["PP0"], "PA": truth_cond["PA"], "gamma": float(gamma)},
            geom=geom,
            axis=axis,
        )
        scan_rows.append(
            {
                "gamma": float(gamma),
                "objective_value": float(scan.qoi["assimilation_objective_linear"]),
                "profile_linear_rel_l2": float(scan.qoi["profile_linear_rel_l2"]),
            }
        )

    method_rows = _aggregate(summary_rows)
    _write_csv(out_root / "observations.csv", observation_rows)
    _write_csv(out_root / "trials.csv", trial_rows)
    _write_csv(out_root / "convergence.csv", convergence_rows)
    _write_csv(out_root / "run_summary.csv", summary_rows)
    _write_csv(out_root / "method_summary.csv", method_rows)
    _write_csv(out_root / "gamma_fixed_setpoint_scan.csv", scan_rows)
    _plot_results(out_root, summary_rows, convergence_rows, representative, scan_rows, truth_cond["gamma"])
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "objective": "linear physical ne residual with fixed RMS scaling and covariance; no log transform",
        "device": str(engine.model.device),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_threads": int(torch.get_num_threads()),
        "engine_load_s": load_s,
        "run_root": str(args.run_root),
        "weights_sha256": engine.result_metadata["weights_sha256"],
        "checkpoint": str(
            args.run_root / "models" / "fno" / "eval_protocol" / "interp" / "checkpoints"
        ),
        "case_id": args.case_id,
        "case_is_interp_test": True,
        "truth_cond": truth_cond,
        "geom": geom,
        "z_m": z_m,
        "r_m": r_m.tolist(),
        "search_space": {key: list(value) for key, value in search_space.items()},
        "n_trials": int(args.trials),
        "noise_seeds": list(args.noise_seeds),
        "optimizer_seeds": list(args.optimizer_seeds),
        "point_noise_rel": float(args.point_noise_rel),
        "calibration_noise_rel": float(args.calibration_noise_rel),
        "error_floor_rel": float(args.error_floor_rel),
        "nuisance_prior_rel_sigma": float(args.nuisance_prior_rel_sigma),
        "validation_cases": validation_cases,
        "validation_surrogate_sigma_scaled": surrogate_sigma.tolist(),
    }
    _write_json(out_root / "run_metadata.json", metadata)
    _write_index(
        out_root,
        case_id=args.case_id,
        method_rows=method_rows,
        args=args,
        truth_cond=truth_cond,
        validation_cases=validation_cases,
    )
    print(out_root / "index.md")


if __name__ == "__main__":
    main()
