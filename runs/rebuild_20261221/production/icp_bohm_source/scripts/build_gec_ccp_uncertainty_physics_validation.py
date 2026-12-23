"""Build conference-ready FFNO ensemble calibration and physics validation."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.gec_ccp.assimilation import (
    case_inputs,
    load_cases,
    load_interpolation_predictor,
)


SEEDS = (411, 412, 413)
FIELDS = ("ne", "ni", "Te", "phi")
LABELS = {"ne": r"$n_e$", "ni": r"$n_i$", "Te": r"$T_e$", "phi": r"$\phi$"}
COLORS = {"ne": "#0072B2", "ni": "#009E73", "Te": "#D55E00", "phi": "#CC79A7"}
OUT = Path("reports/gec_conference_materials/uncertainty_physics_validation")
E_CHARGE = 1.602176634e-19
EPS0 = 8.8541878128e-12


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    xx, yy = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if xx.size < 2 or np.std(xx) == 0 or np.std(yy) == 0:
        return float("nan")
    return float(np.corrcoef(xx, yy)[0, 1])


def ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    out = np.empty(values.size, dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        out[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def laplacian_physical(phi: np.ndarray, r: np.ndarray, z: np.ndarray) -> np.ndarray:
    edge_order = 2 if min(phi.shape) >= 3 else 1
    dphi_dz = np.gradient(phi, z, axis=0, edge_order=edge_order)
    dphi_dr = np.gradient(phi, r, axis=1, edge_order=edge_order)
    d2phi_dz2 = np.gradient(dphi_dz, z, axis=0, edge_order=edge_order)
    d2phi_dr2 = np.gradient(dphi_dr, r, axis=1, edge_order=edge_order)
    radial = d2phi_dr2.copy()
    positive_r = r > max(np.finfo(np.float64).eps, 1.0e-12)
    radial[:, positive_r] += dphi_dr[:, positive_r] / r[positive_r][None, :]
    if not positive_r[0]:
        # lim_{r->0}[(1/r)dphi/dr] = d2phi/dr2 for an axisymmetric field.
        radial[:, 0] = 2.0 * d2phi_dr2[:, 0]
    return d2phi_dz2 + radial


def physics_metrics(fields: dict[str, np.ndarray], truth: dict[str, np.ndarray], mask: np.ndarray,
                    r: np.ndarray, z: np.ndarray) -> dict[str, float]:
    ne, ni, phi = (np.asarray(fields[k], dtype=np.float64) for k in ("ne", "ni", "phi"))
    tne, tni = (np.asarray(truth[k], dtype=np.float64) for k in ("ne", "ni"))
    charge = E_CHARGE * (ni - ne) / EPS0
    lap = laplacian_physical(phi, r, z)
    valid = mask.copy()
    valid[[0, -1], :] = False; valid[:, [0, -1]] = False
    residual = lap + charge
    truth_lap = laplacian_physical(np.asarray(truth["phi"], dtype=np.float64), r, z)
    truth_charge = E_CHARGE * (tni - tne) / EPS0
    scale = np.sqrt(np.mean(truth_lap[valid] ** 2)) + np.sqrt(np.mean(truth_charge[valid] ** 2)) + 1e-30
    ne_rms = np.sqrt(np.mean(ne[mask] ** 2)) + 1e-30
    truth_inventory = np.sum(0.5 * (tne + tni)[mask])
    pred_inventory = np.sum(0.5 * (ne + ni)[mask])
    truth_charge_inventory = np.sum((tni - tne)[mask])
    pred_charge_inventory = np.sum((ni - ne)[mask])
    charge_denom = np.sum(np.abs(tni - tne)[mask]) + 1e-30
    return {
        "poisson_residual_normalized": float(np.sqrt(np.mean(residual[valid] ** 2)) / scale),
        "quasineutrality_rms": float(np.sqrt(np.mean((ni[mask] - ne[mask]) ** 2)) / ne_rms),
        "negative_ne_fraction": float(np.mean(ne[mask] < 0)),
        "negative_ni_fraction": float(np.mean(ni[mask] < 0)),
        "particle_inventory_rel_error": float(abs(pred_inventory - truth_inventory) / (abs(truth_inventory) + 1e-30)),
        "net_charge_inventory_abs_error_normalized": float(abs(pred_charge_inventory - truth_charge_inventory) / charge_denom),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(os.cpu_count() or 1, 20)); torch.set_num_interop_threads(1)
    run_roots = [Path(f"runs/rebuild_20261221/production/gec_selection/seed_{seed}/n78/ffno") for seed in SEEDS]
    cases = load_cases(run_roots[0])
    split = json.loads((run_roots[0] / "preprocessing/split/split_interp_v1.json").read_text(encoding="utf-8"))
    test_ids = list(split["test"])
    for root in run_roots[1:]:
        other = json.loads((root / "preprocessing/split/split_interp_v1.json").read_text(encoding="utf-8"))
        if other["test"] != test_ids:
            raise ValueError(f"interp test cases differ for {root}")
    engines = [load_interpolation_predictor(root, "ffno") for root in run_roots]
    effective_seeds = [engine.checkpoint_meta["effective_seed"] for engine in engines]
    if effective_seeds != [seed + 1 for seed in SEEDS]:
        raise ValueError(f"unexpected interpolation training seeds: {effective_seeds}")

    pooled: dict[str, dict[str, list[np.ndarray]]] = {k: {"std": [], "error": []} for k in FIELDS}
    case_rows: list[dict] = []
    physics_rows: list[dict] = []
    representative: dict | None = None
    for case_index, case_id in enumerate(test_ids, start=1):
        case = cases[case_id]
        geom, axis = case_inputs(case)
        ctx = engines[0].geometry(geom, axis=axis)
        mask = np.asarray(ctx.mask_plasma) > 0.5
        coords = np.asarray(ctx.coord_grid, dtype=np.float64)
        r = np.asarray(coords[0][0], dtype=np.float64)
        z = np.asarray(coords[1][:, 0], dtype=np.float64)
        cond = {str(k): float(v) for k, v in case["cond"].items()}
        predictions = []
        for engine in engines:
            result = engine.predict(cond=cond, geom=geom, axis=axis)
            predictions.append({k: np.squeeze(np.asarray(result.fields_phys[k], dtype=np.float64)) for k in FIELDS})
        truth = {k: np.squeeze(np.asarray(case["y"][k], dtype=np.float64)) for k in FIELDS}
        means = {k: np.mean([item[k] for item in predictions], axis=0) for k in FIELDS}
        stds = {k: np.std([item[k] for item in predictions], axis=0, ddof=1) for k in FIELDS}
        row: dict = {"case_index": case_index, "case_id": case_id}
        for key in FIELDS:
            scale = np.sqrt(np.mean(truth[key][mask] ** 2)) + 1e-30
            err = np.abs(means[key][mask] - truth[key][mask]) / scale
            unc = stds[key][mask] / scale
            pooled[key]["std"].append(unc); pooled[key]["error"].append(err)
            row[f"{key}_relative_rmse"] = float(np.sqrt(np.mean(err ** 2)))
            row[f"{key}_mean_normalized_uncertainty"] = float(np.mean(unc))
            row[f"{key}_coverage_1sigma"] = float(np.mean(err <= unc))
            row[f"{key}_coverage_2sigma"] = float(np.mean(err <= 2 * unc))
        case_rows.append(row)
        pred_phys = physics_metrics(means, truth, mask, r, z)
        truth_phys = physics_metrics(truth, truth, mask, r, z)
        physics_rows.append({"case_index": case_index, "case_id": case_id, **{f"prediction_{k}": v for k, v in pred_phys.items()},
                             **{f"truth_{k}": v for k, v in truth_phys.items()}})
        if representative is None or row["ne_relative_rmse"] > representative["ne_relative_rmse"]:
            representative = {"case_id": case_id, "ne_relative_rmse": row["ne_relative_rmse"],
                              "error": np.abs(means["ne"] - truth["ne"]), "std": stds["ne"],
                              "mask": mask, "extent": [1000*r.min(), 1000*r.max(), 1000*z.min(), 1000*z.max()]}
        print(f"evaluated cases: {case_index}/{len(test_ids)}", flush=True)

    calibration_rows: list[dict] = []
    reliability: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for key in FIELDS:
        unc = np.concatenate(pooled[key]["std"]); err = np.concatenate(pooled[key]["error"])
        pearson = correlation(unc, err)
        spearman = correlation(ranks(unc), ranks(err))
        edges = np.quantile(unc, np.linspace(0, 1, 11)); edges = np.unique(edges)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            selected = (unc >= lo) & (unc <= hi if hi == edges[-1] else unc < hi)
            if np.any(selected):
                xs.append(float(np.sqrt(np.mean(unc[selected] ** 2))))
                ys.append(float(np.sqrt(np.mean(err[selected] ** 2))))
        reliability[key] = (np.asarray(xs), np.asarray(ys))
        calibration_rows.append({"field": key, "points": len(err), "pearson_abs_error_vs_std": pearson,
                                 "spearman_abs_error_vs_std": spearman,
                                 "coverage_1sigma": float(np.mean(err <= unc)),
                                 "coverage_2sigma": float(np.mean(err <= 2*unc)),
                                 "multiplier_for_68p27pct_coverage": float(np.quantile(err / np.maximum(unc, 1e-12), .6827)),
                                 "multiplier_for_95p45pct_coverage": float(np.quantile(err / np.maximum(unc, 1e-12), .9545)),
                                 "mean_normalized_std": float(np.mean(unc)),
                                 "normalized_rmse": float(np.sqrt(np.mean(err**2)))})
    write_csv(OUT / "uncertainty_calibration_summary.csv", calibration_rows)
    write_csv(OUT / "uncertainty_case_metrics.csv", case_rows)
    write_csv(OUT / "physics_residual_case_metrics.csv", physics_rows)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), constrained_layout=True)
    ax = axes[0, 0]
    max_axis = 0.0
    for key in FIELDS:
        x, y = reliability[key]; max_axis = max(max_axis, float(np.max(x)), float(np.max(y)))
        ax.plot(x, y, "o-", color=COLORS[key], label=LABELS[key], lw=1.8, ms=4)
    ax.plot([0, max_axis], [0, max_axis], "--", color="black", lw=1, label="ideal")
    ax.set(xlabel="ensemble uncertainty (bin RMS, normalized)", ylabel="observed error (bin RMSE, normalized)",
           title="Reliability by uncertainty decile"); ax.grid(alpha=.22); ax.legend(frameon=False)
    ax = axes[0, 1]
    xx = np.arange(len(FIELDS)); width=.25
    c1 = [next(r for r in calibration_rows if r["field"] == k)["coverage_1sigma"] for k in FIELDS]
    c2 = [next(r for r in calibration_rows if r["field"] == k)["coverage_2sigma"] for k in FIELDS]
    ax.bar(xx-width/2, c1, width, label=r"$\pm1\sigma$"); ax.bar(xx+width/2, c2, width, label=r"$\pm2\sigma$")
    ax.axhline(.6827, color="#0072B2", ls="--", lw=1); ax.axhline(.9545, color="#D55E00", ls="--", lw=1)
    ax.set(xticks=xx, xticklabels=[LABELS[k] for k in FIELDS], ylim=(0,1.03), ylabel="empirical coverage",
           title="Ensemble interval coverage"); ax.grid(axis="y", alpha=.22); ax.legend(frameon=False)
    ax = axes[1, 0]
    p = [next(r for r in calibration_rows if r["field"] == k)["pearson_abs_error_vs_std"] for k in FIELDS]
    s = [next(r for r in calibration_rows if r["field"] == k)["spearman_abs_error_vs_std"] for k in FIELDS]
    ax.bar(xx-width/2, p, width, label="Pearson"); ax.bar(xx+width/2, s, width, label="Spearman")
    ax.set(xticks=xx, xticklabels=[LABELS[k] for k in FIELDS], ylim=(-.1,1), ylabel="correlation",
           title="Does seed spread identify large errors?"); ax.axhline(0,color="black",lw=.8); ax.grid(axis="y",alpha=.22); ax.legend(frameon=False)
    ax = axes[1, 1]
    unc = np.concatenate(pooled["ne"]["std"]); err = np.concatenate(pooled["ne"]["error"])
    h = ax.hexbin(unc, err, gridsize=45, bins="log", mincnt=1, cmap="viridis")
    limit = float(np.quantile(np.r_[unc, err], .995)); ax.plot([0,limit],[0,limit],"--",color="white",lw=1)
    ax.set(xlim=(0,limit), ylim=(0,limit), xlabel=r"$n_e$ ensemble std / truth RMS",
           ylabel=r"$n_e$ absolute error / truth RMS", title=r"Pointwise $n_e$: uncertainty vs error")
    fig.colorbar(h, ax=ax, label="log point count")
    fig.suptitle("GEC-CCP FFNO three-seed uncertainty calibration — 13 held-out test cases", fontsize=14)
    for suffix in ("png","pdf","svg"): fig.savefig(OUT / f"ffno_uncertainty_calibration.{suffix}", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), constrained_layout=True)
    order = np.arange(len(physics_rows))
    for ax, metric, title in ((axes[0,0], "poisson_residual_normalized", "Poisson equation residual"),
                              (axes[0,1], "quasineutrality_rms", "Quasi-neutrality residual")):
        truth_vals = [row[f"truth_{metric}"] for row in physics_rows]
        pred_vals = [row[f"prediction_{metric}"] for row in physics_rows]
        ax.plot(order+1, truth_vals, "o-", label="COMSOL truth", color="black", ms=4)
        ax.plot(order+1, pred_vals, "o-", label="FFNO ensemble", color="#D55E00", ms=4)
        ax.set(xlabel="held-out test case", ylabel="normalized residual", title=title, yscale="log",
               xticks=order+1, xticklabels=[f"C{i}" for i in order+1])
        ax.grid(which="both",alpha=.22); ax.legend(frameon=False)
    ax=axes[1,0]
    neg_ne=100*np.asarray([r["prediction_negative_ne_fraction"] for r in physics_rows])
    neg_ni=100*np.asarray([r["prediction_negative_ni_fraction"] for r in physics_rows])
    ax.bar(order-.18, neg_ne, .36, label=r"$n_e<0$"); ax.bar(order+.18, neg_ni, .36, label=r"$n_i<0$")
    ax.set(xlabel="held-out test case", ylabel="negative plasma pixels [%]", title="Positivity violation",
           xticks=order, xticklabels=[f"C{i}" for i in order+1])
    ax.grid(axis="y",alpha=.22); ax.legend(frameon=False)
    ax=axes[1,1]
    inv=100*np.asarray([r["prediction_particle_inventory_rel_error"] for r in physics_rows])
    charge=100*np.asarray([r["prediction_net_charge_inventory_abs_error_normalized"] for r in physics_rows])
    ax.bar(order-.18, inv, .36, label="particle inventory"); ax.bar(order+.18, charge, .36, label="net charge inventory")
    ax.set(xlabel="held-out test case", ylabel="absolute error [%]", title="Integral conservation diagnostics",
           xticks=order, xticklabels=[f"C{i}" for i in order+1])
    ax.grid(axis="y",alpha=.22); ax.legend(frameon=False)
    fig.suptitle("Independent physics validation of FFNO ensemble mean — 13 held-out test cases", fontsize=14)
    for suffix in ("png","pdf","svg"): fig.savefig(OUT / f"ffno_physics_residual_validation.{suffix}", dpi=220)
    plt.close(fig)

    summary = {
        "model": "FFNO", "seeds": list(SEEDS), "effective_training_seeds": effective_seeds, "split": "fixed interp test", "test_cases": len(test_ids),
        "selection_leakage": "none; all 13 cases excluded from training and validation",
        "uncertainty_definition": "sample standard deviation across three independently trained seeds",
        "coverage_definition": "pointwise ensemble mean +/- k sample standard deviations",
        "poisson_definition": "axisymmetric physical-coordinate residual d2phi/dz2+d2phi/dr2+(1/r)dphi/dr+e*(ni-ne)/epsilon0, RMS normalized by COMSOL-truth RMS magnitudes of both terms",
        "physics_comparator": "same residual computed from COMSOL truth on the stored grid",
        "calibration_summary": calibration_rows,
        "physics_medians": {key: float(np.median([row[key] for row in physics_rows])) for key in physics_rows[0] if key not in {"case_id", "case_index"}},
        "limitations": ["three ensemble members only", "epistemic seed spread does not include observation or model-form uncertainty",
                        "finite-difference Poisson residual is grid-sensitive; comparison to COMSOL truth on the same grid is essential"],
    }
    (OUT / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "index.md").write_text(
        "# GEC-CCP FFNO 不確実性較正・独立物理検証\n\n"
        "- 固定した未学習の補間Test 13ケース\n"
        "- FFNO設定seed 411・412・413 (補間学習seed 412・413・414)のensemble\n\n"
        "## 学会本編向け・簡略版\n\n"
        "- [不確実性の要点](ffno_uncertainty_simple_takeaway.png)\n"
        "- [物理検証の要点](ffno_physics_simple_takeaway.png)\n\n"
        "## 補足・詳細版\n\n"
        "- [不確実性較正](ffno_uncertainty_calibration.png)\n"
        "- [物理残差検証](ffno_physics_residual_validation.png)\n\n"
        "## 数値と制約\n\n"
        "- [不確実性集約CSV](uncertainty_calibration_summary.csv)\n"
        "- [簡略物理図CSV](simple_physics_takeaway_data.csv)\n"
        "- [評価定義と制約](metadata.json)\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
