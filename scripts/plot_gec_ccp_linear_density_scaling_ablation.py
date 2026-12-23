"""Evaluate and plot the GEC-CCP linear-density scaling ablation.

Predictions are compared with the original, unclipped physical test fields.
This is intentionally stricter than evaluating a clipped target against itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from plasma_surrogate.core.dataset_io import load_dataset
from plot_gec_ccp_all_best_publication_fields import _predict_case, load_gec_predictor


SCHEMES = [
    "zscore_plasma",
    "robust_plasma",
    "minmax_plasma",
    "zscore_all",
    "zscore_clip_1e12",
    "zscore_clip_1e13",
    "zscore_clip_1e14",
    "zscore_clip_1e15",
]
MODELS = ["ffno", "deeponet_pod", "global_densemlp"]
MODEL_LABELS = {
    "ffno": "FFNO",
    "deeponet_pod": "POD-DeepONet",
    "global_densemlp": "DenseMLP",
}
SCHEME_LABELS = {
    "zscore_plasma": "Mean/std\nplasma cells",
    "robust_plasma": "Median/IQR\nplasma cells",
    "minmax_plasma": "Min-max [0,1]\nplasma cells",
    "zscore_all": "Mean/std\nall grid cells",
    "zscore_clip_1e12": "Mean/std plasma\nfloor $10^{12}$",
    "zscore_clip_1e13": "Mean/std plasma\nfloor $10^{13}$",
    "zscore_clip_1e14": "Mean/std plasma\nfloor $10^{14}$",
    "zscore_clip_1e15": "Mean/std plasma\nfloor $10^{15}$",
}
SCALER_SCHEMES = ["zscore_plasma", "robust_plasma", "minmax_plasma", "zscore_all"]
CUTOFF_SCHEMES = [
    "zscore_plasma",
    "zscore_clip_1e12",
    "zscore_clip_1e13",
    "zscore_clip_1e14",
    "zscore_clip_1e15",
]
CUTOFF_VALUES = {
    "zscore_plasma": 0.0,
    "zscore_clip_1e12": 1.0e12,
    "zscore_clip_1e13": 1.0e13,
    "zscore_clip_1e14": 1.0e14,
    "zscore_clip_1e15": 1.0e15,
}
COLORS = {
    "ffno": "#006BA4",
    "deeponet_pod": "#FF800E",
    "global_densemlp": "#3EBCD2",
}
REFERENCE_ROOT = Path("runs/gec_ccp_target_preprocessing_ablation_v1/seed_412/temperature_log")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/gec_ccp_linear_density_scaling_ablation_v1/seed_412"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "reports/gec_conference_materials/linear_density_scaling_ablation_v1"
        ),
    )
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=SCHEMES)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=["ffno"])
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _read_yaml(path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def _run_dir(run_root: Path, scheme: str, model: str) -> Path:
    if scheme == "zscore_plasma":
        return REFERENCE_ROOT / model
    return run_root / scheme / model


def _mask(case: dict[str, Any]) -> np.ndarray:
    with np.load(Path(str(case["structure_npz"])), allow_pickle=True) as structure:
        return np.asarray(structure["mask_plasma"], dtype=np.float64) > 0.5


def _erode_four(mask: np.ndarray) -> np.ndarray:
    """One-pixel four-neighbour erosion without an optional SciPy dependency."""

    active = np.asarray(mask, dtype=bool)
    padded = np.pad(active, 1, mode="constant", constant_values=False)
    return (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )


def _region_masks(plasma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eroded = np.asarray(plasma, dtype=bool).copy()
    after_two: np.ndarray | None = None
    for iteration in range(10):
        eroded = _erode_four(eroded)
        if iteration == 1:
            after_two = eroded.copy()
    if after_two is None:  # Defensive; the loop above always assigns it.
        after_two = eroded.copy()
    boundary = np.asarray(plasma, dtype=bool) & ~after_two
    deep = eroded
    return boundary, deep


def _rel_l2(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    active = np.asarray(mask, dtype=bool)
    if not np.any(active):
        return math.nan
    a = np.asarray(truth, dtype=np.float64)[active]
    b = np.asarray(pred, dtype=np.float64)[active]
    denom = float(np.linalg.norm(a))
    return float(np.linalg.norm(b - a) / denom) if denom > 0 else math.nan


def _peak_nrmse(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray, full: np.ndarray) -> float:
    active = np.asarray(mask, dtype=bool)
    if not np.any(active):
        return math.nan
    err = np.asarray(pred, dtype=np.float64)[active] - np.asarray(truth, dtype=np.float64)[active]
    scale = float(np.max(np.abs(np.asarray(truth, dtype=np.float64)[full])))
    return float(np.sqrt(np.mean(err * err)) / scale) if scale > 0 else math.nan


def _fixed_scale_nrmse(
    truth: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    *,
    scale: float,
) -> float:
    active = np.asarray(mask, dtype=bool)
    if not np.any(active) or not np.isfinite(scale) or scale <= 0:
        return math.nan
    err = np.asarray(pred, dtype=np.float64)[active] - np.asarray(truth, dtype=np.float64)[active]
    return float(np.sqrt(np.mean(err * err)) / float(scale))


def _charge_error(
    truth_ne: np.ndarray,
    truth_ni: np.ndarray,
    pred_ne: np.ndarray,
    pred_ni: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float]:
    active = np.asarray(mask, dtype=bool)
    true_charge = np.asarray(truth_ni, dtype=np.float64) - np.asarray(truth_ne, dtype=np.float64)
    pred_charge = np.asarray(pred_ni, dtype=np.float64) - np.asarray(pred_ne, dtype=np.float64)
    err = pred_charge[active] - true_charge[active]
    density_scale = 0.5 * (
        np.asarray(truth_ni, dtype=np.float64)[active]
        + np.asarray(truth_ne, dtype=np.float64)[active]
    )
    denom_density = float(np.sqrt(np.mean(density_scale * density_scale)))
    denom_charge = float(np.linalg.norm(true_charge[active]))
    density_normalized = (
        float(np.sqrt(np.mean(err * err)) / denom_density)
        if denom_density > 0
        else math.nan
    )
    charge_relative = (
        float(np.linalg.norm(err) / denom_charge) if denom_charge > 0 else math.nan
    )
    return density_normalized, charge_relative


def _case_metrics(
    *,
    scheme: str,
    model: str,
    case: dict[str, Any],
    pred: dict[str, np.ndarray],
) -> dict[str, Any]:
    plasma = _mask(case)
    boundary, deep = _region_masks(plasma)
    truth = {name: np.asarray(case["y"][name], dtype=np.float64) for name in ("ne", "ni")}
    row: dict[str, Any] = {
        "scheme": scheme,
        "scheme_label": SCHEME_LABELS[scheme].replace("\n", " "),
        "model": model,
        "model_label": MODEL_LABELS[model],
        "case_id": str(case["case_id"]),
    }
    for name in ("ne", "ni"):
        y = truth[name]
        p = pred[name]
        low = plasma & (y < 1.0e13)
        middle = plasma & (y >= 1.0e13) & (y < 1.0e14)
        high = plasma & (y >= 1.0e14)
        row[f"rel_l2_{name}"] = _rel_l2(y, p, plasma)
        row[f"boundary_rel_l2_{name}"] = _rel_l2(y, p, boundary)
        row[f"deep_rel_l2_{name}"] = _rel_l2(y, p, deep)
        row[f"low_peak_nrmse_{name}"] = _peak_nrmse(y, p, low, plasma)
        row[f"low_1e13_nrmse_{name}"] = _fixed_scale_nrmse(
            y, p, low, scale=1.0e13
        )
        row[f"middle_peak_nrmse_{name}"] = _peak_nrmse(y, p, middle, plasma)
        row[f"high_peak_nrmse_{name}"] = _peak_nrmse(y, p, high, plasma)
        row[f"negative_rate_{name}"] = float(np.mean(p[plasma] < 0.0))
        floor = float(CUTOFF_VALUES.get(scheme, 0.0))
        clipped = np.maximum(y, floor)
        row[f"truth_clip_rel_l2_{name}"] = _rel_l2(y, clipped, plasma)
        row[f"truth_below_floor_rate_{name}"] = float(np.mean(y[plasma] < floor))
    row["density_rel_l2_geomean"] = float(
        np.sqrt(row["rel_l2_ne"] * row["rel_l2_ni"])
    )
    row["boundary_rel_l2_geomean"] = float(
        np.sqrt(row["boundary_rel_l2_ne"] * row["boundary_rel_l2_ni"])
    )
    row["deep_rel_l2_geomean"] = float(
        np.sqrt(row["deep_rel_l2_ne"] * row["deep_rel_l2_ni"])
    )
    low_values = [row[f"low_peak_nrmse_{name}"] for name in ("ne", "ni")]
    row["low_peak_nrmse_mean"] = float(np.nanmean(low_values))
    low_fixed_values = [row[f"low_1e13_nrmse_{name}"] for name in ("ne", "ni")]
    row["low_1e13_nrmse_mean"] = float(np.nanmean(low_fixed_values))
    full_charge, full_charge_rel = _charge_error(
        truth["ne"], truth["ni"], pred["ne"], pred["ni"], plasma
    )
    deep_charge, deep_charge_rel = _charge_error(
        truth["ne"], truth["ni"], pred["ne"], pred["ni"], deep
    )
    row["charge_error_density_normalized"] = full_charge
    row["charge_rel_l2"] = full_charge_rel
    row["deep_charge_error_density_normalized"] = deep_charge
    row["deep_charge_rel_l2"] = deep_charge_rel
    floor = float(CUTOFF_VALUES.get(scheme, 0.0))
    clipped_ne = np.maximum(truth["ne"], floor)
    clipped_ni = np.maximum(truth["ni"], floor)
    truth_clip_charge, truth_clip_charge_relative = _charge_error(
        truth["ne"], truth["ni"], clipped_ne, clipped_ni, plasma
    )
    row["truth_clip_charge_distortion"] = truth_clip_charge
    row["truth_clip_charge_rel_l2"] = truth_clip_charge_relative
    return row


def _aggregate(case_df: pd.DataFrame) -> pd.DataFrame:
    numeric = [
        col
        for col in case_df.columns
        if col not in {"scheme", "scheme_label", "model", "model_label", "case_id"}
    ]
    rows: list[dict[str, Any]] = []
    for (scheme, model), part in case_df.groupby(["scheme", "model"], sort=False):
        row: dict[str, Any] = {
            "scheme": scheme,
            "scheme_label": SCHEME_LABELS[str(scheme)].replace("\n", " "),
            "model": model,
            "model_label": MODEL_LABELS[str(model)],
            "n_test_cases": int(len(part)),
        }
        for col in numeric:
            values = part[col].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            row[f"median_{col}"] = float(np.median(finite)) if finite.size else math.nan
            row[f"p90_{col}"] = float(np.quantile(finite, 0.9)) if finite.size else math.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    for model in summary["model"].unique():
        baseline = summary[
            (summary["model"] == model) & (summary["scheme"] == "zscore_plasma")
        ]
        if baseline.empty:
            continue
        base = baseline.iloc[0]
        idx = summary["model"] == model
        for metric in (
            "median_density_rel_l2_geomean",
            "median_boundary_rel_l2_geomean",
            "median_deep_rel_l2_geomean",
            "median_low_peak_nrmse_mean",
            "median_low_1e13_nrmse_mean",
            "median_charge_error_density_normalized",
            "median_deep_charge_error_density_normalized",
        ):
            denom = float(base[metric])
            summary.loc[idx, f"ratio_to_zscore_{metric}"] = (
                100.0 * summary.loc[idx, metric].astype(float) / denom
                if np.isfinite(denom) and denom > 0
                else math.nan
            )
    return summary


def _scaler_rows(run_root: Path, schemes: list[str], models: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for scheme in schemes:
        for model in models:
            run_dir = _run_dir(run_root, scheme, model)
            path = run_dir / "preprocessing/scalers/by_split/interp/y_scalers.json"
            if not path.exists():
                continue
            raw = _read_json(path)
            for target in ("ne", "ni"):
                spec = dict(raw[target])
                row: dict[str, Any] = {
                    "scheme": scheme,
                    "model": model,
                    "target": target,
                    "scaler_type": spec.get("type", ""),
                }
                for key in ("mean", "std", "median", "iqr", "min", "max"):
                    value = spec.get(key)
                    if isinstance(value, list) and value:
                        value = value[0]
                    row[key] = value
                rows.append(row)
    return pd.DataFrame(rows)


def _threshold_coverage(
    cases: dict[str, dict[str, Any]],
    split: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        for target in ("ne", "ni"):
            chunks: list[np.ndarray] = []
            for case_id in split[split_name]:
                case = cases[str(case_id)]
                plasma = _mask(case)
                chunks.append(np.asarray(case["y"][target], dtype=np.float64)[plasma])
            values = np.concatenate(chunks)
            for threshold in (1.0e12, 1.0e13, 1.0e14, 1.0e15):
                rows.append(
                    {
                        "split": split_name,
                        "target": target,
                        "threshold_m3": threshold,
                        "fraction_below": float(np.mean(values < threshold)),
                        "count_below": int(np.count_nonzero(values < threshold)),
                        "active_count": int(values.size),
                    }
                )
    return pd.DataFrame(rows)


def _density_samples(cases: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    """Collect positive plasma-cell densities for the dataset histogram."""

    samples: dict[str, np.ndarray] = {}
    for target in ("ne", "ni"):
        chunks: list[np.ndarray] = []
        for case in cases.values():
            plasma = _mask(case)
            values = np.asarray(case["y"][target], dtype=np.float64)[plasma]
            chunks.append(values[np.isfinite(values) & (values > 0.0)])
        samples[target] = np.concatenate(chunks)
    return samples


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_decision(summary: pd.DataFrame, output_dir: Path, models: list[str]) -> None:
    models = [model for model in models if model == "ffno"]
    metrics = [
        ("median_density_rel_l2_geomean", "Density field error", "%"),
        ("median_boundary_rel_l2_geomean", "Boundary density error", "%"),
        ("median_charge_error_density_normalized", "Space-charge error / density", "%"),
    ]
    fig, axes = plt.subplots(len(models), len(metrics), figsize=(12.0, 2.9 * len(models)), squeeze=False)
    for r, model in enumerate(models):
        part = summary[summary["model"] == model].set_index("scheme").reindex(SCHEMES)
        for c, (metric, title, units) in enumerate(metrics):
            ax = axes[r, c]
            values = 100.0 * part[metric].to_numpy(dtype=float)
            x = np.arange(len(SCHEMES))
            best = int(np.nanargmin(values))
            colors = [COLORS[model] if i == best else "#B8B8B8" for i in range(len(values))]
            bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.6)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
            ax.set_xticks(x, [SCHEME_LABELS[s] for s in SCHEMES], rotation=31, ha="right", fontsize=7)
            ax.set_ylabel(units)
            ax.set_title(title if r == 0 else "")
            ax.grid(axis="y", alpha=0.22, linewidth=0.5)
            if c == 0:
                ax.text(-0.27, 0.5, MODEL_LABELS[model], transform=ax.transAxes, rotation=90, va="center", ha="center", fontweight="bold", fontsize=11)
    fig.suptitle("FFNO: absolute errors across linear-density preprocessing options", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.004, "Test: 13 frozen cases. Bars are case-median errors against original unclipped physical fields; lower is better.", fontsize=7.5, color="#444444")
    fig.tight_layout(rect=(0.02, 0.035, 1, 0.97))
    _save(fig, output_dir, "00_decision_summary")


def _plot_scalers(summary: pd.DataFrame, output_dir: Path, models: list[str]) -> None:
    if "ffno" not in models:
        return
    part = summary[summary["model"] == "ffno"].set_index("scheme")
    plot_schemes = ["zscore_plasma", "robust_plasma", "minmax_plasma"]
    values = 100.0 * part.reindex(plot_schemes)[
        "median_density_rel_l2_geomean"
    ].to_numpy(dtype=float)
    method_labels = [
        "Mean / std\n(plasma cells)",
        "Median / IQR\nIQR = Q75 − Q25\n(plasma cells)",
        "Min / max\n0–1 scaling\n(plasma cells)",
    ]
    x = np.arange(len(method_labels))
    best = int(np.nanargmin(values))
    colors = ["#5F7F91"] * len(values)

    fig, ax = plt.subplots(figsize=(12.0, 8.8))
    bars = ax.bar(x, values, color=colors, width=0.62, edgecolor="none")
    for index, (bar, value) in enumerate(zip(bars, values)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.08,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=20,
            fontweight="bold" if index == best else "normal",
            color="#1F2933",
        )
    best_bar = bars[best]
    ax.text(
        best_bar.get_x() + best_bar.get_width() / 2,
        values[best] + 0.48,
        "Best",
        ha="center",
        va="bottom",
        fontsize=20,
        fontweight="bold",
        color="#1F2933",
    )
    ax.set_xticks(x, method_labels)
    ax.set_ylim(0.0, 1.16 * float(np.nanmax(values)))
    ax.set_ylabel("Density error [%]", fontsize=22)
    ax.grid(axis="y", color="#D7DADF", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", labelsize=19, pad=8)
    fig.text(
        0.02,
        0.018,
        "Lower is better. FFNO, 13 held-out cases; scaling statistics are fitted on training data only.",
        fontsize=16,
        color="#4B5563",
    )
    fig.subplots_adjust(left=0.11, right=0.985, top=0.98, bottom=0.27)
    _save(fig, output_dir, "01_affine_scaler_comparison")


def _plot_preprocessing_equations(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 7.2))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.94,
        r"Density preprocessing ($n_e$, $n_i$)",
        ha="center",
        va="center",
        fontsize=30,
        fontweight="semibold",
    )

    rows = [
        (
            0.73,
            "Mean / SD",
            r"$\widetilde n_s=\frac{n_s-\mu_s^{(P)}}{\sigma_s^{(P)}}$",
            r"$\mu$: mean,  $\sigma$: SD",
        ),
        (
            0.47,
            "Median / IQR",
            r"$\widetilde n_s=\frac{n_s-Q_{50,s}^{(P)}}{Q_{75,s}^{(P)}-Q_{25,s}^{(P)}}$",
            r"$Q_p$: percentile,  $\mathrm{IQR}=Q_{75}-Q_{25}$",
        ),
        (
            0.21,
            "Min–max [0, 1]",
            r"$\widetilde n_s=\frac{n_s-n_{s,\min}^{(P)}}{n_{s,\max}^{(P)}-n_{s,\min}^{(P)}}\in[0,1]$",
            r"$n_{\min},n_{\max}$: minimum, maximum",
        ),
    ]
    for y, label, equation, definition in rows:
        ax.text(0.055, y + 0.055, label, ha="left", va="center", fontsize=24, fontweight="bold")
        ax.text(0.60, y + 0.055, equation, ha="center", va="center", fontsize=33)
        ax.text(0.055, y - 0.065, definition, ha="left", va="center", fontsize=21, color="#4B5563")
        ax.plot([0.045, 0.955], [y - 0.12, y - 0.12], color="#D3D7DB", linewidth=0.9)

    ax.text(
        0.5,
        0.018,
        "$s=e$ (electron) or $i$ (ion);  $(P)$ = training plasma cells.\n"
        r"No log transform: $n_s$ is scaled in linear units.",
        ha="center",
        va="bottom",
        fontsize=19,
        color="#374151",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.03)
    _save(fig, output_dir, "01_preprocessing_equations")


def _plot_cutoff(
    summary: pd.DataFrame,
    case_df: pd.DataFrame,
    density_samples: dict[str, np.ndarray],
    output_dir: Path,
    models: list[str],
) -> None:
    if "ffno" not in models:
        return
    threshold_values = np.asarray([1.0e12, 1.0e13, 1.0e14, 1.0e15], dtype=float)
    cutoff_schemes = CUTOFF_SCHEMES[1:]

    fig, (ax_hist, ax_error) = plt.subplots(
        2,
        1,
        figsize=(12.0, 8.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.35], "hspace": 0.34},
    )

    combined = np.concatenate([density_samples["ne"], density_samples["ni"]])
    data_max = float(np.nanmax(combined))
    lower = 1.0e9
    upper = 1.0e17
    bins = np.geomspace(lower, upper, 41)
    counts, _ = np.histogram(combined, bins=bins)
    percentages = 100.0 * counts.astype(float) / float(combined.size)
    ax_hist.bar(
        bins[:-1],
        percentages,
        width=np.diff(bins),
        align="edge",
        color="#2F6F91",
        edgecolor="white",
        linewidth=0.45,
        alpha=0.9,
        zorder=3,
    )
    for threshold in threshold_values:
        ax_hist.axvline(threshold, color="#4B5563", linestyle="--", linewidth=0.8, alpha=0.75, zorder=2)
    ax_hist.set_xscale("log")
    ax_hist.set_xlim(lower, upper)
    ax_hist.set_yscale("log")
    ax_hist.set_ylim(bottom=1.0e-2)
    ax_hist.set_ylabel("Sample fraction [%]\n(log scale)", fontsize=15)
    ax_hist.tick_params(axis="both", labelsize=13)
    ax_hist.tick_params(axis="x", labelbottom=True)
    ax_hist.grid(axis="y", which="both", alpha=0.22, linewidth=0.5)

    metric = "truth_clip_charge_rel_l2"
    part = case_df[(case_df["model"] == "ffno") & (case_df["scheme"].isin(cutoff_schemes))]
    medians: list[float] = []
    q25: list[float] = []
    q75: list[float] = []
    for xpos, scheme in zip(threshold_values, cutoff_schemes):
        values = 100.0 * part.loc[part["scheme"] == scheme, metric].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        medians.append(float(np.median(values)))
        q25.append(float(np.quantile(values, 0.25)))
        q75.append(float(np.quantile(values, 0.75)))
        offsets = (
            np.geomspace(10.0**-0.035, 10.0**0.035, values.size)
            if values.size > 1
            else np.ones(values.size)
        )
        ax_error.scatter(
            np.full(values.size, xpos) * offsets,
            values,
            s=24,
            color="#9CBBD0",
            alpha=0.65,
            edgecolors="none",
            zorder=2,
        )
    medians_arr = np.asarray(medians)
    for threshold in threshold_values:
        ax_error.axvline(threshold, color="#4B5563", linestyle="--", linewidth=0.8, alpha=0.75, zorder=1)
    ax_error.fill_between(threshold_values, q25, q75, color="#006BA4", alpha=0.16, label="25th–75th percentile")
    ax_error.plot(threshold_values, medians_arr, color="#006BA4", marker="o", markersize=7, linewidth=2.4, label="Median (13 truth fields)", zorder=3)
    for xpos, value in zip(threshold_values, medians_arr):
        ax_error.annotate(
            f"{value:.2f}%",
            (xpos, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=13,
            fontweight="bold",
        )
    ax_error.set_xscale("log")
    ax_error.set_xlim(lower, upper)
    ax_error.set_xlabel(r"Lower density cutoff for $n_e$ and $n_i$ [m$^{-3}$]", fontsize=15)
    ax_error.set_ylabel("Space-charge distortion [%]", fontsize=15)
    ax_error.set_ylim(bottom=0.0)
    ax_error.tick_params(axis="both", labelsize=13)
    ax_error.grid(axis="y", alpha=0.22, linewidth=0.5)
    ax_error.legend(loc="upper left", frameon=False, fontsize=13)

    fig.text(
        0.01,
        0.008,
        r"Error = $100\times \Vert(n_i-n_e)_{cut}-(n_i-n_e)_{original}\Vert_2/\Vert(n_i-n_e)_{original}\Vert_2$. Each dot is one held-out truth case; no surrogate prediction is used.",
        fontsize=10.5,
        color="#444444",
    )
    fig.subplots_adjust(left=0.115, right=0.985, top=0.98, bottom=0.115)
    _save(fig, output_dir, "02_lower_cutoff_tradeoff")


def _write_guide(summary: pd.DataFrame, output_dir: Path, models: list[str], schemes: list[str]) -> None:
    ffno = summary[summary["model"] == "ffno"].set_index("scheme")
    lines = [
        "# GEC-CCP linear-density preprocessing: FFNO",
        "",
        "## 前処理の定義",
        "",
        "密度 ne/ni は対数変換せず、線形値のまま扱う。すべての統計量は学習データだけから求める。",
        "",
        "- A — 平均・標準偏差（プラズマセル）: `(n - mean_plasma) / std_plasma`",
        "- B — 中央値・IQR（プラズマセル）: `(n - median_plasma) / IQR_plasma`",
        "- C — 最小・最大（プラズマセル）: `(n - min_plasma) / (max_plasma - min_plasma)`。0–1へ写像。",
        "- D — 平均・標準偏差（全セル）: `(n - mean_all) / std_all`。プラズマ外部のゼロセルを含む。",
        "- 密度打切り: ne/ni を指定密度未満で置換した後、Aと同じ標準化を行う。",
        "- 固定条件: Te は `log1p + 標準化`、phi は `線形 + 標準化`。",
        "",
        "## 図の読み方",
        "",
        "- `01_affine_scaler_comparison`: FFNOのFull-field density errorのみ。横軸はz-score比ではなく、元の物理空間に戻した13 test caseの絶対誤差率。低いほど良い。",
        "- `02_lower_cutoff_tradeoff`: 上段は全78ケースのプラズマ領域にあるne/niの密度ヒストグラム。下段はカット後真値と未カット真値の空間電荷relative L2 distortionで、surrogate予測は使わない。点は各test truth、線は中央値、帯は25–75 percentile。",
        "- 予測誤差は、打切り後の真値ではなく元の未打切りtest truthに対して計算する。",
        "",
        "## FFNOの絶対評価値",
        "",
        "| 前処理 | 密度場 relative L2 [%] | 壁近傍 relative L2 [%] | Space-charge / density RMS [%] |",
        "|---|---:|---:|---:|",
    ]
    for scheme in schemes:
        if scheme not in ffno.index:
            continue
        row = ffno.loc[scheme]
        lines.append(
            f"| {SCHEME_LABELS[scheme].replace(chr(10), ' ')} "
            f"| {100.0*float(row['median_density_rel_l2_geomean']):.3f} "
            f"| {100.0*float(row['median_boundary_rel_l2_geomean']):.3f} "
            f"| {100.0*float(row['median_charge_error_density_normalized']):.3f} |"
        )
    lines.extend(
        [
            "",
            "## 評価条件",
            "",
            "- Frozen split: train 54 / validation 11 / test 13.",
            "- Model: FFNO, seed 412; checkpoint selection uses validation only.",
            "- Error evaluation: inverse-transformed physical fields against original unclipped test truth.",
        ]
    )
    (output_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return

    indexed = summary.set_index(["model", "scheme"])

    def percent(model: str, scheme: str, metric: str) -> float:
        return 100.0 * float(indexed.loc[(model, scheme), metric])

    lines = [
        "# GEC-CCP linear-density scaling and cutoff ablation",
        "",
        "## 論文・学会用の物理検証",
        "",
        "- [検証論理・数式・一次文献・採用判断](paper_validation/paper_validation_report.md)",
        "- [前処理が学習条件を変える機構](paper_validation/03_scaling_mechanism.svg)",
        "- [同一testケースの対比較と95%区間](paper_validation/04_paired_physical_effects.svg)",
        "- [密度floorの物理妥当性](paper_validation/05_cutoff_physical_validity.svg)",
        "- [robust scalingの3-seed確認](paper_validation/06_multiseed_robust_confirmation.svg)",
        "- [scalerによる学習loss balance](paper_validation/07_training_loss_conditioning.svg)",
        "",
        "## 結論（学会発表用）",
        "",
        (
            "- **全モデル共通の既定値には plasma領域だけで計算した z-score、密度打ち切りなしを推奨する。** "
            "モデル間で順位が変わるため、別の規格化を一般則として採用できない。"
        ),
        (
            f"- FFNOでは robust scaling が密度誤差を {percent('ffno', 'zscore_plasma', 'median_density_rel_l2_geomean'):.3f}%"
            f"から {percent('ffno', 'robust_plasma', 'median_density_rel_l2_geomean'):.3f}%へ低減した。"
            f"DenseMLPでも {percent('global_densemlp', 'zscore_plasma', 'median_density_rel_l2_geomean'):.3f}%"
            f"から {percent('global_densemlp', 'robust_plasma', 'median_density_rel_l2_geomean'):.3f}%へ低減したが、"
            "POD-DeepONetでは逆に悪化した。robustはモデル別チューニング候補であり、共通設定ではない。"
        ),
        (
            "- min-maxはFFNOで大幅に悪化し、全モデルで一貫した利点がない。外部ゼロを統計量に含める"
            "all-cell z-scoreもモデル依存であるため、いずれも既定値にはしない。"
        ),
        (
            f"- $10^{{12}}$ m$^{{-3}}$の下限は真値の空間電荷を {percent('ffno', 'zscore_clip_1e12', 'median_truth_clip_charge_distortion'):.4f}%しか"
            "変えず、負密度を防げるが、予測精度はほぼ改善しない。正値保証が必須な場合だけ使う安全側の下限である。"
        ),
        (
            f"- $10^{{13}}$ m$^{{-3}}$はDenseMLPの密度誤差を"
            f" {percent('global_densemlp', 'zscore_plasma', 'median_density_rel_l2_geomean'):.3f}%から"
            f" {percent('global_densemlp', 'zscore_clip_1e13', 'median_density_rel_l2_geomean'):.3f}%へ下げる一方、"
            f"真値だけで空間電荷を {percent('ffno', 'zscore_clip_1e13', 'median_truth_clip_charge_distortion'):.3f}%変える。"
            "低密度領域そのものを評価対象にする場合は採用しない。"
        ),
        (
            f"- $10^{{14}}$ m$^{{-3}}$は、学習器と無関係な真値打ち切りだけで空間電荷を"
            f" {percent('ffno', 'zscore_clip_1e14', 'median_truth_clip_charge_distortion'):.3f}%変え、"
            "全モデルで境界誤差を大きく悪化させたため棄却する。"
        ),
        "- 以上は固定test 13ケース・model seed 412の比較である。採用前には上位候補だけを複数seedで確認する。",
        "",
        "## 前処理の定義",
        "",
        "- z-score plasma: 学習データのplasma領域だけから平均・標準偏差を求める。",
        "- robust plasma: plasma領域の中央値とIQRで中心化・規格化する。",
        "- min-max plasma: plasma領域の最小値と最大値を0--1へ写像する。",
        "- z-score all cells: plasma外部のゼロも含めて平均・標準偏差を求める。",
        "- floor: 変換前のne/niを指定密度未満で打ち切った後、plasma z-scoreを適用する。",
        "- すべてne/niの物理変換はlinearのまま。Te=log1p+z-score、phi=linear+z-scoreは固定した。",
        "",
        "## Protocol",
        "",
        "- Frozen split: train 54 / validation 11 / test 13.",
        "- Checkpoints selected only on validation.",
        "- ne and ni remain linear; Te is log1p+z-score; phi is linear+z-score.",
        "- Test metrics use the original unclipped physical truth.",
        "- Lower clipping uses the same absolute threshold for ne and ni.",
        "",
        "## Core numbers",
        "",
        "| Model | Scheme | density error [%] | boundary [%] | charge/density [%] | negative ne/ni [%] |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model in models:
        part = summary[summary["model"] == model].set_index("scheme")
        for scheme in schemes:
            if scheme not in part.index:
                continue
            row = part.loc[scheme]
            negative = 50.0 * (
                float(row["median_negative_rate_ne"]) + float(row["median_negative_rate_ni"])
            )
            lines.append(
                f"| {MODEL_LABELS[model]} | {SCHEME_LABELS[scheme].replace(chr(10), ' ')} "
                f"| {100*float(row['median_density_rel_l2_geomean']):.3f} "
                f"| {100*float(row['median_boundary_rel_l2_geomean']):.3f} "
                f"| {100*float(row['median_charge_error_density_normalized']):.3f} "
                f"| {negative:.3f} |"
            )
    lines.extend(
        [
            "",
            "## Reading the figures",
            "",
            "1. `00_decision_summary`: 物理単位へ戻した絶対比較。色付き棒は各パネル内の最小値であり、全指標の総合優勝ではない。",
            "2. `01_affine_scaler_comparison`: plasma z-scoreを100%とした比。100未満は改善、100超は悪化。縦軸は対数。",
            "3. `02_lower_cutoff_tradeoff`: 予測誤差と、真値を打ち切るだけで生じる不可避な物理歪みを同時に読む。",
            "",
            "打ち切りは、密度L2だけでなく低密度精度・境界誤差・空間電荷歪みを同時に満たす場合だけ採用する。",
        ]
    )
    (output_dir / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = _args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    completed: list[tuple[str, str, Path]] = []
    missing: list[str] = []
    for scheme in args.schemes:
        for model in args.models:
            run_dir = _run_dir(args.run_root, scheme, model)
            checkpoint = run_dir / "models" / model / "eval_protocol" / "interp" / "checkpoints" / "meta.json"
            if checkpoint.exists():
                completed.append((scheme, model, run_dir))
            else:
                missing.append(f"{scheme}/{model}")
    if missing and not args.allow_incomplete:
        raise RuntimeError("missing completed runs: " + ", ".join(missing))
    if not completed:
        raise RuntimeError("no completed runs")

    first_dir = completed[0][2]
    first_cfg = _read_yaml(first_dir / "resolved_config.yaml")
    dataset = load_dataset(first_cfg, run_dir=Path("."))
    cases = {str(case["case_id"]): case for case in dataset.cases}
    density_samples = _density_samples(cases)
    first_split = _read_json(
        first_dir / "preprocessing/split/split_interp_v1.json"
    )
    _threshold_coverage(cases, first_split).to_csv(
        output_dir / "threshold_coverage.csv", index=False
    )
    rows: list[dict[str, Any]] = []
    for scheme, model, run_dir in completed:
        cfg = _read_yaml(run_dir / "resolved_config.yaml")
        split = _read_json(run_dir / "preprocessing/split/split_interp_v1.json")
        engine = load_gec_predictor(run_dir, "interp", model, cfg, Path(dataset.geometry_root))
        for case_id in split["test"]:
            case = cases[str(case_id)]
            rows.append(
                _case_metrics(
                    scheme=scheme,
                    model=model,
                    case=case,
                    pred=_predict_case(engine, case, ["ne", "ni"]),
                )
            )
        print(f"evaluated {scheme}/{model}: {len(split['test'])} test cases", flush=True)

    case_df = pd.DataFrame(rows)
    summary = _aggregate(case_df)
    case_df.to_csv(output_dir / "case_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)
    _scaler_rows(args.run_root, args.schemes, args.models).to_csv(
        output_dir / "scaler_parameters.csv", index=False
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "completed": [f"{s}/{m}" for s, m, _ in completed],
                "missing": missing,
                "reference_root": str(REFERENCE_ROOT),
                "evaluation_truth": "original unclipped physical test fields",
                "test_case_count_per_run": 13,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    _style()
    present_models = [m for m in args.models if m in set(summary["model"])]
    present_schemes = [s for s in args.schemes if s in set(summary["scheme"])]
    if set(SCHEMES).issubset(set(present_schemes)):
        _plot_decision(summary, output_dir, present_models)
    if set(SCALER_SCHEMES).issubset(set(present_schemes)):
        _plot_scalers(summary, output_dir, present_models)
        _plot_preprocessing_equations(output_dir)
    if set(CUTOFF_SCHEMES).issubset(set(present_schemes)):
        _plot_cutoff(summary, case_df, density_samples, output_dir, present_models)
    _write_guide(summary, output_dir, present_models, present_schemes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
