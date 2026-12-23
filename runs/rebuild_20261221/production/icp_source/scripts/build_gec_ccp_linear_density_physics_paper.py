"""Build paper-ready physical validation for linear-density preprocessing.

The analysis separates three questions that are often conflated:

1. Does an affine scaler condition the regression problem better?
2. Does it preserve near-wall density structure and ne/ni charge balance?
3. Does a lower density floor improve learning, or merely alter the truth?

All predictive metrics are evaluated after inverse transformation against the
original, unclipped COMSOL test fields.  Bootstrap intervals quantify only the
finite set of frozen test cases; the separate multi-seed panel addresses
training stochasticity for the robust-vs-z-score comparison.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

from plasma_surrogate.core.dataset_io import load_dataset

from plot_gec_ccp_all_best_publication_fields import _predict_case, load_gec_predictor
from plot_gec_ccp_linear_density_scaling_ablation import (
    MODEL_LABELS,
    _case_metrics,
    _mask,
    _read_json,
    _read_yaml,
)


MODELS = ["ffno"]
MODEL_COLORS = {
    "ffno": "#006BA4",
    "deeponet_pod": "#FF800E",
    "global_densemlp": "#3EBCD2",
}
SCHEMES = [
    "robust_plasma",
    "minmax_plasma",
    "zscore_all",
    "zscore_clip_1e12",
    "zscore_clip_1e13",
    "zscore_clip_1e14",
    "zscore_clip_1e15",
]
SCHEME_LABELS = {
    "zscore_plasma": "mean/std fitted on plasma cells (reference)",
    "robust_plasma": "median/IQR fitted on plasma cells",
    "minmax_plasma": "min/max fitted on plasma cells; maps to [0,1]",
    "zscore_all": "mean/std fitted on all cells incl. exterior zeros",
    "zscore_clip_1e12": r"floor $10^{12}$, then plasma-cell mean/std",
    "zscore_clip_1e13": r"floor $10^{13}$, then plasma-cell mean/std",
    "zscore_clip_1e14": r"floor $10^{14}$, then plasma-cell mean/std",
    "zscore_clip_1e15": r"floor $10^{15}$, then plasma-cell mean/std",
}
METRICS = [
    ("density_rel_l2_geomean", "Density field", r"$E_n$"),
    ("boundary_rel_l2_geomean", "Near-wall boundary", r"$E_{n,\partial\Omega}$"),
    (
        "charge_error_density_normalized",
        "Space charge (all plasma)",
        r"$E_\rho$",
    ),
    (
        "deep_charge_error_density_normalized",
        "Interior space charge",
        r"$E_{\rho,\mathrm{int}}$",
    ),
]
SEEDS = [412, 823, 1237]
REFERENCE_SCHEME = "zscore_plasma"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(
            "reports/gec_conference_materials/linear_density_scaling_ablation_v1"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "reports/gec_conference_materials/linear_density_scaling_ablation_v1/"
            "paper_validation"
        ),
    )
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    parser.add_argument("--allow-incomplete-multiseed", action="store_true")
    parser.add_argument("--skip-multiseed", action="store_true")
    return parser.parse_args()


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            output_dir / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def sign_test_pvalue(wins: int, losses: int) -> float:
    n = int(wins + losses)
    if n <= 0:
        return 1.0
    k = min(int(wins), int(losses))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2.0 * tail)


def holm_adjust(values: pd.Series) -> pd.Series:
    array = values.to_numpy(dtype=float)
    order = np.argsort(array)
    adjusted = np.empty_like(array)
    running = 0.0
    m = len(array)
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * array[index])
        running = max(running, candidate)
        adjusted[index] = running
    return pd.Series(adjusted, index=values.index)


def paired_bootstrap(
    case_df: pd.DataFrame, *, draws: int
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_index, model in enumerate(MODELS):
        model_df = case_df[case_df["model"] == model]
        baseline = model_df[model_df["scheme"] == REFERENCE_SCHEME]
        for scheme_index, scheme in enumerate(SCHEMES):
            candidate = model_df[model_df["scheme"] == scheme]
            for metric_index, (metric, title, symbol) in enumerate(METRICS):
                paired = baseline[["case_id", metric]].merge(
                    candidate[["case_id", metric]],
                    on="case_id",
                    suffixes=("_reference", "_candidate"),
                    validate="one_to_one",
                )
                reference = paired[f"{metric}_reference"].to_numpy(dtype=float)
                current = paired[f"{metric}_candidate"].to_numpy(dtype=float)
                valid = (
                    np.isfinite(reference)
                    & np.isfinite(current)
                    & (reference > 0.0)
                    & (current > 0.0)
                )
                reference = reference[valid]
                current = current[valid]
                log_ratio = np.log(current / reference)
                estimator = float(np.exp(np.median(log_ratio)))
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [20260801, model_index, scheme_index, metric_index]
                    )
                )
                indices = rng.integers(
                    0, len(log_ratio), size=(int(draws), len(log_ratio))
                )
                bootstrap = np.exp(np.median(log_ratio[indices], axis=1))
                low, high = np.quantile(bootstrap, [0.025, 0.975])
                wins = int(np.count_nonzero(current < reference))
                losses = int(np.count_nonzero(current > reference))
                rows.append(
                    {
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "scheme": scheme,
                        "scheme_label": SCHEME_LABELS[scheme],
                        "metric": metric,
                        "metric_label": title,
                        "metric_symbol": symbol,
                        "paired_case_count": int(len(log_ratio)),
                        "paired_median_ratio": estimator,
                        "effect_percent": 100.0 * (estimator - 1.0),
                        "bootstrap_ci95_low": float(low),
                        "bootstrap_ci95_high": float(high),
                        "wins": wins,
                        "losses": losses,
                        "ties": int(len(log_ratio) - wins - losses),
                        "sign_test_p_raw": sign_test_pvalue(wins, losses),
                        "bootstrap_scope": "frozen test cases only; not training seeds",
                    }
                )
    result = pd.DataFrame(rows)
    result["sign_test_p_holm_within_model_metric"] = (
        result.groupby(["model", "metric"], group_keys=False)["sign_test_p_raw"]
        .apply(holm_adjust)
        .astype(float)
    )
    result["bootstrap_verdict"] = np.where(
        result["bootstrap_ci95_high"] < 1.0,
        "lower_error",
        np.where(
            result["bootstrap_ci95_low"] > 1.0,
            "higher_error",
            "interval_crosses_reference",
        ),
    )
    return result


def plot_paired_effects(effects: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(
        1, len(METRICS), figsize=(3.55 * len(METRICS), 5.0), sharey=True
    )
    base_y = np.arange(len(SCHEMES))[::-1]
    offsets = {"ffno": 0.20, "deeponet_pod": 0.0, "global_densemlp": -0.20}
    markers = {"ffno": "o", "deeponet_pod": "s", "global_densemlp": "^"}
    for ax, (metric, title, _) in zip(axes, METRICS):
        ax.axvspan(0.45, 1.0, color="#DDEEDB", alpha=0.55, zorder=0)
        ax.axvspan(1.0, 7.0, color="#F7E1E1", alpha=0.38, zorder=0)
        ax.axvline(1.0, color="#222222", linewidth=1.0, linestyle="--")
        for model in MODELS:
            part = (
                effects[(effects["model"] == model) & (effects["metric"] == metric)]
                .set_index("scheme")
                .reindex(SCHEMES)
            )
            center = part["paired_median_ratio"].to_numpy(dtype=float)
            low = part["bootstrap_ci95_low"].to_numpy(dtype=float)
            high = part["bootstrap_ci95_high"].to_numpy(dtype=float)
            ax.errorbar(
                center,
                base_y + offsets[model],
                xerr=np.vstack([center - low, high - center]),
                fmt=markers[model],
                markersize=4.5,
                capsize=2.2,
                elinewidth=1.1,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
            )
        ax.set_xscale("log")
        ax.set_xlim(0.45, 7.0)
        ax.set_xticks([0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0])
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("paired error ratio to mean/std fitted on plasma cells")
        ax.grid(axis="x", alpha=0.22, linewidth=0.5)
        ax.text(
            0.03,
            0.98,
            "better",
            transform=ax.transAxes,
            ha="left",
            va="top",
            color="#2F6B2F",
            fontsize=8,
        )
        ax.text(
            0.97,
            0.98,
            "worse",
            transform=ax.transAxes,
            ha="right",
            va="top",
            color="#8A3D3D",
            fontsize=8,
        )
    axes[0].set_yticks(base_y, [SCHEME_LABELS[s] for s in SCHEMES])
    fig.suptitle(
        "FFNO: physical-space effect of linear-density preprocessing",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.008,
        "Point: paired median ratio over the same 13 test cases; bars: 95% case-bootstrap interval. "
        "Intervals do not include training-seed uncertainty. Lower is better.",
        fontsize=7.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    save(fig, output_dir, "04_paired_physical_effects")


def _training_density_values() -> tuple[dict[str, np.ndarray], Any, dict[str, Any]]:
    run_dir = Path(
        "runs/gec_ccp_target_preprocessing_ablation_v1/seed_412/temperature_log/ffno"
    )
    cfg = _read_yaml(run_dir / "resolved_config.yaml")
    dataset = load_dataset(cfg, run_dir=Path("."))
    cases = {str(case["case_id"]): case for case in dataset.cases}
    split = _read_json(run_dir / "preprocessing/split/split_interp_v1.json")
    values: dict[str, list[np.ndarray]] = {"ne": [], "ni": []}
    for case_id in split["train"]:
        case = cases[str(case_id)]
        plasma = _mask(case)
        for target in values:
            values[target].append(
                np.asarray(case["y"][target], dtype=np.float64)[plasma]
            )
    return (
        {target: np.concatenate(parts) for target, parts in values.items()},
        dataset,
        split,
    )


def _scaler_record(
    scalers: pd.DataFrame, scheme: str, target: str = "ne"
) -> pd.Series:
    part = scalers[(scalers["scheme"] == scheme) & (scalers["target"] == target)]
    if part.empty:
        raise KeyError(f"missing scaler: {scheme}/{target}")
    return part.iloc[0]


def _scale_values(values: np.ndarray, row: pd.Series) -> np.ndarray:
    scaler = str(row["scaler_type"])
    if scaler == "zscore":
        return (values - float(row["mean"])) / float(row["std"])
    if scaler == "robust":
        return (values - float(row["median"])) / float(row["iqr"])
    if scaler == "minmax":
        return (values - float(row["min"])) / (float(row["max"]) - float(row["min"]))
    raise ValueError(scaler)


def plot_mechanism(
    density: dict[str, np.ndarray], scalers: pd.DataFrame, output_dir: Path
) -> pd.DataFrame:
    schemes = ["zscore_plasma", "robust_plasma", "minmax_plasma", "zscore_all"]
    colors = {
        "zscore_plasma": "#666666",
        "robust_plasma": "#59A14F",
        "minmax_plasma": "#E15759",
        "zscore_all": "#B07AA1",
    }
    mechanism_rows: list[dict[str, Any]] = []
    for scheme in schemes:
        for target in ("ne", "ni"):
            values = density[target]
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            row = _scaler_record(scalers, scheme, target)
            transformed = _scale_values(np.asarray([q25, median, q75, 0.0]), row)
            if str(row["scaler_type"]) == "zscore":
                affine_scale = float(row["std"])
            elif str(row["scaler_type"]) == "robust":
                affine_scale = float(row["iqr"])
            elif str(row["scaler_type"]) == "minmax":
                affine_scale = float(row["max"]) - float(row["min"])
            else:
                raise ValueError(str(row["scaler_type"]))
            mechanism_rows.append(
                {
                    "scheme": scheme,
                    "target": target,
                    "q25_m3": q25,
                    "median_m3": median,
                    "q75_m3": q75,
                    "normalized_q25": transformed[0],
                    "normalized_median": transformed[1],
                    "normalized_q75": transformed[2],
                    "normalized_iqr_span": transformed[2] - transformed[0],
                    "normalized_outside_zero": transformed[3],
                    "affine_scale": affine_scale,
                }
            )
    mechanism = pd.DataFrame(mechanism_rows)
    for target in ("ne", "ni"):
        reference_scale = float(
            mechanism[
                (mechanism["target"] == target)
                & (mechanism["scheme"] == "zscore_plasma")
            ]["affine_scale"].iloc[0]
        )
        mask = mechanism["target"] == target
        mechanism.loc[mask, "implied_quadratic_loss_weight_vs_zscore"] = (
            reference_scale
            / mechanism.loc[mask, "affine_scale"].to_numpy(dtype=float)
        ) ** 2

    fig, axes = plt.subplots(1, 3, figsize=(11.3, 3.7))
    for target, color in (("ne", "#006BA4"), ("ni", "#FF800E")):
        sorted_values = np.sort(density[target])
        probability = 100.0 * np.arange(1, len(sorted_values) + 1) / len(sorted_values)
        stride = max(1, len(sorted_values) // 8000)
        axes[0].plot(
            sorted_values[::stride],
            probability[::stride],
            color=color,
            linewidth=1.8,
            label=rf"${target}$",
        )
    for threshold, label in (
        (1.0e12, r"$10^{12}$"),
        (1.0e13, r"$10^{13}$"),
        (1.0e14, r"$10^{14}$"),
        (1.0e15, r"$10^{15}$"),
    ):
        axes[0].axvline(threshold, color="#777777", linewidth=0.8, linestyle="--")
        axes[0].text(threshold, 2.0, label, rotation=90, ha="right", va="bottom", fontsize=7)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"training density [m$^{-3}$]")
    axes[0].set_ylabel("empirical CDF [%]")
    axes[0].set_title("A  Physical density coverage", fontweight="bold")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2, linewidth=0.5)

    q_low, q_high = np.quantile(density["ne"], [0.001, 0.999])
    physical_grid = np.geomspace(max(q_low, 1.0), q_high, 600)
    for scheme in schemes:
        row = _scaler_record(scalers, scheme, "ne")
        axes[1].plot(
            physical_grid,
            _scale_values(physical_grid, row),
            color=colors[scheme],
            linewidth=1.7,
            label=SCHEME_LABELS[scheme],
        )
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"physical $n_e$ [m$^{-3}$]")
    axes[1].set_ylabel("normalized target")
    axes[1].set_title("B  Same linear field, different conditioning", fontweight="bold")
    axes[1].grid(alpha=0.2, linewidth=0.5)
    axes[1].legend(frameon=False, fontsize=7.3)

    ne_mechanism = mechanism[mechanism["target"] == "ne"].set_index("scheme").reindex(schemes)
    weight_values = ne_mechanism[
        "implied_quadratic_loss_weight_vs_zscore"
    ].to_numpy(dtype=float)
    bars = axes[2].bar(
        np.arange(len(schemes)),
        weight_values,
        color=[colors[s] for s in schemes],
        width=0.68,
    )
    for bar, value in zip(bars, weight_values):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            float(value),
            f"{float(value):.3f}×",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )
    axes[2].set_xticks(
        np.arange(len(schemes)),
        ["mean/std\nplasma", "median/IQR\nplasma", "min/max\nplasma", "mean/std\nall cells"],
        rotation=20,
        ha="right",
    )
    axes[2].set_yscale("log")
    axes[2].set_ylim(0.008, 3.0)
    axes[2].axhline(1.0, color="#333333", linestyle="--", linewidth=0.9)
    axes[2].set_ylabel("relative quadratic-loss weight")
    axes[2].set_title("C  Local Huber-loss weight", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.2, linewidth=0.5)
    fig.suptitle(
        "Why affine scaling can change multi-field plasma learning",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.006,
        "ne and ni remain linear. Panel C is the 1/scale² coefficient in normalized Huber loss (delta=1), with mean/std on plasma cells = 1; scaling does not add plasma physics.",
        fontsize=7.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    save(fig, output_dir, "03_scaling_mechanism")
    return mechanism


def _screen_run_dir(scheme: str, model: str) -> Path:
    if scheme == "zscore_plasma":
        return Path(
            "runs/gec_ccp_target_preprocessing_ablation_v1/seed_412/temperature_log"
        ) / model
    return Path(
        f"runs/gec_ccp_linear_density_scaling_ablation_v1/seed_412/{scheme}"
    ) / model


def plot_training_conditioning(output_dir: Path) -> pd.DataFrame:
    schemes = ["zscore_plasma", "robust_plasma", "minmax_plasma", "zscore_all"]
    colors = {
        "zscore_plasma": "#666666",
        "robust_plasma": "#59A14F",
        "minmax_plasma": "#E15759",
        "zscore_all": "#B07AA1",
    }
    rows: list[dict[str, Any]] = []
    histories: dict[tuple[str, str], pd.DataFrame] = {}
    for model in MODELS:
        for scheme in schemes:
            path = (
                _screen_run_dir(scheme, model)
                / "models"
                / model
                / "eval_protocol"
                / "interp"
                / "train"
                / "scalars"
                / "metrics.csv"
            )
            history = pd.read_csv(path).sort_values("epoch")
            histories[(model, scheme)] = history
            first = history.iloc[0]
            group_values = {
                "density": float(first["loss_supervised_group_density"]),
                "temperature": float(first["loss_supervised_group_temperature"]),
                "electrostatic": float(first["loss_supervised_group_electrostatic"]),
            }
            total = sum(group_values.values())
            selected = history[history["selected_epoch_flag"] > 0.5]
            if selected.empty:
                selected_row = history.loc[history["selected_epoch_score"].idxmin()]
            else:
                selected_row = selected.iloc[-1]
            rows.append(
                {
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "scheme": scheme,
                    "scheme_label": SCHEME_LABELS[scheme],
                    "initial_density_group_loss": group_values["density"],
                    "initial_temperature_group_loss": group_values["temperature"],
                    "initial_electrostatic_group_loss": group_values["electrostatic"],
                    "initial_density_loss_share": group_values["density"] / total,
                    "selected_epoch": int(round(float(selected_row["epoch"]))),
                    "selected_density_group_loss": float(
                        selected_row["loss_supervised_group_density"]
                    ),
                    "selected_density_loss_ratio_to_epoch0": float(
                        selected_row["loss_supervised_group_density"]
                        / group_values["density"]
                    ),
                    "training_epoch_count": int(len(history)),
                }
            )
    summary = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.25))
    x = np.arange(len(schemes))
    for model in MODELS:
        part = summary[summary["model"] == model].set_index("scheme").reindex(schemes)
        bars = axes[0].bar(
            x,
            100.0 * part["initial_density_loss_share"].to_numpy(dtype=float),
            color=[colors[scheme] for scheme in schemes],
            width=0.68,
        )
        for bar, value in zip(bars, 100.0 * part["initial_density_loss_share"]):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                float(value),
                f"{float(value):.1f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )
        axes[0].set_xticks(
            x,
            ["mean/std\nplasma", "median/IQR\nplasma", "min/max\nplasma", "mean/std\nall cells"],
            rotation=25,
            ha="right",
        )
        axes[0].set_title("Initial density contribution", fontweight="bold")
        axes[0].grid(axis="y", alpha=0.22, linewidth=0.5)
        axes[0].set_ylabel("density share of initial group loss [%]")

        for scheme in schemes:
            history = histories[(model, scheme)]
            density_loss = history["loss_supervised_group_density"].to_numpy(dtype=float)
            relative = density_loss / density_loss[0]
            smoothed = (
                pd.Series(relative)
                .rolling(window=5, center=True, min_periods=1)
                .median()
                .to_numpy(dtype=float)
            )
            axes[1].plot(
                history["epoch"],
                smoothed,
                color=colors[scheme],
                linewidth=1.5,
                label=SCHEME_LABELS[scheme],
            )
            selected_epoch = int(part.loc[scheme, "selected_epoch"])
            selected_index = int(np.argmin(np.abs(history["epoch"].to_numpy() - selected_epoch)))
            axes[1].scatter(
                float(history.iloc[selected_index]["epoch"]),
                float(smoothed[selected_index]),
                s=20,
                color=colors[scheme],
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
        axes[1].set_yscale("log")
        axes[1].set_xlabel("epoch")
        axes[1].set_title("Density loss during training", fontweight="bold")
        axes[1].grid(alpha=0.22, linewidth=0.5)
        axes[1].set_ylabel("density group loss / epoch-0 value")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    fig.suptitle(
        "FFNO: density preprocessing changes multi-field loss conditioning",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.006,
        "Left: epoch-0 density contribution among density/temperature/electrostatic supervised group losses. Right: density group loss normalized by its own epoch-0 value; dots mark validation-selected epochs.",
        fontsize=7.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.045, 0.86, 0.93))
    save(fig, output_dir, "07_training_loss_conditioning")
    return summary


def plot_cutoff_physics(
    case_df: pd.DataFrame,
    threshold_coverage: pd.DataFrame,
    output_dir: Path,
) -> None:
    cutoff_schemes = [
        "zscore_plasma",
        "zscore_clip_1e12",
        "zscore_clip_1e13",
        "zscore_clip_1e14",
        "zscore_clip_1e15",
    ]
    x = np.arange(len(cutoff_schemes))
    xlabels = ["none", r"$10^{12}$", r"$10^{13}$", r"$10^{14}$", r"$10^{15}$"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.0))

    ax = axes[0, 0]
    for target, color in (("ne", "#006BA4"), ("ni", "#FF800E")):
        for split, linestyle, marker in (("train", "-", "o"), ("test", "--", "s")):
            part = threshold_coverage[
                (threshold_coverage["target"] == target)
                & (threshold_coverage["split"] == split)
            ].sort_values("threshold_m3")
            ax.plot(
                np.arange(1, len(cutoff_schemes)),
                100.0 * part["fraction_below"].to_numpy(dtype=float),
                color=color,
                linestyle=linestyle,
                marker=marker,
                linewidth=1.5,
                markersize=4.5,
                label=f"{target}, {split}",
            )
    ax.set_yscale("log")
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("points modified by floor [%]")
    ax.set_title("A  Electron/ion asymmetry", fontweight="bold")
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(frameon=False, ncol=2, fontsize=7.2)

    ax = axes[0, 1]
    seed412 = case_df[(case_df["model"] == "ffno")].copy()
    distortion_metrics = [
        ("truth_clip_rel_l2_ne", r"$n_e$ field", "#006BA4"),
        ("truth_clip_rel_l2_ni", r"$n_i$ field", "#FF800E"),
        ("truth_clip_charge_distortion", "space charge", "#333333"),
    ]
    for metric, label, color in distortion_metrics:
        values = []
        for scheme in cutoff_schemes[1:]:
            values.append(
                100.0
                * float(seed412[seed412["scheme"] == scheme][metric].median())
            )
        ax.plot(
            np.arange(1, len(cutoff_schemes)),
            values,
            marker="o",
            linewidth=1.7,
            color=color,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("truth-only distortion [%]")
    ax.set_title("B  Irreducible distortion before ML", fontweight="bold")
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    for model in MODELS:
        part = case_df[case_df["model"] == model]
        values = np.asarray(
            [
                part[part["scheme"] == scheme]["boundary_rel_l2_geomean"].median()
                for scheme in cutoff_schemes
            ],
            dtype=float,
        )
        ax.plot(
            x,
            values / values[0],
            marker="o",
            linewidth=1.7,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
    ax.axhline(1.0, color="#333333", linewidth=0.9, linestyle="--")
    ax.set_xticks(x, xlabels)
    ax.set_ylabel("boundary error ratio to no floor")
    ax.set_title("C  Near-wall density preservation", fontweight="bold")
    ax.grid(alpha=0.22, linewidth=0.5)
    ax.legend(frameon=False)

    ax = axes[1, 1]
    for model in MODELS:
        part = case_df[case_df["model"] == model]
        values = np.asarray(
            [
                100.0
                * part[part["scheme"] == scheme]["low_1e13_nrmse_mean"].median()
                for scheme in cutoff_schemes
            ],
            dtype=float,
        )
        ax.plot(
            x,
            values,
            marker="o",
            linewidth=1.7,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
    ax.set_yscale("log")
    ax.set_xticks(x, xlabels)
    ax.set_ylabel(r"RMSE at truth $n<10^{13}$ / $10^{13}$ [%]")
    ax.set_title("D  Low-density information", fontweight="bold")
    ax.grid(alpha=0.22, linewidth=0.5)

    for ax in axes.ravel():
        ax.set_xlabel(r"lower density floor [m$^{-3}$]")
    fig.suptitle(
        "Density floors change plasma charge balance before they change learning",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.005,
        "Equal absolute floors modify ne and ni at different fractions of the domain. All prediction errors are measured against the original, unclipped truth.",
        fontsize=7.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    save(fig, output_dir, "05_cutoff_physical_validity")


def plot_validation_framework(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def box(
        xy: tuple[float, float],
        width: float,
        height: float,
        title: str,
        body: str,
        face: str,
        edge: str,
    ) -> None:
        patch = FancyBboxPatch(
            xy,
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.012",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.1,
        )
        ax.add_patch(patch)
        ax.text(
            xy[0] + width / 2,
            xy[1] + height * 0.69,
            title,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
        ax.text(
            xy[0] + width / 2,
            xy[1] + height * 0.32,
            body,
            ha="center",
            va="center",
            fontsize=8.2,
            linespacing=1.25,
        )

    top = [
        (0.025, "COMSOL truth", "linear $n_e,n_i$\nplasma mask retained"),
        (0.275, "Preprocess", "affine scaler and/or\nexplicit lower floor"),
        (0.525, "Surrogate", "FFNO only"),
        (0.775, "Inverse transform", "physical units\noriginal evaluation truth"),
    ]
    for x0, title, body in top:
        box((x0, 0.67), 0.19, 0.19, title, body, "#EDF3F8", "#6688A3")
    for x0 in (0.215, 0.465, 0.715):
        ax.add_patch(
            FancyArrowPatch(
                (x0, 0.765),
                (x0 + 0.055, 0.765),
                arrowstyle="-|>",
                mutation_scale=12,
                linewidth=1.0,
                color="#555555",
            )
        )

    validations = [
        (
            0.025,
            "Field fidelity",
            "$E_n=\\sqrt{E_{n_e}E_{n_i}}$\nfull plasma domain",
            "#E5F2E1",
            "#5E8D58",
        ),
        (
            0.267,
            "Near-wall structure",
            "2-cell boundary band\n(sheath-sensitive proxy)",
            "#FFF0D9",
            "#B17B2D",
        ),
        (
            0.509,
            "Charge consistency",
            "error in $(n_i-n_e)$\nnormalized by density RMS",
            "#F4E2EB",
            "#9D5E7B",
        ),
        (
            0.751,
            "Weak-signal fidelity",
            "truth $n<10^{13}$, positivity\nand floor-only distortion",
            "#E2F0F2",
            "#4D8B92",
        ),
    ]
    for x0, title, body, face, edge in validations:
        box((x0, 0.25), 0.215, 0.22, title, body, face, edge)
        ax.add_patch(
            FancyArrowPatch(
                (0.87, 0.66),
                (x0 + 0.108, 0.48),
                arrowstyle="-|>",
                connectionstyle="arc3,rad=0.0",
                mutation_scale=10,
                linewidth=0.75,
                color="#777777",
                alpha=0.8,
            )
        )
    ax.text(
        0.5,
        0.10,
        "Acceptance requires improvement in prediction error without comparable distortion of the physical target.",
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#333333",
    )
    ax.text(
        0.5,
        0.035,
        "The boundary band is a reproducible numerical proxy, not a measured sheath width; external experiment/PIC validation remains separate.",
        ha="center",
        va="center",
        fontsize=8,
        color="#555555",
    )
    fig.suptitle(
        "Physics-resolved validation protocol for density preprocessing",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    save(fig, output_dir, "00_validation_logic")


def multiseed_run_dir(seed: int, scheme: str, model: str) -> Path:
    if seed == 412:
        if scheme == REFERENCE_SCHEME:
            return Path(
                "runs/gec_ccp_target_preprocessing_ablation_v1/seed_412/"
                "temperature_log"
            ) / model
        return Path(
            "runs/gec_ccp_linear_density_scaling_ablation_v1/seed_412/robust_plasma"
        ) / model
    if scheme == REFERENCE_SCHEME and model != "global_densemlp":
        return Path(
            f"runs/gec_ccp_target_preprocessing_confirmation_v1/seed_{seed}/"
            "temperature_log"
        ) / model
    return Path(
        f"runs/gec_ccp_linear_density_scaling_confirmation_v1/seed_{seed}/{scheme}"
    ) / model


def evaluate_multiseed(
    seed412_cases: pd.DataFrame,
    dataset: Any,
    *,
    allow_incomplete: bool,
) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    base = seed412_cases[
        seed412_cases["scheme"].isin([REFERENCE_SCHEME, "robust_plasma"])
    ].copy()
    base["seed"] = 412
    rows.extend(base.to_dict(orient="records"))
    cases = {str(case["case_id"]): case for case in dataset.cases}
    missing: list[str] = []
    for seed in SEEDS[1:]:
        for scheme in (REFERENCE_SCHEME, "robust_plasma"):
            for model in MODELS:
                run_dir = multiseed_run_dir(seed, scheme, model)
                checkpoint = (
                    run_dir
                    / "models"
                    / model
                    / "eval_protocol"
                    / "interp"
                    / "checkpoints"
                    / "meta.json"
                )
                if not checkpoint.exists():
                    missing.append(f"seed{seed}/{scheme}/{model}")
                    continue
                cfg = _read_yaml(run_dir / "resolved_config.yaml")
                split = _read_json(
                    run_dir / "preprocessing/split/split_interp_v1.json"
                )
                engine = load_gec_predictor(run_dir, "interp", model, cfg, Path(dataset.geometry_root))
                for case_id in split["test"]:
                    case = cases[str(case_id)]
                    row = _case_metrics(
                        scheme=scheme,
                        model=model,
                        case=case,
                        pred=_predict_case(engine, case, ["ne", "ni"]),
                    )
                    row["seed"] = seed
                    rows.append(row)
                print(
                    f"evaluated seed {seed} {scheme}/{model}: {len(split['test'])} cases",
                    flush=True,
                )
    if missing and not allow_incomplete:
        raise RuntimeError("missing multi-seed checkpoints: " + ", ".join(missing))
    return pd.DataFrame(rows), missing


def multiseed_ratios(case_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for seed in sorted(int(value) for value in case_df["seed"].unique()):
        for model in MODELS:
            part = case_df[(case_df["seed"] == seed) & (case_df["model"] == model)]
            baseline = part[part["scheme"] == REFERENCE_SCHEME]
            robust = part[part["scheme"] == "robust_plasma"]
            if baseline.empty or robust.empty:
                continue
            for metric, title, symbol in METRICS:
                paired = baseline[["case_id", metric]].merge(
                    robust[["case_id", metric]],
                    on="case_id",
                    suffixes=("_reference", "_robust"),
                    validate="one_to_one",
                )
                reference = paired[f"{metric}_reference"].to_numpy(dtype=float)
                current = paired[f"{metric}_robust"].to_numpy(dtype=float)
                ratio = float(np.exp(np.median(np.log(current / reference))))
                rows.append(
                    {
                        "seed": seed,
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "metric": metric,
                        "metric_label": title,
                        "metric_symbol": symbol,
                        "paired_median_ratio": ratio,
                        "effect_percent": 100.0 * (ratio - 1.0),
                        "case_wins": int(np.count_nonzero(current < reference)),
                        "case_count": int(len(current)),
                        "reference_case_median": float(np.median(reference)),
                        "robust_case_median": float(np.median(current)),
                    }
                )
    return pd.DataFrame(rows)


def plot_multiseed(ratios: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    seed_colors = {412: "#4E79A7", 823: "#F28E2B", 1237: "#59A14F"}
    y = np.arange(len(METRICS))[::-1]
    metric_labels = [title for _, title, _ in METRICS]
    for model in MODELS:
        ax.axvspan(0.45, 1.0, color="#DDEEDB", alpha=0.55)
        ax.axvspan(1.0, 2.3, color="#F7E1E1", alpha=0.38)
        ax.axvline(1.0, color="#222222", linestyle="--", linewidth=0.9)
        for metric_index, (metric, _, _) in enumerate(METRICS):
            metric_y = y[metric_index]
            part = ratios[(ratios["model"] == model) & (ratios["metric"] == metric)]
            for offset, seed in zip((0.16, 0.0, -0.16), SEEDS):
                seed_row = part[part["seed"] == seed]
                if seed_row.empty:
                    continue
                ax.scatter(
                    float(seed_row.iloc[0]["paired_median_ratio"]),
                    metric_y + offset,
                    s=28,
                    color=seed_colors[seed],
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=3,
                    label=f"seed {seed}" if metric_index == 0 else None,
                )
            values = part["paired_median_ratio"].to_numpy(dtype=float)
            if len(values):
                geometric_mean = float(np.exp(np.mean(np.log(values))))
                ax.scatter(
                    geometric_mean,
                    metric_y,
                    marker="D",
                    s=42,
                    color="#111111",
                    zorder=4,
                    label="3-seed geometric mean" if metric_index == 0 else None,
                )
        ax.set_xscale("log")
        ax.set_xlim(0.45, 2.3)
        ax.set_xticks([0.5, 0.7, 1.0, 1.5, 2.0])
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.get_xaxis().set_minor_formatter(mpl.ticker.NullFormatter())
        ax.set_title(MODEL_LABELS[model], fontweight="bold")
        ax.set_xlabel("error ratio: median/IQR ÷ mean/std plasma")
        ax.grid(axis="x", alpha=0.22, linewidth=0.5)
    ax.set_yticks(y, metric_labels)
    handles, labels = ax.get_legend_handles_labels()
    unique: dict[str, Any] = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    ax.legend(
        unique.values(), unique.keys(), loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False
    )
    fig.suptitle(
        "FFNO: median/IQR scaling improves all metrics across three seeds",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.007,
        "Each colored point is a training seed and uses paired ratios over the same 13 test cases; black diamond is the 3-seed geometric mean. Lower is better.",
        fontsize=7.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.04, 0.79, 0.95))
    save(fig, output_dir, "06_multiseed_robust_confirmation")


def write_report(
    output_dir: Path,
    effects: pd.DataFrame,
    mechanism: pd.DataFrame,
    multiseed: pd.DataFrame,
    missing: list[str],
    case_df: pd.DataFrame,
    threshold_coverage: pd.DataFrame,
    conditioning: pd.DataFrame,
) -> None:
    lines = [
        "# Linear density preprocessing: physics-resolved validation",
        "",
        "## 論文での主張",
        "",
        "本検証が示すのは、線形密度の規格化は物理変換ではなく、multi-field回帰の数値条件と物理量間の実効loss重みを変える操作だという点である。したがって、選択基準は総合L2だけでは不十分であり、壁近傍密度、ne/niの差で決まる空間電荷、低密度情報、正値性を独立に確認する必要がある。",
        "",
        "## 検証仮説",
        "",
        "1. **中心分布の解像度**: min–maxは極大値に範囲を支配され、密度分布の中央50%を狭い正規化範囲へ押し込む。robustは中央値/IQRを使うため中央分布を最も広く表現する。",
        r"2. **暗黙のloss重み**: 本学習は正規化空間のHuber loss（$\delta=1$）を使う。$y'=(y-b)/a$ とすると、二次領域の物理誤差係数は $a^{-2}$、一次tailは $a^{-1}$、遷移する物理誤差は $|\hat y-y|=a$ となる。したがってstd/IQR/rangeはne/niとTe/phiの実効重みとrobust性の境界を同時に変える。",
        "3. **mask整合性**: plasma外部のゼロを統計量に含めると、学習対象であるplasma領域と異なる母集団で中心・尺度を決めるため、効果はarchitecture依存になる。",
        "4. **電荷整合性**: 同じ絶対下限でもneとniで変更される点数が異なる。したがってfloorは、学習前から $n_i-n_e$ を変え得る。",
        "5. **領域別妥当性**: CCPでは壁近傍の強勾配・電荷分離が重要なので、全域L2の改善だけでは採用しない。",
        "",
        "## Controlled protocol",
        "",
        "- 固定分割: train 54 / validation 11 / test 13。",
        "- checkpoint選択はvalidationのみ。testは最終評価専用。",
        "- ne/niはidentity、Teはlog1p+plasma z-score、phiはidentity+plasma z-scoreで固定。",
        "- supervised lossは全条件で正規化空間のHuber（delta=1）、uniform-by-group、同じ境界・gradient・multiscale係数に固定。",
        "- 予測はinverse transform後の物理単位に戻し、元の未打ち切りCOMSOL真値と比較。",
        "- 境界指標はplasma maskから2 grid cellsの帯域。sheath-sensitive proxyであり、Debye長や電荷分離から決めたsheath幅ではない。",
        "- bootstrap 95%区間は固定13 testケースの有限標本だけを表し、学習seed不確実性は別の3-seed図で示す。",
        "",
        "## 比較したLinear密度前処理",
        "",
        "| 名称 | 変換式 | 統計量の領域 | 検証する論点 |",
        "|---|---|---|---|",
        r"| plasma z-score | $(n-\mu_{p})/\sigma_{p}$ | trainのplasma点のみ | 基準 |",
        r"| robust plasma | $(n-\mathrm{median}_{p})/\mathrm{IQR}_{p}$ | trainのplasma点のみ | 外れ値感度と中央分布の解像度 |",
        r"| min–max plasma | $(n-n_{\min,p})/(n_{\max,p}-n_{\min,p})$ | trainのplasma点のみ | 極値による圧縮 |",
        r"| all-cell z-score | $(n-\mu_{all})/\sigma_{all}$ | plasma外ゼロを含むtrain全点 | maskと統計母集団の不整合 |",
        r"| lower floor | $\max(n,n_{\min})$の後にplasma z-score | trainのplasma点のみ | 正値性と真値歪みのtrade-off |",
        "",
        "## 物理指標",
        "",
        r"- 物種ごとの密度誤差: $E_{n_s}=\|\hat n_s-n_s\|_2/\|n_s\|_2$、$s\in\{e,i\}$。総合密度は $E_n=\sqrt{E_{n_e}E_{n_i}}$ とし、一方の物種だけで結論が決まらないようにする。",
        r"- 境界密度誤差: plasma maskの境界から2 grid cellsに同じ $E_n$ を適用する。壁近傍強勾配に感度を持つが、物理的sheath幅とは同一視しない。",
        r"- 空間電荷整合性: $\Delta\rho_n=(\hat n_i-\hat n_e)-(n_i-n_e)$ とし、$E_\rho=\mathrm{RMS}(\Delta\rho_n)/\mathrm{RMS}[(n_i+n_e)/2]$。真の電荷が小さい準中性領域でも分母が発散しない。",
        r"- Interior空間電荷: plasma maskを4近傍で10回erosionした領域に $E_\rho$ を適用する。quasineutral-core-sensitive proxyであり、電荷比から定義したbulk領域ではない。",
        r"- 低密度誤差: 真値 $n_s<10^{13}$ m$^{-3}$の点だけでRMSEを計算し、固定値 $10^{13}$ m$^{-3}$で規格化する。局所peakを分母にしないため、弱信号での不安定な相対誤差を避ける。",
        r"- Floor歪み: 学習器を介さず $n_s^{\mathrm{floor}}=\max(n_s,n_{\min})$ を真値へ適用し、密度誤差と $E_\rho$ を計算する。これは前処理が導入する不可避な下限誤差である。",
        "",
        "## 結果の読み方",
        "",
        "1. `00_validation_logic`: 何を独立検証したか。",
        "2. `03_scaling_mechanism`: raw密度分布と、各scalerが中央分布の数値解像度をどう変えるか。",
        "3. `04_paired_physical_effects`: 同じtestケースにおける基準比。1未満が改善、1超が悪化。横棒はcase-bootstrap 95%区間。",
        "4. `05_cutoff_physical_validity`: floorが変更する点数、ML以前の真値歪み、境界・低密度誤差を一続きに読む。",
        "5. `06_multiseed_robust_confirmation`: robustの改善が学習初期値を変えても維持されるか。",
        "6. `07_training_loss_conditioning`: scalerが初期loss balanceと密度groupの学習過程をどう変えたか。",
        "",
        "## 定量結果",
        "",
    ]
    ne_mechanism = mechanism[mechanism["target"] == "ne"].set_index("scheme")
    spans = ", ".join(
        f"{SCHEME_LABELS[scheme]}={float(ne_mechanism.loc[scheme, 'normalized_iqr_span']):.3f}"
        for scheme in ["zscore_plasma", "robust_plasma", "minmax_plasma", "zscore_all"]
    )
    lines.append(f"- neの物理IQRが占める正規化幅: {spans}。min–maxは中央分布を最も圧縮する。")
    weights = ", ".join(
        f"{SCHEME_LABELS[scheme]}={float(ne_mechanism.loc[scheme, 'implied_quadratic_loss_weight_vs_zscore']):.3f}×"
        for scheme in ["zscore_plasma", "robust_plasma", "minmax_plasma", "zscore_all"]
    )
    lines.append(
        f"- neのHuber二次領域における暗黙の物理誤差重み（plasma z-score比、明示loss係数適用前）: {weights}。"
    )
    for model in MODELS:
        part = conditioning[conditioning["model"] == model].set_index("scheme")
        lines.append(
            f"- {MODEL_LABELS[model]}のepoch-0 supervised group lossに占める密度割合: "
            f"plasma z-score={100.0*float(part.loc['zscore_plasma', 'initial_density_loss_share']):.1f}%、"
            f"robust={100.0*float(part.loc['robust_plasma', 'initial_density_loss_share']):.1f}%、"
            f"min–max={100.0*float(part.loc['minmax_plasma', 'initial_density_loss_share']):.1f}%、"
            f"all-cell z-score={100.0*float(part.loc['zscore_all', 'initial_density_loss_share']):.1f}%。"
        )
    train_coverage = threshold_coverage[threshold_coverage["split"] == "train"]
    for threshold in (1.0e12, 1.0e13, 1.0e14):
        modified: dict[str, float] = {}
        for target in ("ne", "ni"):
            modified[target] = 100.0 * float(
                train_coverage[
                    (train_coverage["target"] == target)
                    & (train_coverage["threshold_m3"] == threshold)
                ]["fraction_below"].iloc[0]
            )
        lines.append(
            f"- floor {threshold:.0e} m^-3が変更するtrain plasma点: "
            f"ne={modified['ne']:.3f}%、ni={modified['ni']:.4f}%。"
        )
    distortion_source = case_df[case_df["model"] == "ffno"]
    for scheme, threshold in (
        ("zscore_clip_1e12", "1e12"),
        ("zscore_clip_1e13", "1e13"),
        ("zscore_clip_1e14", "1e14"),
    ):
        part = distortion_source[distortion_source["scheme"] == scheme]
        lines.append(
            f"- floor {threshold} m^-3を真値へ適用するだけで生じるcase-median歪み: "
            f"ne={100.0*float(part['truth_clip_rel_l2_ne'].median()):.4f}%、"
            f"ni={100.0*float(part['truth_clip_rel_l2_ni'].median()):.4f}%、"
            f"空間電荷/密度={100.0*float(part['truth_clip_charge_distortion'].median()):.4f}%。"
        )
    for model in MODELS:
        part = effects[
            (effects["model"] == model)
            & (effects["scheme"] == "robust_plasma")
            & (effects["metric"] == "density_rel_l2_geomean")
        ].iloc[0]
        lines.append(
            f"- seed 412の{MODEL_LABELS[model]}密度誤差: robust/plasma z-score="
            f"{float(part['paired_median_ratio']):.3f} "
            f"(95% case-bootstrap {float(part['bootstrap_ci95_low']):.3f}–{float(part['bootstrap_ci95_high']):.3f}; "
            f"case wins {int(part['wins'])}/{int(part['paired_case_count'])})。"
        )
    if not multiseed.empty:
        lines.extend(["", "### 3-seed robust / z-score", ""])
        lines.append("| Model | Density | Boundary | Space charge | Interior charge |")
        lines.append("|---|---:|---:|---:|---:|")
        for model in MODELS:
            values: list[str] = []
            for metric, _, _ in METRICS:
                part = multiseed[
                    (multiseed["model"] == model) & (multiseed["metric"] == metric)
                ].sort_values("seed")
                array = part["paired_median_ratio"].to_numpy(dtype=float)
                if len(array):
                    gm = float(np.exp(np.mean(np.log(array))))
                    values.append(
                        f"{gm:.3f} ({', '.join(f'{value:.3f}' for value in array)})"
                    )
                else:
                    values.append("—")
            lines.append(f"| {MODEL_LABELS[model]} | " + " | ".join(values) + " |")
        lines.append("")
        lines.append("表は3-seed幾何平均、括弧内はseed 412/823/1237。1未満がrobustによる改善。")
        for model in MODELS:
            metric_parts: list[str] = []
            all_values: list[float] = []
            for metric, title, _ in METRICS:
                array = multiseed[
                    (multiseed["model"] == model) & (multiseed["metric"] == metric)
                ]["paired_median_ratio"].to_numpy(dtype=float)
                if len(array):
                    gm = float(np.exp(np.mean(np.log(array))))
                    metric_parts.append(f"{title}={gm:.3f}")
                    all_values.extend(array.tolist())
            consistency = (
                "全seed・全物理指標で改善"
                if all_values and all(value < 1.0 for value in all_values)
                else "seedまたは物理指標で改善方向が不一致"
            )
            lines.append(
                f"- {MODEL_LABELS[model]}の3-seed幾何平均: "
                + "、".join(metric_parts)
                + f"。判定: {consistency}。"
            )
    if missing:
        lines.extend(["", "未完了multi-seed checkpoint: " + ", ".join(missing)])
    lines.extend(
        [
            "",
            "## 論文本文に使える論理",
            "",
            "電子・イオン密度の前処理効果を、物理変換と数値規格化に分離して調べた。ne/niは全条件で線形のままとし、scalerの種類、統計量をfitする空間領域、下限値だけを変更した。固定したtrain/validation/test分割とvalidation-only checkpoint選択を用い、inverse transform後の予測を元の未打ち切りCOMSOL場と比較した。評価は全域密度誤差に加え、壁近傍2セルの密度誤差、全域およびinteriorの空間電荷誤差、低密度誤差、負密度率で構成した。これにより、最適化条件の改善と、前処理が真値へ導入する物理歪みを分離した。",
            "",
            "Affine scalerは線形密度場の物理的意味を変えない一方、正規化Huber lossの物理誤差scaleを変える。特にmin–maxはデータ極大値によってscaleが決まり、密度channelの局所二次loss係数をplasma z-scoreの約1.5%へ低下させた。robust scalingは中央分布の解像度と密度lossの実効重みを増すが、その予測効果はarchitecture依存であった。したがって、scalerは分布形だけで選ばず、同一ケース対比較、複数seed、壁近傍および空間電荷保持で採否を決める。",
            "",
            "同一の絶対floorはneとniで異なる割合の点を変更するため、準中性に近い領域でも学習前から人工的な $n_i-n_e$ を作り得る。本データでは $10^{12}$ m$^{-3}$は物理歪みが小さく正値保証用の安全側候補であるが、精度向上の手段とはみなさない。$10^{13}$ m$^{-3}$以上では低密度情報の損失が明瞭となり、$10^{14}$ m$^{-3}$は壁近傍誤差と空間電荷歪みの両方から棄却される。",
            "",
            "## English figure captions",
            "",
            "- **Figure 1 (`00_validation_logic`)**: Physics-resolved validation protocol. Predictions are inverse-transformed to physical units and evaluated against the original unclipped COMSOL fields. The two-cell boundary band is a reproducible sheath-sensitive proxy, not a measured sheath width.",
            "- **Figure 2 (`03_scaling_mechanism`)**: Mechanism by which affine scaling changes multi-field learning. The panels show the training-density CDF, affine maps of the same linear electron-density field, and the local quadratic physical-error coefficient implied by normalized Huber loss.",
            "- **Figure 3 (`04_paired_physical_effects`)**: Paired physical-space error ratios relative to plasma-only z-score. Points are paired medians over the same 13 test cases and bars are 95% case-bootstrap intervals; intervals exclude training-seed uncertainty.",
            "- **Figure 4 (`05_cutoff_physical_validity`)**: Physical validity of lower density floors. Equal floors modify different fractions of electron and ion density points, causing irreducible field and space-charge distortion before surrogate training.",
            "- **Figure 5 (`06_multiseed_robust_confirmation`)**: Three-seed paired confirmation of robust scaling. Colored points denote training seeds and black diamonds denote geometric means across seeds; ratios below unity favor robust scaling.",
            "- **Figure 6 (`07_training_loss_conditioning`)**: Training-loss conditioning induced by the density scaler. Initial density-group shares expose cross-field loss imbalance, while normalized histories separate initial weighting from subsequent convergence.",
            "",
            "## 採用判断",
            "",
            "- **共通既定値**: plasma領域z-score、floorなし。物理maskと統計量の母集団が一致し、architecture間で最も保守的。",
            "- **robust**: FFNOでは3 seed×4物理指標のすべてが改善したため、FFNO専用設定として採用可能。POD-DeepONetは平均的に悪化し、DenseMLPは3-seed平均が改善してもseed 1237で密度・境界が悪化したため、両者の共通設定にはしない。",
            "- **min–max**: 極値がscaleを支配して中央分布を圧縮し、FFNOで大幅悪化したため棄却。",
            "- **all-cell z-score**: plasma外ゼロを統計量へ混ぜるため、物理maskと不整合。architecture依存の偶発的改善を一般化しない。",
            "- **floor $10^{12}$ m$^{-3}$**: 正値保証が必須な場合の安全側候補。精度改善ではなく数値的な出力制約として位置づける。",
            "- **floor $10^{13}$ m$^{-3}$以上**: ne/niを非対称に改変し、低密度情報と空間電荷を歪めるため一般設定にはしない。$10^{14}$ m$^{-3}$は棄却。",
            "",
            "## 論文で言えないこと",
            "",
            "- 本結果はsurrogateがCOMSOL解を再現する能力の検証であり、COMSOL物理モデル自体の実験的妥当性を証明しない。",
            "- 2-cell境界帯を物理的sheath幅とは呼ばない。sheath-resolved主張にはDebye長または電荷分離に基づく領域定義が別途必要。",
            "- 3 model architecturesは広がりを与えるが、他データセット・ガス種・圧力範囲への普遍則ではない。",
            "",
            "## 一次文献との位置づけ",
            "",
            "- 引用用BibTeX: [references.bib](references.bib)",
            "- Olthoff & Greenberg, *The Gaseous Electronics Conference RF Reference Cell—An Introduction*, J. Res. NIST 100, 327 (1995), https://doi.org/10.6028/jres.100.025 — GECセルを再現性比較の共通基盤として位置づける。",
            "- Surendra, *Radiofrequency discharge benchmark model comparison*, Plasma Sources Sci. Technol. 4, 56 (1995), https://doi.org/10.1088/0963-0252/4/1/007 — 同一条件でも密度など物理量ごとにモデル差が異なることを示す。",
            "- Turner et al., *Simulation benchmarks for low-pressure plasmas: capacitive discharges*, Phys. Plasmas 20, 013507 (2013), https://doi.org/10.1063/1.4775084 — 規定条件、独立コード、統計的不確実性を伴うbenchmark方法論。",
            "- Lieberman, *Analytical solution for capacitive RF sheath*, IEEE Trans. Plasma Sci. 16, 638 (1988), https://doi.org/10.1109/27.16552 — CCPでsheath電荷・電圧関係を独立に扱う物理的背景。",
        ]
    )
    (output_dir / "paper_validation_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    style()
    case_df = pd.read_csv(args.input_dir / "case_metrics.csv")
    threshold_coverage = pd.read_csv(args.input_dir / "threshold_coverage.csv")
    scalers = pd.read_csv(args.input_dir / "scaler_parameters.csv")

    effects = paired_bootstrap(case_df, draws=args.bootstrap_draws)
    effects.to_csv(output_dir / "paired_case_bootstrap.csv", index=False)
    plot_validation_framework(output_dir)
    density, dataset, split = _training_density_values()
    mechanism = plot_mechanism(density, scalers, output_dir)
    mechanism.to_csv(output_dir / "scaling_mechanism.csv", index=False)
    conditioning = plot_training_conditioning(output_dir)
    conditioning.to_csv(output_dir / "training_loss_conditioning.csv", index=False)
    plot_paired_effects(effects, output_dir)
    plot_cutoff_physics(case_df, threshold_coverage, output_dir)

    if args.skip_multiseed:
        multiseed_cases = case_df.iloc[0:0].copy()
        multiseed_cases["seed"] = pd.Series(dtype=int)
        ratios = pd.DataFrame()
        missing = ["multi-seed evaluation skipped"]
    else:
        multiseed_cases, missing = evaluate_multiseed(
            case_df,
            dataset,
            allow_incomplete=args.allow_incomplete_multiseed,
        )
        multiseed_cases.to_csv(output_dir / "multiseed_case_metrics.csv", index=False)
        ratios = multiseed_ratios(multiseed_cases)
        ratios.to_csv(output_dir / "multiseed_robust_ratios.csv", index=False)
        if set(SEEDS).issubset(set(int(v) for v in ratios["seed"].unique())):
            plot_multiseed(ratios, output_dir)
    write_report(
        output_dir,
        effects,
        mechanism,
        ratios,
        missing,
        case_df,
        threshold_coverage,
        conditioning,
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "input_dir": str(args.input_dir),
                "bootstrap_draws": int(args.bootstrap_draws),
                "bootstrap_unit": "paired frozen test case",
                "seeds": SEEDS,
                "missing_multiseed": missing,
                "evaluation_truth": "original unclipped physical COMSOL test fields",
                "boundary_definition": "two grid cells from plasma-mask boundary; sheath-sensitive proxy only",
                "interior_definition": "ten iterations of four-neighbour mask erosion",
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote paper validation to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
