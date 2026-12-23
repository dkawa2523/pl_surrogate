#!/usr/bin/env python3
"""Create conference-ready figures for the GEC-CCP target preprocessing ablation.

All comparisons are made after inverse transformation in physical units.  The
script intentionally does not compare raw training losses between preprocessing
schemes because those losses live in different transformed target spaces.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd


SCHEMES = [
    "linear",
    "density_log",
    "temperature_log",
    "potential_slog",
    "physics_hybrid",
]
MODELS = ["ffno", "deeponet_pod", "global_densemlp"]
TARGETS = ["ne", "ni", "Te", "phi"]

SCHEME_LABELS = {
    "linear": "Linear\n(all fields)",
    "density_log": "Density log\n(ne, ni)",
    "temperature_log": "Temperature log\n(Te)",
    "potential_slog": "Signed log\n(phi)",
    "physics_hybrid": "Physics hybrid\n(all matched)",
}
SCHEME_SHORT = {
    "linear": "Linear",
    "density_log": "Density log",
    "temperature_log": "Te log",
    "potential_slog": "Phi signed-log",
    "physics_hybrid": "Physics hybrid",
}
MODEL_LABELS = {
    "ffno": "FFNO",
    "deeponet_pod": "POD-DeepONet",
    "global_densemlp": "DenseMLP",
}
TARGET_LABELS = {
    "ne": r"$n_e$",
    "ni": r"$n_i$",
    "Te": r"$T_e$",
    "phi": r"$\phi$",
}
TARGET_NAMES = {
    "ne": "electron density",
    "ni": "ion density",
    "Te": "electron temperature",
    "phi": "electric potential",
}
MODEL_COLORS = {
    "ffno": "#006BA4",
    "deeponet_pod": "#FF800E",
    "global_densemlp": "#3EBCD2",
}
SCHEME_COLORS = {
    "linear": "#8A8A8A",
    "density_log": "#006BA4",
    "temperature_log": "#FF800E",
    "potential_slog": "#ABABAB",
    "physics_hybrid": "#5954A4",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/gec_ccp_target_preprocessing_ablation_v1/seed_412"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/gec_conference_materials/target_preprocessing_ablation_v1"),
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_one_row(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    return rows[0]


def as_float(row: dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan


def load_records(run_root: Path, allow_incomplete: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    field_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    missing: list[str] = []

    for scheme in SCHEMES:
        for model in MODELS:
            run_dir = run_root / scheme / model
            diagnostics_path = run_dir / "diagnostics" / "diagnostics.csv"
            core_path = run_dir / "leaderboard.csv"
            if not diagnostics_path.exists() or not core_path.exists():
                missing.append(f"{scheme}/{model}")
                continue

            diagnostics = read_one_row(diagnostics_path)
            core = read_one_row(core_path)
            field_values: list[float] = []
            for target in TARGETS:
                median = as_float(diagnostics, f"score_physical_rel_l2_median_{target}")
                p90 = as_float(diagnostics, f"score_physical_rel_l2_p90_{target}")
                gradient_median = as_float(
                    diagnostics, f"score_physical_gradient_rel_l2_median_{target}"
                )
                gradient_p90 = as_float(
                    diagnostics, f"score_physical_gradient_rel_l2_p90_{target}"
                )
                negative_rate = as_float(diagnostics, f"test_neg_ratio_{target}_plasma")
                mean_rel_error = as_float(
                    diagnostics, f"score_physical_mean_rel_error_median_{target}"
                )
                field_values.append(median)
                field_rows.append(
                    {
                        "scheme": scheme,
                        "scheme_label": SCHEME_SHORT[scheme],
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "target": target,
                        "target_name": TARGET_NAMES[target],
                        "median_rel_l2": median,
                        "p90_rel_l2": p90,
                        "gradient_median_rel_l2": gradient_median,
                        "gradient_p90_rel_l2": gradient_p90,
                        "median_mean_rel_error": mean_rel_error,
                        "negative_rate": negative_rate,
                    }
                )

            positive_values = [v for v in field_values if np.isfinite(v) and v > 0]
            geometric_mean = (
                float(np.exp(np.mean(np.log(positive_values)))) if positive_values else math.nan
            )
            run_rows.append(
                {
                    "scheme": scheme,
                    "scheme_label": SCHEME_SHORT[scheme],
                    "model": model,
                    "model_label": MODEL_LABELS[model],
                    "macro_geomean_median_rel_l2": geometric_mean,
                    "validation_selected_epoch": as_float(core, "validation_selected_epoch"),
                    "validation_selection_value": as_float(core, "validation_selection_value"),
                    "surrogate_quality_score": as_float(core, "surrogate_quality_score"),
                }
            )

    if missing and not allow_incomplete:
        raise RuntimeError(
            "Incomplete experiment; missing result directories: " + ", ".join(missing)
        )
    if not field_rows:
        raise RuntimeError(f"No completed runs found below {run_root}")

    fields = pd.DataFrame(field_rows)
    runs = pd.DataFrame(run_rows)
    return fields, runs


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def add_footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, 0.008, text, ha="left", va="bottom", fontsize=7.5, color="#444444")


def annotate_bar(ax: plt.Axes, patch: mpl.patches.Patch, value: float) -> None:
    ax.text(
        patch.get_x() + patch.get_width() / 2,
        patch.get_height(),
        f"{value:.1f}",
        ha="center",
        va="bottom",
        fontsize=7.5,
        rotation=0,
    )


def plot_summary(runs: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.4), sharey=False)
    for ax, model in zip(axes, MODELS):
        part = runs[runs["model"] == model].set_index("scheme").reindex(SCHEMES)
        values = 100.0 * part["macro_geomean_median_rel_l2"].to_numpy(dtype=float)
        x = np.arange(len(SCHEMES))
        best_index = int(np.nanargmin(values))
        colors = [SCHEME_COLORS[s] if i == best_index else "#B8B8B8" for i, s in enumerate(SCHEMES)]
        bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.7)
        for patch, value in zip(bars, values):
            annotate_bar(ax, patch, value)
        ax.set_title(MODEL_LABELS[model], fontweight="bold")
        ax.set_xticks(x, [SCHEME_SHORT[s] for s in SCHEMES], rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("4-field geometric mean error [%]")
        ax.grid(axis="y", alpha=0.22, linewidth=0.6)
        ax.set_ylim(0, max(values) * 1.23)
        ax.text(
            best_index,
            values[best_index] * 0.52,
            "BEST",
            ha="center",
            va="center",
            fontsize=7,
            color="white" if colors[best_index] != "#B8B8B8" else "black",
            fontweight="bold",
        )
    fig.suptitle(
        "Target preprocessing changes GEC-CCP surrogate accuracy",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    add_footer(
        fig,
        "Held-out test cases: 13; physical-space case-median relative L2 error. Lower is better. "
        "Geometric mean gives equal multiplicative weight to ne, ni, Te and phi.",
    )
    fig.subplots_adjust(bottom=0.25, top=0.87, wspace=0.28)
    save_figure(fig, output_dir, "00_conference_summary")


def plot_error_heatmaps(fields: pd.DataFrame, output_dir: Path) -> None:
    all_values = 100.0 * fields["median_rel_l2"].to_numpy(dtype=float)
    finite = all_values[np.isfinite(all_values) & (all_values > 0)]
    norm = LogNorm(vmin=max(float(np.min(finite)) * 0.85, 0.05), vmax=float(np.max(finite)) * 1.15)
    cmap = mpl.colormaps["YlGnBu"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 5.35), constrained_layout=False)
    for model_index, (ax, model) in enumerate(zip(axes, MODELS)):
        part = fields[fields["model"] == model]
        matrix = np.full((len(SCHEMES), len(TARGETS)), np.nan)
        for i, scheme in enumerate(SCHEMES):
            for j, target in enumerate(TARGETS):
                row = part[(part["scheme"] == scheme) & (part["target"] == target)]
                if not row.empty:
                    matrix[i, j] = 100.0 * float(row.iloc[0]["median_rel_l2"])
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(MODEL_LABELS[model], fontweight="bold")
        ax.set_xticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS], fontsize=12)
        ax.set_yticks(
            np.arange(len(SCHEMES)),
            [SCHEME_SHORT[s] for s in SCHEMES] if model_index == 0 else [""] * len(SCHEMES),
        )
        for j in range(len(TARGETS)):
            if np.all(np.isnan(matrix[:, j])):
                continue
            best_i = int(np.nanargmin(matrix[:, j]))
            ax.add_patch(
                mpl.patches.Rectangle(
                    (j - 0.48, best_i - 0.48), 0.96, 0.96, fill=False, edgecolor="#E31A1C", linewidth=2.1
                )
            )
        for i in range(len(SCHEMES)):
            for j in range(len(TARGETS)):
                value = matrix[i, j]
                if not np.isfinite(value):
                    continue
                rgba = cmap(norm(value))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="black" if luminance > 0.52 else "white", fontsize=8.5)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.025)
    colorbar.set_label("Median relative L2 error [%] (log color scale)")
    fig.suptitle("Which preprocessing works for each plasma quantity?", fontsize=15, fontweight="bold", y=0.98)
    add_footer(fig, "Red outline = lowest test error within each model and physical quantity. All values are inverse-transformed to physical units; lower is better.")
    fig.subplots_adjust(left=0.11, right=0.90, bottom=0.10, top=0.87, wspace=0.34)
    save_figure(fig, output_dir, "01_physical_field_error_heatmap")


def plot_ratio_to_linear(fields: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.1), sharex=True)
    x_schemes = SCHEMES[1:]
    x = np.arange(len(x_schemes))
    for ax, target in zip(axes.ravel(), TARGETS):
        for model in MODELS:
            part = fields[(fields["model"] == model) & (fields["target"] == target)].set_index("scheme")
            baseline = float(part.loc["linear", "median_rel_l2"])
            ratios = [100.0 * float(part.loc[s, "median_rel_l2"]) / baseline for s in x_schemes]
            ax.plot(x, ratios, marker="o", linewidth=1.8, markersize=5.2, color=MODEL_COLORS[model], label=MODEL_LABELS[model])
        ax.axhline(100.0, color="black", linestyle="--", linewidth=1.0)
        ax.fill_between([-0.35, len(x_schemes) - 0.65], 0, 100, color="#2CA02C", alpha=0.055)
        ax.set_title(TARGET_NAMES[target], fontweight="bold")
        ax.set_ylabel("Error relative to linear [%]")
        ax.set_xticks(x, [SCHEME_SHORT[s] for s in x_schemes], rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.22, linewidth=0.6)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, frameon=False)
    fig.suptitle("Does the transform improve on linear standardization?", fontsize=15, fontweight="bold", y=0.995)
    add_footer(fig, "Dashed line = linear baseline (100%). Values below 100% improve the field; values above 100% degrade it. Same 13 held-out cases for every point.")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.85, hspace=0.38, wspace=0.25)
    save_figure(fig, output_dir, "02_error_ratio_to_linear")


def best_schemes(runs: pd.DataFrame, *, exclude_linear: bool = False) -> dict[str, str]:
    result: dict[str, str] = {}
    for model in MODELS:
        part = runs[runs["model"] == model]
        if exclude_linear:
            part = part[part["scheme"] != "linear"]
        index = part["macro_geomean_median_rel_l2"].astype(float).idxmin()
        result[model] = str(part.loc[index, "scheme"])
    return result


def plot_median_p90(fields: pd.DataFrame, runs: pd.DataFrame, output_dir: Path) -> None:
    winners = best_schemes(runs, exclude_linear=True)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.6), sharey=False)
    x = np.arange(len(TARGETS))
    for ax, model in zip(axes, MODELS):
        winner = winners[model]
        for offset, scheme, color, marker in [(-0.10, "linear", "#777777", "o"), (0.10, winner, SCHEME_COLORS[winner], "s")]:
            part = fields[(fields["model"] == model) & (fields["scheme"] == scheme)].set_index("target").reindex(TARGETS)
            median = 100.0 * part["median_rel_l2"].to_numpy(dtype=float)
            p90 = 100.0 * part["p90_rel_l2"].to_numpy(dtype=float)
            upper = np.maximum(p90 - median, 0.0)
            label = "Linear" if scheme == "linear" else f"Best non-linear: {SCHEME_SHORT[scheme]}"
            ax.errorbar(x + offset, median, yerr=np.vstack([np.zeros_like(upper), upper]), fmt=marker, capsize=3, markersize=5, linewidth=1.4, color=color, label=label)
        ax.set_title(MODEL_LABELS[model], fontweight="bold")
        ax.set_xticks(x, [TARGET_LABELS[t] for t in TARGETS], fontsize=12)
        ax.set_ylabel("Relative L2 error [%]")
        ax.grid(axis="y", alpha=0.22, linewidth=0.6)
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("Typical-case accuracy and difficult-case robustness", fontsize=15, fontweight="bold", y=0.99)
    add_footer(fig, "Marker = median over 13 held-out cases; upper whisker = 90th percentile. 'Best non-linear' is a retrospective test-set summary, not a deployment selection rule.")
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.13, top=0.86, wspace=0.31)
    save_figure(fig, output_dir, "03_median_and_p90_robustness")


def _matrix(fields: pd.DataFrame, column: str, targets: Iterable[str]) -> tuple[np.ndarray, list[str]]:
    row_labels: list[str] = []
    rows: list[list[float]] = []
    for model in MODELS:
        for scheme in SCHEMES:
            part = fields[(fields["model"] == model) & (fields["scheme"] == scheme)].set_index("target")
            if part.empty:
                continue
            rows.append([100.0 * float(part.loc[target, column]) for target in targets])
            row_labels.append(f"{MODEL_LABELS[model]} | {SCHEME_SHORT[scheme]}")
    return np.asarray(rows, dtype=float), row_labels


def plot_physical_checks(fields: pd.DataFrame, output_dir: Path) -> None:
    gradient, row_labels = _matrix(fields, "gradient_median_rel_l2", TARGETS)
    negative, negative_labels = _matrix(fields, "negative_rate", ["ne", "ni", "Te"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.7, 7.3), gridspec_kw={"width_ratios": [1.18, 0.92]})

    finite_grad = gradient[np.isfinite(gradient) & (gradient > 0)]
    grad_image = ax1.imshow(gradient, cmap="YlOrRd", norm=LogNorm(vmin=max(float(np.min(finite_grad)) * 0.85, 0.05), vmax=float(np.max(finite_grad)) * 1.15), aspect="auto")
    ax1.set_title("A  Spatial-gradient error [%]", loc="left", fontweight="bold")
    ax1.set_xticks(np.arange(len(TARGETS)), [TARGET_LABELS[t] for t in TARGETS], fontsize=12)
    ax1.set_yticks(np.arange(len(row_labels)), row_labels, fontsize=7.7)
    for i in range(gradient.shape[0]):
        for j in range(gradient.shape[1]):
            rgba = mpl.colormaps["YlOrRd"](grad_image.norm(gradient[i, j]))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax1.text(j, i, f"{gradient[i, j]:.1f}", ha="center", va="center", fontsize=7.1, color="black" if luminance > 0.52 else "white")
    cbar1 = fig.colorbar(grad_image, ax=ax1, fraction=0.046, pad=0.03)
    cbar1.set_label("Median gradient relative L2 [%]")

    neg_vmax = max(float(np.nanmax(negative)), 0.1)
    neg_image = ax2.imshow(negative, cmap="PuRd", vmin=0.0, vmax=neg_vmax, aspect="auto")
    ax2.set_title("B  Negative prediction rate [%]", loc="left", fontweight="bold")
    ax2.set_xticks(np.arange(3), [TARGET_LABELS[t] for t in ["ne", "ni", "Te"]], fontsize=12)
    ax2.set_yticks(np.arange(len(negative_labels)), [""] * len(negative_labels))
    for i in range(negative.shape[0]):
        for j in range(negative.shape[1]):
            value = negative[i, j]
            label = "<0.01" if 0 <= value < 0.01 else f"{value:.2f}"
            rgba = mpl.colormaps["PuRd"](neg_image.norm(value))
            luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
            ax2.text(j, i, label, ha="center", va="center", fontsize=7.1, color="black" if luminance > 0.52 else "white")
    cbar2 = fig.colorbar(neg_image, ax=ax2, fraction=0.046, pad=0.03)
    cbar2.set_label("Plasma-grid points below zero [%]")
    for ax in (ax1, ax2):
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle("Independent physical checks beyond pointwise field accuracy", fontsize=15, fontweight="bold", y=0.995)
    add_footer(fig, "Lower is better. Panel A tests preservation of spatial structure; Panel B tests positivity for quantities that must be non-negative.")
    fig.subplots_adjust(left=0.21, right=0.96, bottom=0.07, top=0.91, wspace=0.48)
    save_figure(fig, output_dir, "04_gradient_and_positivity_checks")


def write_rankings(fields: pd.DataFrame, runs: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model in MODELS:
        model_runs = runs[runs["model"] == model].set_index("scheme")
        baseline_macro = float(model_runs.loc["linear", "macro_geomean_median_rel_l2"])
        for scheme in SCHEMES:
            macro = float(model_runs.loc[scheme, "macro_geomean_median_rel_l2"])
            row: dict[str, object] = {
                "model": model,
                "model_label": MODEL_LABELS[model],
                "scheme": scheme,
                "scheme_label": SCHEME_SHORT[scheme],
                "macro_geomean_median_error_pct": 100.0 * macro,
                "macro_ratio_to_linear_pct": 100.0 * macro / baseline_macro,
            }
            for target in TARGETS:
                part = fields[(fields["model"] == model) & (fields["scheme"] == scheme) & (fields["target"] == target)].iloc[0]
                baseline = fields[(fields["model"] == model) & (fields["scheme"] == "linear") & (fields["target"] == target)].iloc[0]
                row[f"{target}_median_error_pct"] = 100.0 * float(part["median_rel_l2"])
                row[f"{target}_ratio_to_linear_pct"] = 100.0 * float(part["median_rel_l2"]) / float(baseline["median_rel_l2"])
            rows.append(row)
    ranking = pd.DataFrame(rows)
    ranking["rank_within_model"] = ranking.groupby("model")["macro_geomean_median_error_pct"].rank(method="min")
    ranking = ranking.sort_values(["model", "rank_within_model"])
    ranking.to_csv(output_dir / "scheme_rankings.csv", index=False, encoding="utf-8-sig")
    return ranking


def write_readme(fields: pd.DataFrame, runs: pd.DataFrame, ranking: pd.DataFrame, output_dir: Path) -> None:
    winners = best_schemes(runs)
    lines = [
        "# GEC-CCP 目的変数前処理アブレーション",
        "",
        "## 実験の問い",
        "",
        "同じ54学習ケース、11検証ケース、13テストケース、同じモデル設定・乱数seedで、目的変数の変換だけを変更したとき、未知条件の物理場予測がどう変わるかを比較した。スケーラは学習ケースだけでfitし、checkpointは検証ケースだけで選択した。",
        "",
        "## 前処理",
        "",
        "- Linear: ne, ni, Te, phiを物理空間のままz-score標準化。",
        "- Density log: ne, niをlog10(max(n, 1e8))に変換してからz-score。",
        "- Te log: Teだけをlog1p変換してからz-score。",
        "- Phi signed-log: phiだけをsign(phi) log1p(|phi|)に変換してからz-score。",
        "- Physics hybrid: 密度log、Te log1p、phi signed-logを同時適用。",
        "",
        "## 図の読み方",
        "",
        "1. `target_distribution_transform_effect`: 学習データの分布が物理量別変換でどう圧縮・対称化されるか。変換を検討する理由を示す記述統計であり、予測改善の証明ではない。",
        "2. `00_conference_summary`: 4物理量の中央値誤差の幾何平均。低いほど総合的に良い。ただし最終判断は物理量別に行う。",
        "3. `01_physical_field_error_heatmap`: テスト13ケースの物理単位相対L2誤差中央値。赤枠が各モデル・各物理量の最小値。主結果。",
        "4. `02_error_ratio_to_linear`: 線形標準化を100%とした誤差比。100%未満なら改善、100%超なら悪化。変換の因果的な効果を読みやすくした図。",
        "5. `03_median_and_p90_robustness`: 線形と最良の非線形候補を比較。点が典型ケース（中央値）、上ヒゲが難しいケース（90 percentile）。中央値だけ良くても、ヒゲが伸びれば頑健とは言えない。",
        "6. `04_gradient_and_positivity_checks`: 左は空間勾配の再現、右は本来正である量の負値率。点ごとの誤差とは独立した物理的チェック。",
        "7. `05_three_seed_confirmation`: seed 412で選んだ非線形候補を線形基準と3 seedで対比較。灰色が各seed、色付き菱形が平均±標準偏差。詳細表は [seed_confirmation.md](seed_confirmation.md)。",
        "",
        "## 数値上の結果",
        "",
    ]
    for model in MODELS:
        winner = winners[model]
        part = ranking[(ranking["model"] == model) & (ranking["scheme"] == winner)].iloc[0]
        improvement = 100.0 - float(part["macro_ratio_to_linear_pct"])
        lines.append(
            f"- {MODEL_LABELS[model]}: 総合最小は **{SCHEME_SHORT[winner]}** "
            f"({part['macro_geomean_median_error_pct']:.2f}%; 線形比 {part['macro_ratio_to_linear_pct']:.1f}%, 誤差低減 {improvement:.1f}%)。"
        )

    lines.extend(
        [
            "",
            "物理量ごとの最小前処理:",
            "",
            "| Model | ne | ni | Te | phi |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for model in MODELS:
        values: list[str] = []
        for target in TARGETS:
            part = fields[(fields["model"] == model) & (fields["target"] == target)]
            winner_row = part.loc[part["median_rel_l2"].astype(float).idxmin()]
            values.append(f"{SCHEME_SHORT[str(winner_row['scheme'])]} ({100.0 * float(winner_row['median_rel_l2']):.2f}%)")
        lines.append(f"| {MODEL_LABELS[model]} | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            "## 解釈上の注意",
            "",
            "- 異なる変換では学習ロスの尺度が変わるため、raw lossの大小は比較していない。全比較はinverse transform後の物理単位で行った。",
            "- 分布の歪度が小さくなることは最適化を助ける可能性を示すだけで、精度改善を保証しない。実際に同じ変換でもモデルごとに結果が異なる。",
            "- 総合最小前処理はテスト結果を用いた事後的要約であり、新しいモデル選択ルールではない。実運用の選択には独立検証またはnested validationが必要。",
            "- 全5前処理のスクリーニングはseed 412。そこで選んだ最良の非線形候補はseed 823/1237でも線形基準と対比較し、`05_three_seed_confirmation`に各seed点と平均±標準偏差を示す。",
            "- 相対L2誤差は場全体の形と振幅、勾配誤差はシース・境界付近を含む空間構造、負値率は物理妥当性をそれぞれ別に評価する。",
            "",
            "## 再現",
            "",
            "```powershell",
            "python scripts/run_gec_ccp_target_preprocessing_ablation.py --force",
            "python scripts/plot_gec_ccp_target_preprocessing_ablation.py",
            "python scripts/plot_gec_ccp_target_distribution_effect.py",
            "python scripts/plot_gec_ccp_target_preprocessing_seed_confirmation.py",
            "```",
            "",
        ]
    )
    (output_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fields, runs = load_records(args.run_root, args.allow_incomplete)
    fields.to_csv(args.output_dir / "field_metrics.csv", index=False, encoding="utf-8-sig")
    runs.to_csv(args.output_dir / "run_summary.csv", index=False, encoding="utf-8-sig")
    complete = set(fields["model"]) == set(MODELS) and len(fields) == len(SCHEMES) * len(MODELS) * len(TARGETS)
    if complete:
        ranking = write_rankings(fields, runs, args.output_dir)
        plot_summary(runs, args.output_dir)
        plot_error_heatmaps(fields, args.output_dir)
        plot_ratio_to_linear(fields, args.output_dir)
        plot_median_p90(fields, runs, args.output_dir)
        plot_physical_checks(fields, args.output_dir)
        write_readme(fields, runs, ranking, args.output_dir)

    manifest = {
        "experiment": "gec_ccp_target_preprocessing_ablation_v1",
        "run_root": str(args.run_root.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "schemes": SCHEMES,
        "models": MODELS,
        "targets": TARGETS,
        "completed_runs": int(len(runs)),
        "expected_runs": len(SCHEMES) * len(MODELS),
        "comparison_space": "inverse-transformed physical units",
        "primary_display_metric": "case-median relative L2 error",
        "test_cases": 13,
        "seed": 412,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(runs)} run summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
