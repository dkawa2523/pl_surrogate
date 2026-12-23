#!/usr/bin/env python3
"""Plot paired multi-seed confirmation of selected GEC-CCP preprocessors."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = ["ffno", "deeponet_pod", "global_densemlp"]
MODEL_LABELS = {
    "ffno": "FFNO",
    "deeponet_pod": "POD-DeepONet",
    "global_densemlp": "DenseMLP",
}
MODEL_COLORS = {
    "ffno": "#006BA4",
    "deeponet_pod": "#FF800E",
    "global_densemlp": "#3EBCD2",
}
SCHEME_LABELS = {
    "density_log": "Density log",
    "temperature_log": "Te log",
    "potential_slog": "Phi signed-log",
    "physics_hybrid": "Physics hybrid",
}
TARGETS = ["macro", "ne", "ni", "Te", "phi"]
TARGET_LABELS = ["4-field\nsummary", r"$n_e$", r"$n_i$", r"$T_e$", r"$\phi$"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--screen-root",
        type=Path,
        default=Path("runs/gec_ccp_target_preprocessing_ablation_v1/seed_412"),
    )
    parser.add_argument(
        "--confirmation-root",
        type=Path,
        default=Path("runs/gec_ccp_target_preprocessing_confirmation_v1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/gec_conference_materials/target_preprocessing_ablation_v1"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[412, 823, 1237])
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="MODEL=SCHEME",
        help="Selected non-linear scheme. Repeat once per model.",
    )
    return parser.parse_args()


def parse_candidates(raw: list[str]) -> dict[str, str]:
    candidates = {
        "ffno": "temperature_log",
        "deeponet_pod": "temperature_log",
        "global_densemlp": "physics_hybrid",
    }
    for item in raw:
        if "=" not in item:
            raise ValueError(f"--candidate must be MODEL=SCHEME, got {item!r}")
        model, scheme = item.split("=", 1)
        if model not in MODELS or scheme not in SCHEME_LABELS:
            raise ValueError(f"Unsupported candidate {item!r}")
        candidates[model] = scheme
    return candidates


def one_row(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"No rows in {path}")
    return rows[0]


def metrics(path: Path) -> dict[str, float]:
    row = one_row(path)
    values = {
        target: float(row[f"score_physical_rel_l2_median_{target}"])
        for target in TARGETS[1:]
    }
    positive = [values[target] for target in TARGETS[1:] if values[target] > 0]
    values["macro"] = float(np.exp(np.mean(np.log(positive))))
    return values


def run_root(screen_root: Path, confirmation_root: Path, seed: int) -> Path:
    return screen_root if seed == 412 else confirmation_root / f"seed_{seed}"


def load(
    screen_root: Path,
    confirmation_root: Path,
    seeds: list[int],
    candidates: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_rows: list[dict[str, object]] = []
    ratio_rows: list[dict[str, object]] = []
    missing: list[str] = []
    for seed in seeds:
        root = run_root(screen_root, confirmation_root, seed)
        for model in MODELS:
            candidate = candidates[model]
            files = {
                scheme: root / scheme / model / "diagnostics" / "diagnostics.csv"
                for scheme in ("linear", candidate)
            }
            if any(not path.exists() for path in files.values()):
                missing.extend(str(path) for path in files.values() if not path.exists())
                continue
            by_scheme = {scheme: metrics(path) for scheme, path in files.items()}
            for scheme, values in by_scheme.items():
                for target, value in values.items():
                    raw_rows.append(
                        {
                            "seed": seed,
                            "model": model,
                            "model_label": MODEL_LABELS[model],
                            "scheme": scheme,
                            "scheme_label": "Linear" if scheme == "linear" else SCHEME_LABELS[scheme],
                            "target": target,
                            "median_rel_l2": value,
                            "median_rel_l2_pct": 100.0 * value,
                        }
                    )
            for target in TARGETS:
                ratio_rows.append(
                    {
                        "seed": seed,
                        "model": model,
                        "model_label": MODEL_LABELS[model],
                        "candidate": candidate,
                        "candidate_label": SCHEME_LABELS[candidate],
                        "target": target,
                        "error_ratio_to_linear_pct": (
                            100.0 * by_scheme[candidate][target] / by_scheme["linear"][target]
                        ),
                    }
                )
    if missing:
        raise RuntimeError("Missing confirmation results:\n" + "\n".join(missing))
    return pd.DataFrame(raw_rows), pd.DataFrame(ratio_rows)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot(ratios: pd.DataFrame, candidates: dict[str, str], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.8), sharey=False)
    x = np.arange(len(TARGETS))
    offsets = {-1: -0.09, 0: 0.0, 1: 0.09}
    seed_markers = ["o", "s", "^"]
    seed_linestyles = ["-", "--", ":"]
    seed_values = sorted(int(value) for value in ratios["seed"].unique())
    for ax, model in zip(axes, MODELS):
        part = ratios[ratios["model"] == model]
        for seed_index, seed in enumerate(seed_values):
            seed_part = part[part["seed"] == seed].set_index("target").reindex(TARGETS)
            values = seed_part["error_ratio_to_linear_pct"].to_numpy(dtype=float)
            offset = offsets.get(seed_index - 1, 0.0)
            ax.plot(
                x + offset,
                values,
                color="#777777",
                alpha=0.55,
                linewidth=0.8,
                linestyle=seed_linestyles[seed_index % len(seed_linestyles)],
                marker=seed_markers[seed_index % len(seed_markers)],
                markersize=3.5,
                label=f"seed {seed}" if model == MODELS[0] else None,
            )
        means: list[float] = []
        stds: list[float] = []
        for target in TARGETS:
            values = part[part["target"] == target]["error_ratio_to_linear_pct"].to_numpy(dtype=float)
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)))
        ax.errorbar(
            x,
            means,
            yerr=stds,
            color=MODEL_COLORS[model],
            marker="D",
            markersize=5.5,
            linewidth=2.0,
            capsize=3,
            label="mean ± SD" if model == MODELS[0] else None,
            zorder=5,
        )
        ax.axhline(100.0, color="black", linestyle="--", linewidth=1.0)
        ymax = max(125.0, float(np.nanmax(part["error_ratio_to_linear_pct"])) * 1.12)
        ax.axhspan(0.0, 100.0, color="#2CA02C", alpha=0.055)
        ax.set_ylim(0.0, ymax)
        ax.set_xticks(x, TARGET_LABELS)
        ax.set_title(f"{MODEL_LABELS[model]}\n{SCHEME_LABELS[candidates[model]]} vs linear", fontweight="bold")
        ax.set_ylabel("Candidate error / linear error [%]")
        ax.grid(axis="y", alpha=0.22, linewidth=0.6)
        macro_mean = means[0]
        verdict = "mean below linear" if macro_mean < 100.0 else "mean above linear"
        ax.text(
            0.03,
            0.97,
            f"3-seed mean: {macro_mean:.1f}% ({verdict})",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            color=MODEL_COLORS[model],
            fontweight="bold",
        )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=4, frameon=False)
    fig.suptitle("Paired 3-seed confirmation of the selected non-linear preprocessor", fontsize=15, fontweight="bold", y=0.995)
    fig.text(
        0.01,
        0.008,
        "Dashed line = linear baseline (100%); green region = improvement. Same frozen train/validation/test cases; only training RNG seed changes.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.13, top=0.80, wspace=0.28)
    save(fig, output_dir, "05_three_seed_confirmation")


def write_summary(ratios: pd.DataFrame, candidates: dict[str, str], output_dir: Path) -> None:
    lines = [
        "# 追加seed確認",
        "",
        "seed 412の全前処理スクリーニングで選んだ最良の非線形候補を、同じ固定データ分割のseed 823/1237でも線形標準化と対比較した。乱数seedだけを変更しており、モデル初期値・学習順序への依存性を確認する。",
        "",
        "| Model | Candidate | 4-field error ratio, mean ± SD | Seed ratios | Verdict |",
        "|---|---|---:|---:|---|",
    ]
    summary: dict[str, object] = {"seeds": sorted(int(v) for v in ratios["seed"].unique()), "models": {}}
    for model in MODELS:
        values = ratios[(ratios["model"] == model) & (ratios["target"] == "macro")].sort_values("seed")
        array = values["error_ratio_to_linear_pct"].to_numpy(dtype=float)
        mean = float(np.mean(array))
        sd = float(np.std(array, ddof=1))
        verdict = "mean below linear" if mean < 100.0 else "mean above linear"
        seed_text = ", ".join(f"{value:.1f}%" for value in array)
        lines.append(
            f"| {MODEL_LABELS[model]} | {SCHEME_LABELS[candidates[model]]} | "
            f"{mean:.1f} ± {sd:.1f}% | {seed_text} | {verdict} |"
        )
        summary["models"][model] = {
            "candidate": candidates[model],
            "macro_ratio_mean_pct": mean,
            "macro_ratio_sd_pct": sd,
            "seed_ratios_pct": array.tolist(),
            "verdict": verdict,
        }
    lines.extend(
        [
            "",
            "100%未満は線形より改善、100%超は悪化を表す。これは同じテストケースに対するpaired comparisonであり、データ分割の不確実性ではなく学習乱数への頑健性を評価している。",
            "",
        ]
    )
    (output_dir / "seed_confirmation.md").write_text("\n".join(lines), encoding="utf-8")
    (output_dir / "seed_confirmation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    candidates = parse_candidates(args.candidate)
    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw, ratios = load(args.screen_root, args.confirmation_root, args.seeds, candidates)
    raw.to_csv(args.output_dir / "seed_confirmation_metrics.csv", index=False, encoding="utf-8-sig")
    ratios.to_csv(args.output_dir / "seed_confirmation_ratios.csv", index=False, encoding="utf-8-sig")
    plot(ratios, candidates, args.output_dir)
    write_summary(ratios, candidates, args.output_dir)
    print(f"Wrote 3-seed confirmation to {args.output_dir}")


if __name__ == "__main__":
    main()
