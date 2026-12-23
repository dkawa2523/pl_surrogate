#!/usr/bin/env python3
"""Create an audit summary from already-materialized v25-v27 results.

This postprocessor never opens the locked COMSOL source.  It only reads the
fixed evaluation artifacts written by the prior evaluation commands.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

V26 = ROOT / "reports/icp_conference_materials/uno_r2_causal_bottleneck_v26"
V27 = ROOT / "reports/icp_conference_materials/uno_strict_causal_oof_v27"
CASES = ("left", "anchor", "right")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    causal_v25 = _rows(V26 / "causal_interventions.csv")
    internal_v27 = _rows(V27 / "internal_metrics.csv")
    causal_v27 = _rows(V27 / "pabs_causal_intervention.csv")
    external = _rows(V27 / "external_metrics.csv")

    seeds = (411, 823, 1237)
    v25_internal = np.asarray([
        float(next(row["mean_bohm_relative_l2_pct"] for row in causal_v25 if int(row["seed"]) == seed and row["split"] == "test" and row["intervention"] == "pred_A_pred_P"))
        for seed in seeds
    ])
    v27_internal = np.asarray([
        float(next(row["mean_bohm_relative_l2_pct"] for row in internal_v27 if int(row["seed"]) == seed and row["split"] == "test"))
        for seed in seeds
    ])
    v25_dependence = np.asarray([
        float(next(row["mean_output_change_from_baseline_pct"] for row in causal_v25 if int(row["seed"]) == seed and row["split"] == "test" and row["intervention"] == "shuffle_P"))
        for seed in seeds
    ])
    v27_dependence = np.asarray([
        float(next(row["mean_output_change_pct"] for row in causal_v27 if int(row["seed"]) == seed and row["split"] == "test"))
        for seed in seeds
    ])

    external_models = ("Dimension-UNO", "SDF-UNO v14", "R2 v25", "Strict causal OOF")
    external_values = {
        model: np.asarray([
            float(next(row["relative_l2_error_pct"] for row in external if row["model"] == model and row["case"] == case))
            for case in CASES
        ])
        for model in external_models
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.76, bottom=0.17, wspace=0.28)
    fig.text(0.035, 0.965, "Strict mediation fixes the shortcut, but not the asymmetric generalization error", fontsize=17, weight="bold", va="top")
    fig.text(0.035, 0.905, "Three independent seeds; no additional COMSOL training structures.", color="#667085", fontsize=9.6, va="top")

    colors = ("#7D8B3C", "#D55E00")
    labels = ("R2 v25", "Strict causal OOF")
    for model_index, (values, label, color) in enumerate(zip((v25_internal, v27_internal), labels, colors, strict=True)):
        bar = axes[0].bar(model_index, values.mean(), color=color, edgecolor="#172033", linewidth=0.7, width=0.62)
        axes[0].scatter(np.full(len(values), model_index) + np.linspace(-0.08, 0.08, len(values)), values, s=34, color="white", edgecolor="#172033", zorder=3)
        axes[0].bar_label(bar, labels=[f"{values.mean():.2f}%"], padding=3, fontsize=9)
    axes[0].set_xticks((0, 1), labels); axes[0].set_ylabel("Mean Bohm-profile error (%)")
    axes[0].set_title("A  Held-out structure accuracy ↓", loc="left", fontsize=11.5, weight="bold")

    for model_index, (values, label, color) in enumerate(zip((v25_dependence, v27_dependence), labels, colors, strict=True)):
        bar = axes[1].bar(model_index, values.mean(), color=color, edgecolor="#172033", linewidth=0.7, width=0.62)
        axes[1].scatter(np.full(len(values), model_index) + np.linspace(-0.08, 0.08, len(values)), values, s=34, color="white", edgecolor="#172033", zorder=3)
        axes[1].bar_label(bar, labels=[f"{values.mean():.2f}%"], padding=3, fontsize=9)
    axes[1].set_xticks((0, 1), labels); axes[1].set_ylabel("Output change after shuffling Pabs (%)")
    axes[1].set_title("B  Actual Pabs dependence ↑", loc="left", fontsize=11.5, weight="bold")
    axes[1].text(0.02, 0.97, "Diagnostic, not an accuracy score", transform=axes[1].transAxes, va="top", color="#667085", fontsize=8.2)

    palette = ("#0072B2", "#9AA3B2", "#7D8B3C", "#D55E00")
    markers = ("o", "s", "^", "D")
    x = np.arange(3)
    for model, color, marker in zip(external_models, palette, markers, strict=True):
        axes[2].plot(x, external_values[model], color=color, marker=marker, linewidth=2.0, markersize=5.5, label=model)
    axes[2].set_xticks(x, ("Left", "Equal", "Right")); axes[2].set_ylabel("Locked COMSOL error (%)")
    axes[2].set_title("C  Unseen shift accuracy ↓", loc="left", fontsize=11.5, weight="bold")
    axes[2].legend(frameon=False, fontsize=7.8, loc="upper right")

    for axis in axes:
        axis.grid(axis="y", color="#D8DEE9", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_ylim(bottom=0)
    for suffix, kwargs in (("png", {"dpi": 240}), ("svg", {}), ("pdf", {})):
        fig.savefig(V27 / f"02_accuracy_causality_tradeoff.{suffix}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)

    means = {
        "r2_v25_internal_test_error_pct": float(v25_internal.mean()),
        "strict_internal_test_error_pct": float(v27_internal.mean()),
        "r2_v25_pabs_shuffle_output_change_pct": float(v25_dependence.mean()),
        "strict_pabs_shuffle_output_change_pct": float(v27_dependence.mean()),
        "external_mean_error_pct": {model: float(values.mean()) for model, values in external_values.items()},
    }
    decisions = {
        "pabs_mediation_strengthened": bool(v27_dependence.mean() > 2.0 * v25_dependence.mean()),
        "internal_accuracy_improved": bool(v27_internal.mean() < v25_internal.mean()),
        "all_three_external_cases_better_than_dimension": bool(np.all(external_values["Strict causal OOF"] < external_values["Dimension-UNO"])),
        "all_three_external_cases_better_than_r2_v25": bool(np.all(external_values["Strict causal OOF"] < external_values["R2 v25"])),
        "right_shift_improved_over_r2_v25": bool(external_values["Strict causal OOF"][2] < external_values["R2 v25"][2]),
    }
    result = {"metrics": means, "decision_checks": decisions}
    (V27 / "validation_conclusion.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
