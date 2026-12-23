#!/usr/bin/env python
"""Summarize and plot Formal SDF vs Formal Dimension 200-epoch accuracy."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN_ROOT = ROOT / "runs/icp_uno_epoch500_four_model_v47/formal_200epoch"
REPORT_ROOT = (
    ROOT
    / "reports/icp_conference_materials/icp_uno_epoch500_four_model_v47/formal_200epoch/accuracy_evaluation"
)
UNKNOWN_ROOT = (
    ROOT
    / "reports/icp_conference_materials/icp_uno_epoch500_four_model_v47/formal_200epoch/unknown_structure_eval"
)

MODELS = ("formal_sdf", "formal_dimension")
LABELS = {"formal_sdf": "Formal SDF", "formal_dimension": "Formal Dimension"}
COLORS = {"formal_sdf": "#2563A5", "formal_dimension": "#D88924"}
MARKERS = {"formal_sdf": "o", "formal_dimension": "s"}


def _leaderboard(model: str) -> pd.Series:
    return pd.read_csv(RUN_ROOT / model / "seed_1237/leaderboard.csv").iloc[0]


def _curve(model: str) -> pd.DataFrame:
    return pd.read_csv(
        RUN_ROOT
        / model
        / "seed_1237/models/u_no/eval_protocol/interp/train/scalars/metrics.csv"
    )


def _paired_win_rates(case: pd.DataFrame, response: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    plans = (
        (
            "absolute",
            case,
            ("ne_rel_l2_pct", "ni_rel_l2_pct", "Te_rel_l2_pct", "phi_rel_l2_pct", "bohm_profile_rel_l2_pct"),
        ),
        ("response", response, ("ni_delta_rel_l2_pct", "bohm_delta_rel_l2_pct")),
    )
    for scope, frame, metrics in plans:
        pivot = frame.pivot(index=["case_id", "layout_kind"], columns="model", values=list(metrics))
        for family in (*sorted(frame["layout_kind"].unique()), "all_unknown"):
            selected = pivot if family == "all_unknown" else pivot[pivot.index.get_level_values("layout_kind") == family]
            for metric in metrics:
                sdf = selected[(metric, "formal_sdf")].to_numpy(dtype=float)
                dimension = selected[(metric, "formal_dimension")].to_numpy(dtype=float)
                rows.append(
                    {
                        "scope": scope,
                        "layout_kind": family,
                        "metric": metric,
                        "n": len(selected),
                        "sdf_median": float(np.median(sdf)),
                        "dimension_median": float(np.median(dimension)),
                        "sdf_p90": float(np.quantile(sdf, 0.9)),
                        "dimension_p90": float(np.quantile(dimension, 0.9)),
                        "sdf_lower_error_win_rate_pct": float(np.mean(sdf < dimension) * 100.0),
                        "median_error_reduction_pct": float(
                            (1.0 - np.median(sdf) / np.median(dimension)) * 100.0
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _write_summary(case: pd.DataFrame, response: pd.DataFrame, wins: pd.DataFrame) -> None:
    leaderboard = {model: _leaderboard(model) for model in MODELS}
    payload: dict[str, object] = {
        "comparison_contract": {
            "seed": 1237,
            "epochs": 200,
            "train_cases": 685,
            "validation_cases": 136,
            "test_cases": 136,
            "unknown_test_cases": 75,
            "unknown_cases_per_family": 25,
            "same_test_membership": True,
            "same_target_schema": True,
            "checkpoint_selection": "minimum validation case-macro spatial objective",
        },
        "leaderboard": {
            model: {
                "quality_score": float(leaderboard[model]["surrogate_quality_score"]),
                "selected_epoch": int(leaderboard[model]["validation_selected_epoch"]),
                "selection_value": float(leaderboard[model]["validation_selection_value"]),
                "plasma_r2": {
                    target: float(leaderboard[model][f"test_r2_{target}_plasma"])
                    for target in ("ne", "ni", "Te", "phi")
                },
            }
            for model in MODELS
        },
        "unknown75": {},
    }
    for model in MODELS:
        c = case[case["model"] == model]
        r = response[response["model"] == model]
        payload["unknown75"][model] = {
            "median_absolute_error_pct": {
                metric: float(c[metric].median())
                for metric in (
                    "ne_rel_l2_pct",
                    "ni_rel_l2_pct",
                    "Te_rel_l2_pct",
                    "phi_rel_l2_pct",
                    "bohm_profile_rel_l2_pct",
                )
            },
            "median_response": {
                metric: float(r[metric].median())
                for metric in (
                    "ni_delta_rel_l2_pct",
                    "ni_delta_cosine",
                    "ni_delta_gain",
                    "bohm_delta_rel_l2_pct",
                    "bohm_delta_cosine",
                    "bohm_delta_gain",
                )
            },
        }
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "accuracy_evaluation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    wins.to_csv(REPORT_ROOT / "paired_win_rates.csv", index=False)


def _plot(case: pd.DataFrame, summary: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.edgecolor": "#59636E",
            "axes.linewidth": 0.8,
            "xtick.color": "#26313B",
            "ytick.color": "#26313B",
            "text.color": "#1D2730",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.patch.set_facecolor("white")

    # A: checkpoint-selection objective by epoch.
    ax = axes[0, 0]
    for model in MODELS:
        curve = _curve(model)
        valid = curve[(curve["epoch"] >= 5) & (curve["val_balance_score"] > 0)].copy()
        smooth = valid["val_balance_score"].rolling(7, center=True, min_periods=1).median()
        ax.plot(valid["epoch"], valid["val_balance_score"], color=COLORS[model], alpha=0.18, linewidth=0.8)
        ax.plot(
            valid["epoch"],
            smooth,
            color=COLORS[model],
            linewidth=2.0,
            linestyle="-" if model == "formal_sdf" else "--",
            label=LABELS[model],
        )
        lead = _leaderboard(model)
        selected_epoch = int(lead["validation_selected_epoch"])
        selected_value = float(lead["validation_selection_value"])
        ax.scatter(selected_epoch, selected_value, marker="*", s=150, color=COLORS[model], edgecolor="#1D2730", linewidth=0.5, zorder=5)
        ax.annotate(
            f"best {selected_epoch}",
            (selected_epoch, selected_value),
            xytext=(5, -15 if model == "formal_sdf" else 8),
            textcoords="offset points",
            color=COLORS[model],
            fontsize=9,
        )
    ax.set_title("A. Validation selection objective by epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Case-macro spatial error (lower is better)")
    ax.set_xlim(0, 199)
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.7)
    ax.legend(frameon=False, loc="upper right")

    # B: matched unknown-case field errors.
    ax = axes[0, 1]
    metrics = ("ne_rel_l2_pct", "ni_rel_l2_pct", "Te_rel_l2_pct", "phi_rel_l2_pct", "bohm_profile_rel_l2_pct")
    labels = ("ne", "ni", "Te", "phi", "Bohm profile")
    x = np.arange(len(metrics), dtype=float)
    offsets = {"formal_sdf": -0.13, "formal_dimension": 0.13}
    for model in MODELS:
        selected = case[case["model"] == model]
        medians = np.asarray([selected[m].median() for m in metrics], dtype=float)
        p90 = np.asarray([selected[m].quantile(0.9) for m in metrics], dtype=float)
        xpos = x + offsets[model]
        ax.vlines(xpos, medians, p90, color=COLORS[model], linewidth=2.0, alpha=0.8)
        ax.scatter(
            xpos,
            medians,
            s=55,
            marker=MARKERS[model],
            color=COLORS[model],
            edgecolor="#1D2730",
            linewidth=0.5,
            label=LABELS[model],
            zorder=4,
        )
        ax.scatter(xpos, p90, s=35, marker="_", color=COLORS[model], linewidth=2.0, zorder=4)
        for xx, value in zip(xpos, medians):
            ax.annotate(f"{value:.1f}", (xx, value), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8, color=COLORS[model])
    ax.set_yscale("log")
    ax.set_title("B. Absolute error on 75 unknown structures")
    ax.set_xlabel("Predicted quantity")
    ax.set_ylabel("Physical relative L2 error (%) — log scale")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", which="both", color="#D9DEE3", linewidth=0.7)
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.01, 0.02, "marker = median; cap = p90; lower is better", transform=ax.transAxes, fontsize=8, color="#59636E")

    # C: family-level ion-density median and bootstrap interval.
    ax = axes[1, 0]
    families = ("unknown_gap_topology", "unseen_rank_height_size", "coupled_transform")
    family_labels = ("Spacing / topology", "Height + size", "Coupled transform")
    x = np.arange(len(families), dtype=float)
    for model in MODELS:
        rows = []
        for family in families:
            rows.append(
                summary[
                    (summary["source"] == "case")
                    & (summary["model"] == model)
                    & (summary["layout_kind"] == family)
                    & (summary["metric"] == "ni_rel_l2_pct")
                ].iloc[0]
            )
        medians = np.asarray([row["median"] for row in rows], dtype=float)
        low = np.asarray([row["bootstrap_median_ci_low"] for row in rows], dtype=float)
        high = np.asarray([row["bootstrap_median_ci_high"] for row in rows], dtype=float)
        xpos = x + offsets[model]
        ax.errorbar(
            xpos,
            medians,
            yerr=np.vstack([medians - low, high - medians]),
            fmt=MARKERS[model],
            color=COLORS[model],
            markeredgecolor="#1D2730",
            markeredgewidth=0.5,
            markersize=7,
            linewidth=1.8,
            capsize=4,
            label=LABELS[model],
        )
        for xx, value in zip(xpos, medians):
            ax.annotate(f"{value:.1f}", (xx, value), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=COLORS[model])
    ax.set_title("C. Ion-density error by unknown-structure family")
    ax.set_xlabel("Held-out structure family (25 cases each)")
    ax.set_ylabel("Median ni relative L2 error (%)")
    ax.set_xticks(x, family_labels)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.7)
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.01, 0.02, "whisker = case-bootstrap 95% CI; lower is better", transform=ax.transAxes, fontsize=8, color="#59636E")

    # D: change relative to a matched regular structure.
    ax = axes[1, 1]
    response_metrics = ("ni_delta_rel_l2_pct", "bohm_delta_rel_l2_pct")
    response_labels = ("Ion-density change", "Bohm-profile change")
    x = np.arange(len(response_metrics), dtype=float)
    width = 0.32
    for model in MODELS:
        rows = [
            summary[
                (summary["source"] == "response")
                & (summary["model"] == model)
                & (summary["layout_kind"] == "all_unknown")
                & (summary["metric"] == metric)
            ].iloc[0]
            for metric in response_metrics
        ]
        medians = np.asarray([row["median"] for row in rows], dtype=float)
        xpos = x + (-width / 2 if model == "formal_sdf" else width / 2)
        bars = ax.bar(
            xpos,
            medians,
            width=width,
            color=COLORS[model],
            edgecolor="#1D2730",
            linewidth=0.6,
            alpha=0.9,
            label=LABELS[model],
        )
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in medians], padding=3, fontsize=9, color=COLORS[model])
    ax.set_title("D. Response to structure change vs matched regular layout")
    ax.set_xlabel("Change being predicted")
    ax.set_ylabel("Median delta relative L2 error (%)")
    ax.set_xticks(x, response_labels)
    ax.set_ylim(0, 92)
    ax.grid(axis="y", color="#D9DEE3", linewidth=0.7)
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Formal UNO accuracy after 200 epochs", fontsize=16, fontweight="normal", x=0.06, ha="left")
    fig.text(
        0.06,
        0.945,
        "Same seed and frozen split; 685 train / 136 validation / 136 test. Unknown-structure analysis uses 75 non-regular G4 test cases.",
        fontsize=10,
        color="#59636E",
        ha="left",
    )
    fig.text(
        0.06,
        0.012,
        "Source: frozen COMSOL dataset and best validation-selected checkpoints. Formal Dimension is the adopted seven-scalar baseline; results do not cover every possible dimension encoding.",
        fontsize=8.5,
        color="#59636E",
        ha="left",
    )
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.08, top=0.91, wspace=0.25, hspace=0.31)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT_ROOT / "formal_200epoch_accuracy_summary.png", dpi=180, facecolor="white")
    fig.savefig(REPORT_ROOT / "formal_200epoch_accuracy_summary.svg", facecolor="white")
    plt.close(fig)


def main() -> int:
    case = pd.read_csv(UNKNOWN_ROOT / "case_metrics_unknown75.csv")
    response = pd.read_csv(UNKNOWN_ROOT / "structural_response_metrics_unknown75.csv")
    summary = pd.read_csv(UNKNOWN_ROOT / "summary_metrics.csv")
    if set(case["model"]) != set(MODELS) or set(response["model"]) != set(MODELS):
        raise ValueError("unexpected model set in unknown-structure evaluation")
    if len(case) != 150 or len(response) != 150:
        raise ValueError("unknown-structure evaluation must contain 75 cases per model")
    wins = _paired_win_rates(case, response)
    _write_summary(case, response, wins)
    _plot(case, summary)
    print(REPORT_ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
