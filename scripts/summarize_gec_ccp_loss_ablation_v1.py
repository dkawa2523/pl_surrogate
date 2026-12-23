#!/usr/bin/env python3
"""Summarize the controlled GEC-CCP loss ablation and create conference plots."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("runs/gec_ccp_loss_ablation_v1")
VARIANTS = ("point_mse", "point_huber", "spatial_composite")
MODELS = ("ffno", "deeponet_pod", "global_densemlp")
LABELS = {"point_mse": "Point MSE", "point_huber": "Point Huber", "spatial_composite": "Spatial composite",
          "ffno": "FFNO", "deeponet_pod": "POD-DeepONet", "global_densemlp": "DenseMLP"}


def one_row(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise ValueError(path)
    return rows[0]


def f(row: dict[str, str], key: str) -> float:
    try:
        value = float(row[key])
        return value if math.isfinite(value) else math.nan
    except (KeyError, TypeError, ValueError):
        return math.nan


def first_finite(row: dict[str, str], *keys: str) -> float:
    for key in keys:
        value = f(row, key)
        if math.isfinite(value):
            return value
    return math.nan


def main() -> int:
    out = ROOT / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for variant in VARIANTS:
        for model in MODELS:
            root = ROOT / variant / "n78"
            lb = root / model / "leaderboard.csv"
            record = root / ".records" / model / "execution.json"
            status = json.loads(record.read_text(encoding="utf-8"))["status"] if record.exists() else "not_run"
            row = one_row(lb) if status == "succeeded" else {}
            records.append({
                "variant": variant, "model": model, "status": status,
                "quality_spatial": first_finite(row, "surrogate_quality_score_interp", "surrogate_quality_score"),
                "r2_mean": np.mean([first_finite(row, f"test_r2_{v}_plasma_interp", f"test_r2_{v}_plasma") for v in ("ne", "ni", "Te", "phi")]) if row else math.nan,
                "r2_ne": first_finite(row, "test_r2_ne_plasma_interp", "test_r2_ne_plasma"),
                "r2_ni": first_finite(row, "test_r2_ni_plasma_interp", "test_r2_ni_plasma"),
                "r2_Te": first_finite(row, "test_r2_Te_plasma_interp", "test_r2_Te_plasma"),
                "r2_phi": first_finite(row, "test_r2_phi_plasma_interp", "test_r2_phi_plasma"),
                "validation_spatial_objective": first_finite(row, "validation_selection_value_interp", "validation_selection_value"),
                "selected_epoch": first_finite(row, "validation_selected_epoch_interp", "validation_selected_epoch"),
            })
    fields = list(records[0])
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=fields); w.writeheader(); w.writerows(records)

    x = np.arange(len(MODELS)); width = 0.24
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for i, variant in enumerate(VARIANTS):
        rs = [next(r for r in records if r["variant"] == variant and r["model"] == m) for m in MODELS]
        q = [r["quality_spatial"] for r in rs]
        r2 = [r["r2_mean"] for r in rs]
        axes[0].bar(x + (i - 1) * width, q, width, label=LABELS[variant])
        axes[1].bar(x + (i - 1) * width, r2, width, label=LABELS[variant])
        for ax, vals in zip(axes, (q, r2)):
            for j, value in enumerate(vals):
                if not math.isfinite(value):
                    ax.text(x[j] + (i - 1) * width, 0.02, str(rs[j]["status"]), rotation=90, ha="center", va="bottom", color="crimson", fontsize=8)
    axes[0].set_title("Spatial quality score (lower is better)"); axes[0].set_ylabel("case-balanced spatial score")
    axes[1].set_title("Plasma-region point accuracy"); axes[1].set_ylabel("mean test $R^2$")
    for ax in axes:
        ax.set_xticks(x, [LABELS[m] for m in MODELS]); ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out / "loss_model_overview.png", dpi=220); fig.savefig(out / "loss_model_overview.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, constrained_layout=True)
    field_names = ("ne", "ni", "Te", "phi")
    for ax, model in zip(axes, MODELS):
        for i, variant in enumerate(VARIANTS):
            r = next(v for v in records if v["variant"] == variant and v["model"] == model)
            vals = [r[f"r2_{name}"] for name in field_names]
            ax.plot(field_names, vals, marker="o", label=LABELS[variant])
        ax.set_title(LABELS[model]); ax.grid(alpha=.25); ax.set_xlabel("plasma field")
    axes[0].set_ylabel("test $R^2$ in plasma mask"); axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(out / "fieldwise_r2.png", dpi=220); fig.savefig(out / "fieldwise_r2.svg")
    plt.close(fig)

    report = ["# GEC-CCP Loss ablation v1", "", "学習54条件、seed 413、補間lane。モデル・split・epoch・optimizer・validation checkpoint選択を固定し、Lossのみ変更。", "",
              "- Point MSE: 点ごとの二乗誤差", "- Point Huber: 外れ値に頑健な点誤差",
              "- Spatial composite: Huber + 0.10 gradient + 0.05 multiscale + 0.25 boundary", "",
              "| Model | Loss | Status | Spatial quality ↓ | plasma mean R² ↑ |", "|---|---|---|---:|---:|"]
    for r in records:
        q = "—" if not math.isfinite(r["quality_spatial"]) else f'{r["quality_spatial"]:.6f}'
        r2 = "—" if not math.isfinite(r["r2_mean"]) else f'{r["r2_mean"]:.6f}'
        report.append(f'| {LABELS[r["model"]]} | {LABELS[r["variant"]]} | {r["status"]} | {q} | {r2} |')
    report += ["", "Spatial qualityは点誤差だけでなくgradient、multiscale、boundaryとcase-tailを含む共通評価器。MSEのDenseMLP発散は同一条件での数値的不安定性として保持する。",
               "単一seedのため統計的優越は主張せず、採用判断には3 seed反復を推奨する。"]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
