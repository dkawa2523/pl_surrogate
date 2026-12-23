#!/usr/bin/env python3
"""Create one-question-per-figure explanations for the GEC-CCP loss sweep."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("runs/gec_ccp_loss_coefficient_sweep_v1")
SOURCE = ROOT / "evaluation" / "coefficient_metrics.csv"
OUT = ROOT / "evaluation" / "explained_figures"
TERMS = ("gradient_weight", "multiscale_weight", "boundary_weight")
JP = {"gradient_weight": "空間勾配Loss", "multiscale_weight": "マルチスケールLoss", "boundary_weight": "境界近傍Loss"}
SHORT = {"gradient_weight": "勾配", "multiscale_weight": "マルチスケール", "boundary_weight": "境界"}
ADOPTED = {"gradient_weight": .10, "multiscale_weight": .05, "boundary_weight": .25}
COLORS = {"gradient_weight": "#0072B2", "multiscale_weight": "#009E73", "boundary_weight": "#D55E00"}
FIELDS = ("ne", "ni", "Te", "phi")


def load() -> list[dict[str, str]]:
    with SOURCE.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def save(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=260)
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)


def heading(fig, question: str, purpose: str) -> None:
    fig.suptitle(question, fontsize=20, fontweight="bold", y=.965)
    fig.text(.5, .895, f"この図で示すこと：{purpose}", ha="center", fontsize=11.5, color="#555555")


def coefficient_figure(data, term: str, stem: str, conclusion: str) -> None:
    subset = sorted((r for r in data if r["coefficient"] == term), key=lambda r: float(r["value_num"]))
    x = np.array([float(r["value_num"]) for r in subset])
    q = np.array([float(r["spatial_quality"]) for r in subset])
    adopted_i = int(np.argmin(abs(x - ADOPTED[term])))
    change = 100 * (q / q[adopted_i] - 1)
    fig, ax = plt.subplots(figsize=(9.4, 5.8), constrained_layout=False)
    fig.subplots_adjust(left=.13, right=.95, bottom=.20, top=.78)
    heading(fig, f"{JP[term]}の係数はいくつが適切か？", "係数を変えたときの空間分布品質の変化")
    ax.axhline(0, color="#555555", lw=1)
    ax.plot(x, change, "o-", lw=3, ms=9, color=COLORS[term])
    ax.scatter([x[adopted_i]], [change[adopted_i]], marker="*", s=300, color="#F0B000", edgecolor="black", zorder=5)
    for xi, yi in zip(x, change):
        ax.annotate(f"{yi:+.1f}%", (xi, yi), xytext=(0, 10 if yi >= 0 else -18), textcoords="offset points", ha="center", fontsize=10)
    ax.set_xlabel("Loss係数"); ax.set_ylabel("本採用値に対する空間品質変化 [%]\n正：悪化　負：改善")
    ax.set_xticks(x); ax.grid(alpha=.23); ax.margins(y=.18)
    fig.text(.84, .825, "★ 本採用値", ha="center", fontsize=10)
    fig.text(.5, .055, conclusion, ha="center", va="center", fontsize=11.3, fontweight="bold",
             color=COLORS[term], bbox=dict(boxstyle="round,pad=.45", facecolor="#F7F7F7", edgecolor=COLORS[term]))
    save(fig, stem)


def main() -> int:
    data = load()
    OUT.mkdir(parents=True, exist_ok=True)
    by_term = {term: {float(r["value_num"]): r for r in data if r["coefficient"] == term} for term in TERMS}
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Yu Gothic", "Meiryo", "DejaVu Sans"],
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })

    # 01: only the necessity question.
    removal = []
    for term in TERMS:
        qa = float(by_term[term][ADOPTED[term]]["spatial_quality"])
        removal.append(100 * (float(by_term[term][0.0]["spatial_quality"]) / qa - 1))
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    fig.subplots_adjust(left=.23, right=.94, bottom=.16, top=.78)
    heading(fig, "どのLoss項が空間分布の再現に必要か？", "各項を1つだけ除去したときの悪化量を比較")
    order = np.argsort(removal)
    vals = np.asarray(removal)[order]; ordered = [TERMS[i] for i in order]
    bars = ax.barh(np.arange(3), vals, color=[COLORS[t] for t in ordered], height=.56)
    ax.set_yticks(np.arange(3), [JP[t] for t in ordered])
    ax.set_xlabel("そのLoss項を除去したときの空間品質悪化 [%]")
    ax.grid(axis="x", alpha=.23); ax.set_xlim(0, max(vals)*1.25)
    ax.bar_label(bars, labels=[f"+{v:.1f}%" for v in vals], padding=6, fontsize=14, fontweight="bold")
    ax.text(.98, .06, "結論：境界近傍Lossの寄与が最も大きい", transform=ax.transAxes, ha="right", fontsize=13,
            fontweight="bold", color=COLORS["boundary_weight"])
    save(fig, "01_which_loss_is_necessary")

    # 02-04: one coefficient and one conclusion per figure.
    coefficient_figure(data, "gradient_weight", "02_gradient_coefficient",
                       "0〜0.5で単調改善。本採用0.10は保守的で、0.25〜0.50を複数seedで確認する価値がある")
    coefficient_figure(data, "multiscale_weight", "03_multiscale_coefficient",
                       "0.05が最良。0.10以上では悪化し、強い粗視化拘束は逆効果")
    coefficient_figure(data, "boundary_weight", "04_boundary_coefficient",
                       "0.25が最良。境界項は必要だが、0.50まで強めると過剰拘束")

    # 05: only the field question, removal relative to adopted.
    delta = np.array([
        [(float(by_term[t][0.0][f"r2_{v}"]) - float(by_term[t][ADOPTED[t]][f"r2_{v}"])) * 1e4 for v in FIELDS]
        for t in TERMS
    ])
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.7), sharey=True)
    fig.subplots_adjust(left=.09, right=.98, bottom=.19, top=.75, wspace=.15)
    heading(fig, "各Loss項は、どの物理量に影響するか？", "Loss項を除去したときの物理量別R²変化")
    for ax, term, values in zip(axes, TERMS, delta):
        colors = ["#C44E52" if v < 0 else "#4C72B0" for v in values]
        bars = ax.bar(np.arange(4), values, color=colors, width=.64)
        ax.axhline(0, color="black", lw=.9); ax.set_xticks(np.arange(4), [r"$n_e$", r"$n_i$", r"$T_e$", r"$\phi$"])
        ax.set_title(JP[term], color=COLORS[term], fontweight="bold"); ax.grid(axis="y", alpha=.22)
        ax.bar_label(bars, labels=[f"{v:+.2f}" for v in values], padding=3, fontsize=9)
    axes[0].set_ylabel(r"項を除去したときの $\Delta R^2\times10^4$\n負：精度低下　正：精度上昇")
    fig.text(.5, .06, r"結論：勾配Lossは主に $T_e$、境界Lossは全体R²では効果を判断できない",
             ha="center", fontsize=12.5, fontweight="bold")
    save(fig, "05_which_field_is_affected")

    # 06: the metric trap, expressed as two direct statements instead of mixed axes.
    adopted_b = by_term["boundary_weight"][.25]; removed_b = by_term["boundary_weight"][0.0]
    q_change = 100 * (float(removed_b["spatial_quality"]) / float(adopted_b["spatial_quality"]) - 1)
    r2a = np.mean([float(adopted_b[f"r2_{v}"]) for v in FIELDS])
    r2r = np.mean([float(removed_b[f"r2_{v}"]) for v in FIELDS])
    fig, ax = plt.subplots(figsize=(10.6, 5.8)); ax.axis("off")
    heading(fig, "なぜ通常のR²だけではLossの効果を判断できないか？", "境界Lossを除去した同じ予測を、2種類の評価で見る")
    ax.add_patch(plt.Rectangle((.06, .25), .40, .42, transform=ax.transAxes, facecolor="#F5F5F5", edgecolor="#777777", lw=1.5))
    ax.add_patch(plt.Rectangle((.54, .25), .40, .42, transform=ax.transAxes, facecolor="#FFF4ED", edgecolor=COLORS["boundary_weight"], lw=2.5))
    ax.text(.26, .59, "全画素平均R²", transform=ax.transAxes, ha="center", fontsize=14, fontweight="bold")
    ax.text(.26, .45, f"{r2a:.6f}  →  {r2r:.6f}", transform=ax.transAxes, ha="center", fontsize=18)
    ax.text(.26, .33, "わずかに改善して見える", transform=ax.transAxes, ha="center", fontsize=12, color="#4C72B0")
    ax.text(.74, .59, "空間品質指標", transform=ax.transAxes, ha="center", fontsize=14, fontweight="bold")
    ax.text(.74, .45, f"+{q_change:.1f}% 悪化", transform=ax.transAxes, ha="center", fontsize=24, fontweight="bold", color=COLORS["boundary_weight"])
    ax.text(.74, .33, "境界・勾配・局所分布の崩れを検出", transform=ax.transAxes, ha="center", fontsize=12)
    ax.text(.5, .73, "同じ境界Loss除去runを2種類の指標で評価", transform=ax.transAxes,
            ha="center", fontsize=11, color="#555555")
    ax.text(.5, .12, "結論：点精度が高くても、物理的に重要な局所分布が正しいとは限らない",
            transform=ax.transAxes, ha="center", fontsize=14, fontweight="bold")
    save(fig, "06_why_r2_is_not_enough")

    guide = """# GEC-CCP Loss係数グラフの使い方

各図は1つの質問だけに答えます。発表では01→06の順に使うことを想定しています。

## 01_which_loss_is_necessary
- 質問: どのLoss項が必要か。
- 横軸: その項だけを0にしたときのheld-out test空間品質の悪化率。
- 示すこと: 境界11.0%、勾配2.6%、マルチスケール0.1%。境界項の寄与が最大。
- 発表文: 「各項を1つずつ外すと、境界項を外した場合に最も大きく空間品質が崩れました。」

## 02_gradient_coefficient
- 質問: 勾配係数はいくつが適切か。
- 縦軸: 本採用0.10に対する空間品質変化。負が改善。
- 示すこと: 0〜0.5で単調改善。本採用値は保守的。
- 発表文: 「勾配項は今回の範囲では強めるほど改善しましたが、単一seedなので変更前に再現性確認が必要です。」

## 03_multiscale_coefficient
- 質問: マルチスケール係数はいくつが適切か。
- 示すこと: 0.05が最良。0.10以上では悪化し、強すぎる粗視化拘束は逆効果。

## 04_boundary_coefficient
- 質問: 境界係数はいくつが適切か。
- 示すこと: 0では大幅悪化、0.25が最良、0.5も悪化。必要だが強すぎてもいけない。

## 05_which_field_is_affected
- 質問: 各Loss項はどの物理量に効くか。
- 縦軸: 項を外したときの物理量別R²差。負は精度低下。
- 示すこと: 勾配項の点R²効果は特にTeに現れる。境界項の価値は全体R²では見えない。

## 06_why_r2_is_not_enough
- 質問: なぜ通常のR²だけでは不十分か。
- 示すこと: 境界Lossを外すと平均R²はわずかに改善して見えるが、空間品質は11%悪化する。
- 発表文: 「平均指標だけでは、画素数の少ない境界領域の崩れを見逃します。」

## 注意
寄与率はOATによる非加算的感度です。3項の寄与率を足して100%と解釈しません。単一seedのため統計的優越ではなく機構理解用の結果です。
"""
    (OUT / "GRAPH_GUIDE.md").write_text(guide, encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
