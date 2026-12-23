#!/usr/bin/env python3
"""Create a direct, contribution-first conference graphic for GEC-CCP losses."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec


ROOT = Path("runs/gec_ccp_loss_coefficient_sweep_v1")
SOURCE = ROOT / "evaluation" / "coefficient_metrics.csv"
OUT = ROOT / "evaluation" / "conference"
TERMS = ("gradient_weight", "multiscale_weight", "boundary_weight")
NAMES = {"gradient_weight": "空間勾配", "multiscale_weight": "マルチスケール", "boundary_weight": "境界近傍"}
ENGLISH = {"gradient_weight": "Gradient", "multiscale_weight": "Multiscale", "boundary_weight": "Boundary"}
SYMBOLS = {"gradient_weight": r"$0.10\,L_\nabla$", "multiscale_weight": r"$0.05\,L_{MS}$", "boundary_weight": r"$0.25\,L_B$"}
ADOPTED = {"gradient_weight": .10, "multiscale_weight": .05, "boundary_weight": .25}
COLORS = {"gradient_weight": "#0072B2", "multiscale_weight": "#009E73", "boundary_weight": "#D55E00"}
FIELDS = ("ne", "ni", "Te", "phi")


def load() -> list[dict[str, str]]:
    with SOURCE.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def label(ax, value: str) -> None:
    ax.text(-.08, 1.08, value, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")


def main() -> int:
    rows = load()
    by_term = {term: {float(r["value_num"]): r for r in rows if r["coefficient"] == term} for term in TERMS}
    removal, strong = [], []
    field_delta = []
    for term in TERMS:
        adopted = by_term[term][ADOPTED[term]]
        removed = by_term[term][0.0]
        high = by_term[term][0.5]
        qa = float(adopted["spatial_quality"])
        removal.append(100 * (float(removed["spatial_quality"]) / qa - 1))
        strong.append(100 * (float(high["spatial_quality"]) / qa - 1))
        field_delta.append([(float(removed[f"r2_{v}"]) - float(adopted[f"r2_{v}"])) * 1e4 for v in FIELDS])

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Yu Gothic", "Meiryo", "DejaVu Sans"],
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(15.8, 8.9), facecolor="white")
    gs = GridSpec(2, 3, figure=fig, height_ratios=(1.0, 1.08), width_ratios=(1.0, 1.0, 1.15),
                  left=.065, right=.975, bottom=.08, top=.88, wspace=.27, hspace=.34)
    fig.suptitle("各Loss項は何に効くのか：項を外したときの直接的な影響", fontsize=21, fontweight="bold", y=.96)
    fig.text(.5, .91, "同一FFNO・同一split・同一seedで、対象項だけを0にした反実仮想比較",
             ha="center", fontsize=11, color="#555555")

    # A: contribution = degradation after removing each term.
    ax_a = fig.add_subplot(gs[0, :2])
    order = np.argsort(removal)
    y = np.arange(3)
    vals = np.asarray(removal)[order]
    terms_ordered = [TERMS[i] for i in order]
    ax_a.hlines(y, 0, vals, color=[COLORS[t] for t in terms_ordered], lw=7, alpha=.35)
    ax_a.scatter(vals, y, s=180, color=[COLORS[t] for t in terms_ordered], edgecolor="white", linewidth=1.5, zorder=3)
    ax_a.set_yticks(y, [f"{ENGLISH[t]}  {SYMBOLS[t]}" for t in terms_ordered])
    ax_a.set_xlabel("その項を外したときの空間品質悪化 [%]  →  大きいほど寄与が大きい")
    ax_a.set_title("Loss項の直接寄与：leave-one-term-out", fontweight="bold")
    ax_a.grid(axis="x", alpha=.22); ax_a.set_xlim(-.5, max(removal) * 1.22)
    for yi, value in zip(y, vals):
        ax_a.text(value + .25, yi, f"+{value:.1f}%", va="center", fontsize=14, fontweight="bold")
    label(ax_a, "A")

    # B: compact answer cards bind numeric contribution to physical role.
    ax_b = fig.add_subplot(gs[0, 2]); ax_b.axis("off"); label(ax_b, "B")
    ax_b.set_title("直接読める役割", loc="left", fontweight="bold", pad=10)
    roles = {
        "boundary_weight": ("局所境界を守る主役", "除去で +11.0% 悪化\n全画素R²だけでは見えない"),
        "gradient_weight": ("連続性・傾きを改善", "除去で +2.6% 悪化\n特に $T_e$ に有効"),
        "multiscale_weight": ("粗視化形状を弱く補助", "除去影響は +0.1%\n強すぎると過平滑化"),
    }
    y0 = .88
    for term in ("boundary_weight", "gradient_weight", "multiscale_weight"):
        title, body = roles[term]
        ax_b.add_patch(plt.Rectangle((.02, y0-.22), .96, .19, transform=ax_b.transAxes,
                                     facecolor="#F8F8F8", edgecolor=COLORS[term], lw=2.4))
        ax_b.text(.06, y0-.085, title, transform=ax_b.transAxes, fontsize=13, fontweight="bold",
                  color=COLORS[term], va="center")
        ax_b.text(.06, y0-.16, body, transform=ax_b.transAxes, fontsize=10, color="#333333", va="center")
        y0 -= .27

    # C: field-wise consequence of removal only (no distracting strong rows).
    ax_c = fig.add_subplot(gs[1, :2])
    arr = np.asarray(field_delta)
    vmax = max(abs(float(arr.min())), abs(float(arr.max())))
    im = ax_c.imshow(arr, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_c.set_xticks(np.arange(4), [r"$n_e$", r"$n_i$", r"$T_e$", r"$\phi$"])
    ax_c.set_yticks(np.arange(3), [r"$L_\nabla$ removed", r"$L_{MS}$ removed", r"$L_B$ removed"])
    ax_c.set_title(r"項を外すと、どの物理量が変わるか  ($\Delta R^2\times10^4$)", fontweight="bold")
    for i in range(3):
        for j in range(4):
            ax_c.text(j, i, f"{arr[i,j]:+.2f}", ha="center", va="center",
                      color="white" if abs(arr[i,j]) > .55*vmax else "black", fontsize=12, fontweight="bold")
    cb = fig.colorbar(im, ax=ax_c, fraction=.028, pad=.025)
    cb.set_label("青：R²上昇　赤：R²低下")
    label(ax_c, "C")

    # D: too-strong test makes the usable range immediately visible.
    ax_d = fig.add_subplot(gs[1, 2]); label(ax_d, "D")
    x = np.arange(3)
    bars = ax_d.bar(x, strong, color=[COLORS[t] for t in TERMS], width=.63)
    ax_d.axhline(0, color="black", lw=1)
    ax_d.set_xticks(x, ["勾配", "MS", "境界"])
    ax_d.set_ylabel("Spatial-quality change at λ=0.5 [%]")
    ax_d.set_title("強くすれば良いとは限らない", fontweight="bold")
    ax_d.grid(axis="y", alpha=.22)
    ax_d.bar_label(bars, labels=[f"{v:+.1f}%" for v in strong], padding=3, fontsize=12, fontweight="bold")
    ax_d.text(.5, .06, "勾配：追加検証候補 / MS・境界：0.5は過剰",
              transform=ax_d.transAxes, ha="center", va="bottom", fontsize=9.5,
              bbox=dict(boxstyle="round,pad=.45", facecolor="#F5F5F5", edgecolor="#BBBBBB"))

    fig.text(.065, .025,
             "注：寄与はOAT除去による非加算的な感度であり、3項の百分率を足し合わせるものではない。Spatial qualityは点値・勾配・マルチスケール・境界・case-tailを固定定義で評価。",
             fontsize=8.7, color="#666666")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"gec_ccp_loss_direct_effect_v1.{suffix}", dpi=260 if suffix == "png" else None)
    plt.close(fig)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
