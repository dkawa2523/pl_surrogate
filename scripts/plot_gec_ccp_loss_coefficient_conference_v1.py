#!/usr/bin/env python3
"""Build a single-slide conference figure for the GEC-CCP loss-weight sweep."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec


ROOT = Path("runs/gec_ccp_loss_coefficient_sweep_v1")
CSV_PATH = ROOT / "evaluation" / "coefficient_metrics.csv"
OUT = ROOT / "evaluation" / "conference"
COEFS = ("gradient_weight", "multiscale_weight", "boundary_weight")
SHORT = {"gradient_weight": "Gradient", "multiscale_weight": "Multiscale", "boundary_weight": "Boundary"}
SYMBOL = {"gradient_weight": r"$\lambda_\nabla$", "multiscale_weight": r"$\lambda_{MS}$", "boundary_weight": r"$\lambda_B$"}
ADOPTED = {"gradient_weight": .10, "multiscale_weight": .05, "boundary_weight": .25}
COLORS = {"gradient_weight": "#0072B2", "multiscale_weight": "#009E73", "boundary_weight": "#D55E00"}
FIELDS = ("ne", "ni", "Te", "phi")


def rows() -> list[dict[str, str]]:
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def panel_label(ax, label: str) -> None:
    ax.text(-.10, 1.08, label, transform=ax.transAxes, fontsize=15, fontweight="bold", va="top")


def main() -> int:
    data = rows()
    OUT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Yu Gothic", "Meiryo", "DejaVu Sans"],
        "font.size": 10.5, "axes.titleweight": "bold", "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig = plt.figure(figsize=(15.6, 8.8), facecolor="white")
    outer = GridSpec(2, 2, figure=fig, width_ratios=(1.7, 1.0), height_ratios=(1.0, 1.0),
                     left=.055, right=.975, bottom=.075, top=.89, wspace=.18, hspace=.30)
    fig.suptitle("GEC-CCP Loss係数感度：空間分布を改善する項と、強すぎる項", fontsize=20, fontweight="bold", y=.965)
    fig.text(.5, .918, "FFNO / seed 413 / train 54 cases / held-out interpolation test / one-factor-at-a-time",
             ha="center", fontsize=10.5, color="#4D4D4D")

    # A: three directly comparable sensitivity plots.
    gs_a = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0, 0], wspace=.32)
    axes_a = [fig.add_subplot(gs_a[0, i]) for i in range(3)]
    for idx, (ax, coef) in enumerate(zip(axes_a, COEFS)):
        subset = sorted((r for r in data if r["coefficient"] == coef), key=lambda r: float(r["value_num"]))
        x = np.array([float(r["value_num"]) for r in subset])
        q = np.array([float(r["spatial_quality"]) for r in subset])
        qa = q[np.argmin(np.abs(x - ADOPTED[coef]))]
        change = 100 * (q / qa - 1)
        ax.axhspan(-1, 1, color="#EEEEEE", zorder=0)
        ax.axhline(0, color="#777777", lw=.8)
        ax.plot(x, change, "o-", color=COLORS[coef], lw=2.4, ms=6)
        adopted_i = int(np.argmin(np.abs(x - ADOPTED[coef])))
        ax.plot(x[adopted_i], change[adopted_i], marker="*", ms=15, color="#F0B000", mec="black", mew=.6, zorder=5)
        best_i = int(np.argmin(q))
        ax.annotate("best", (x[best_i], change[best_i]), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=COLORS[coef], fontweight="bold")
        ax.set_title(f"{SHORT[coef]}  {SYMBOL[coef]}")
        ax.set_xlabel("coefficient"); ax.grid(alpha=.20)
        if idx == 0:
            ax.set_ylabel("Spatial-quality change [%]\nvs adopted; lower is better")
            panel_label(ax, "A")
    axes_a[0].text(.03, .97, "gray: ±1%", transform=axes_a[0].transAxes, va="top", fontsize=8, color="#777777")

    # B: omission and over-constraint communicate role most directly.
    ax_b = fig.add_subplot(outer[0, 1])
    removal, strong = [], []
    for coef in COEFS:
        by_x = {float(r["value_num"]): r for r in data if r["coefficient"] == coef}
        qa = float(by_x[ADOPTED[coef]]["spatial_quality"])
        removal.append(100 * (float(by_x[0.0]["spatial_quality"]) / qa - 1))
        strong.append(100 * (float(by_x[0.5]["spatial_quality"]) / qa - 1))
    x = np.arange(3); width = .34
    ax_b.bar(x-width/2, removal, width, color="#56B4E9", label="remove: λ=0")
    ax_b.bar(x+width/2, strong, width, color="#E69F00", label="strong: λ=0.5")
    ax_b.axhline(0, color="black", lw=.9)
    ax_b.set_xticks(x, ["Gradient", "Multiscale", "Boundary"])
    ax_b.set_ylabel("Change from adopted [%]\npositive = worse")
    ax_b.set_title("Necessity vs over-constraint")
    ax_b.grid(axis="y", alpha=.22); ax_b.legend(frameon=False, ncol=2, loc="upper left")
    panel_label(ax_b, "B")
    for bars in ax_b.containers:
        ax_b.bar_label(bars, fmt="%+.1f%%", padding=2, fontsize=9)

    # C: field-wise held-out response as a compact heatmap.
    ax_c = fig.add_subplot(outer[1, 0])
    heat, labels = [], []
    for coef in COEFS:
        by_x = {float(r["value_num"]): r for r in data if r["coefficient"] == coef}
        adopted = by_x[ADOPTED[coef]]
        for value, suffix in ((0.0, "remove"), (0.5, "strong")):
            row = by_x[value]
            heat.append([(float(row[f"r2_{v}"]) - float(adopted[f"r2_{v}"])) * 1e4 for v in FIELDS])
            compact = {"gradient_weight": "∇", "multiscale_weight": "MS", "boundary_weight": "B"}[coef]
            labels.append(f"{compact}: {suffix}")
    heat_arr = np.asarray(heat)
    vmax = max(abs(float(np.nanmin(heat_arr))), abs(float(np.nanmax(heat_arr))))
    image = ax_c.imshow(heat_arr, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax_c.set_xticks(np.arange(4), [r"$n_e$", r"$n_i$", r"$T_e$", r"$\phi$"])
    ax_c.set_yticks(np.arange(6), labels)
    ax_c.set_title(r"Which field changes?  $\Delta R^2\times10^4$ relative to adopted")
    for i in range(heat_arr.shape[0]):
        for j in range(heat_arr.shape[1]):
            ax_c.text(j, i, f"{heat_arr[i,j]:+.2f}", ha="center", va="center",
                      color="white" if abs(heat_arr[i,j]) > .55*vmax else "black", fontsize=9)
    cb = fig.colorbar(image, ax=ax_c, fraction=.025, pad=.025); cb.set_label("blue = R² improvement")
    panel_label(ax_c, "C")

    # D: a decision panel, deliberately prose-light.
    ax_d = fig.add_subplot(outer[1, 1]); ax_d.axis("off"); panel_label(ax_d, "D")
    ax_d.set_title("Decision supported by the sweep", loc="left", pad=8)
    cards = [
        ("Boundary 0.25 — retain", "Removing it worsens spatial quality by 11.0%,\nwhile point R² alone fails to reveal the loss.", "#D55E00"),
        ("Multiscale 0.05 — retain weakly", "Best tested value; λ≥0.10 degrades the field,\nmainly through the electron-temperature response.", "#009E73"),
        ("Gradient 0.10 — conservative", "Quality improves monotonically up to 0.50.\nTest 0.25–0.50 over multiple seeds before adoption.", "#0072B2"),
    ]
    y = .88
    for title, body, color in cards:
        ax_d.add_patch(plt.Rectangle((.02, y-.20), .96, .18, transform=ax_d.transAxes,
                                     facecolor="#F7F7F7", edgecolor=color, lw=2))
        ax_d.text(.055, y-.065, title, transform=ax_d.transAxes, color=color, fontweight="bold", fontsize=12, va="center")
        ax_d.text(.055, y-.14, body, transform=ax_d.transAxes, color="#333333", fontsize=9.5, va="center")
        y -= .255
    ax_d.text(.02, .04, "Caution: single-seed OAT sensitivity; not a statistical or interaction claim.",
              transform=ax_d.transAxes, fontsize=8.5, color="#666666")

    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"gec_ccp_loss_coefficient_conference_v1.{suffix}", dpi=260 if suffix == "png" else None)
    plt.close(fig)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
