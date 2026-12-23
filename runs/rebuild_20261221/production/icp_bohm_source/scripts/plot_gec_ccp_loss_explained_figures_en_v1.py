#!/usr/bin/env python3
"""Create clean English figures and a separate interpretation guide for the GEC-CCP loss sweep."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("runs/gec_ccp_loss_coefficient_sweep_v1")
SOURCE = ROOT / "evaluation" / "coefficient_metrics.csv"
OUT = ROOT / "evaluation" / "explained_figures_en"
TERMS = ("gradient_weight", "multiscale_weight", "boundary_weight")
NAMES = {"gradient_weight": "Gradient loss", "multiscale_weight": "Multiscale loss", "boundary_weight": "Boundary loss"}
ADOPTED = {"gradient_weight": .10, "multiscale_weight": .05, "boundary_weight": .25}
COLORS = {"gradient_weight": "#009E73", "multiscale_weight": "#7E57C2", "boundary_weight": "#D55E00"}
FIELDS = ("ne", "ni", "Te", "phi")


def load_rows() -> list[dict[str, str]]:
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=260)
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.svg")
    plt.close(fig)


def setup_axis(ax, title: str) -> None:
    ax.tick_params(axis="both", which="major", labelsize=14, length=5, width=1.1)
    ax.grid(alpha=.22)


def coefficient_plot(rows, term: str, stem: str) -> None:
    subset = sorted((r for r in rows if r["coefficient"] == term), key=lambda r: float(r["value_num"]))
    x = np.asarray([float(r["value_num"]) for r in subset])
    quality = np.asarray([float(r["spatial_quality"]) for r in subset])
    adopted_idx = int(np.argmin(np.abs(x - ADOPTED[term])))
    change = 100.0 * (quality / quality[adopted_idx] - 1.0)
    # h/w ~= 0.70: readable as a vertically stacked conference-slide panel.
    fig, ax = plt.subplots(figsize=(8.6, 6.0), constrained_layout=True)
    setup_axis(ax, f"{NAMES[term]} coefficient sensitivity")
    ax.axhline(0, color="#555555", lw=1)
    ax.plot(x, change, "o-", color=COLORS[term], lw=5.5, ms=13)
    ax.axvline(ADOPTED[term], color="#333333", lw=3.2, ls="--", zorder=2)
    for idx, (xi, yi) in enumerate(zip(x, change)):
        x_offset, align = 0, "center"
        # Separate the two near-zero labels in the multiscale panel.
        if term == "multiscale_weight" and idx == 0:
            x_offset, align = -8, "right"
        elif term == "multiscale_weight" and idx == adopted_idx:
            x_offset, align = 10, "left"
        ax.annotate(f"{yi:+.1f}%", (xi, yi),
                    xytext=(x_offset, 10 if yi >= 0 else -18),
                    textcoords="offset points", ha=align, fontsize=13)
    ax.set_xlabel(f"{NAMES[term]} coefficient", fontsize=15, labelpad=8)
    ax.set_ylabel("Spatial error change [%]", fontsize=15, labelpad=9)
    ax.set_xticks(x); ax.margins(y=.20)
    save(fig, stem)


def slide_stack_plot(rows, by_term: dict, contribution: list[float]) -> None:
    """Combine Figures 01--04 as a readable vertical conference graphic."""
    # A portrait canvas prevents four vertically stacked panels from collapsing.
    fig, axes = plt.subplots(4, 1, figsize=(14.25, 14.2), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=.16, hspace=.12)

    # Row 1: compact leave-one-term-out bars.
    ax = axes[0]
    order = np.argsort(contribution)
    ordered_terms = [TERMS[i] for i in order]
    values = np.asarray(contribution)[order]
    bars = ax.barh(np.arange(3), values, color=[COLORS[t] for t in ordered_terms], height=.52)
    ax.set_yticks(np.arange(3), [NAMES[t].replace(" loss", "") for t in ordered_terms])
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xlabel("Spatial error increase after removal [%]", fontsize=30, labelpad=8)
    ax.bar_label(bars, labels=[f"+{v:.1f}%" for v in values], padding=4,
                 fontsize=30, fontweight="bold")
    ax.grid(axis="x", alpha=.22)

    # Rows 2--4: coefficient sensitivities with the same compact visual grammar.
    panel_titles = {
        "gradient_weight": "02  Gradient-loss sensitivity",
        "multiscale_weight": "03  Multiscale-loss sensitivity",
        "boundary_weight": "04  Boundary-loss sensitivity",
    }
    # Match the visible top-to-bottom order of the first panel.
    sensitivity_terms = list(reversed(ordered_terms))
    for ax, term in zip(axes[1:], sensitivity_terms):
        subset = sorted((r for r in rows if r["coefficient"] == term),
                        key=lambda r: float(r["value_num"]))
        x = np.asarray([float(r["value_num"]) for r in subset])
        quality = np.asarray([float(r["spatial_quality"]) for r in subset])
        adopted_idx = int(np.argmin(np.abs(x - ADOPTED[term])))
        change = 100.0 * (quality / quality[adopted_idx] - 1.0)
        ax.axhline(0, color="#666666", lw=.9)
        ax.axvline(ADOPTED[term], color="#333333", lw=3.2, ls="--")
        ax.plot(x, change, "o-", color=COLORS[term], lw=5.5, ms=12)
        for idx, (xi, yi) in enumerate(zip(x, change)):
            xoff, align = 0, "center"
            if term == "multiscale_weight" and idx == 0:
                xoff, align = -5, "right"
            elif term == "multiscale_weight" and idx == adopted_idx:
                xoff, align = 7, "left"
            ax.annotate(f"{yi:+.1f}%", (xi, yi), xytext=(xoff, 8 if yi >= 0 else -18),
                        textcoords="offset points", ha=align, fontsize=26)
        ax.set_ylabel("Error change [%]", fontsize=28, labelpad=10)
        ax.set_xlabel(f"{NAMES[term]} coefficient", fontsize=30, labelpad=8)
        ax.set_xticks(x)
        ax.margins(y=.23)
        ax.grid(alpha=.22)

    for ax in axes:
        ax.tick_params(axis="both", labelsize=27, length=6, width=1.5)
    save(fig, "00_slide_layout_figures_01_to_04")


def two_panel_slide(rows, by_term: dict, contribution: list[float], terms: tuple[str, ...], stem: str) -> None:
    """Make a practical 16:9 conference slide containing two large panels."""
    fig, axes = plt.subplots(2, 1, figsize=(13.333, 7.5), constrained_layout=True)
    fig.get_layout_engine().set(h_pad=.08, hspace=.07)
    panel_no = {"gradient_weight": "02", "multiscale_weight": "03", "boundary_weight": "04"}

    for ax, term in zip(axes, terms):
        if term == "contribution":
            order = np.argsort(contribution)
            ordered_terms = [TERMS[i] for i in order]
            values = np.asarray(contribution)[order]
            bars = ax.barh(np.arange(3), values, color=[COLORS[t] for t in ordered_terms], height=.55)
            ax.set_yticks(np.arange(3), [NAMES[t].replace(" loss", "") for t in ordered_terms])
            ax.set_xlim(0, max(values) * 1.18)
            ax.set_xlabel("Spatial error increase after removal [%]", fontsize=15)
            ax.bar_label(bars, labels=[f"+{v:.1f}%" for v in values], padding=5,
                         fontsize=15, fontweight="bold")
            ax.grid(axis="x", alpha=.22)
        else:
            subset = sorted((r for r in rows if r["coefficient"] == term),
                            key=lambda r: float(r["value_num"]))
            x = np.asarray([float(r["value_num"]) for r in subset])
            quality = np.asarray([float(r["spatial_quality"]) for r in subset])
            adopted_idx = int(np.argmin(np.abs(x - ADOPTED[term])))
            change = 100.0 * (quality / quality[adopted_idx] - 1.0)
            ax.axhline(0, color="#666666", lw=1)
            ax.axvline(ADOPTED[term], color="#333333", lw=2.5, ls="--")
            ax.plot(x, change, "o-", color=COLORS[term], lw=4.0, ms=10.5)
            for xi, yi in zip(x, change):
                ax.annotate(f"{yi:+.1f}%", (xi, yi), xytext=(0, 7 if yi >= 0 else -17),
                            textcoords="offset points", ha="center", fontsize=12)
            ax.set_ylabel("Error change [%]", fontsize=14)
            ax.set_xlabel(f"{NAMES[term]} coefficient", fontsize=15)
            ax.set_xticks(x)
            ax.margins(y=.22)
            ax.grid(alpha=.22)
        ax.tick_params(axis="both", labelsize=13)
    save(fig, stem)


def main() -> int:
    rows = load_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    by_term = {term: {float(r["value_num"]): r for r in rows if r["coefficient"] == term} for term in TERMS}
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 14,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })

    # Figure 1: direct leave-one-term-out contribution.
    contribution = []
    for term in TERMS:
        q_adopted = float(by_term[term][ADOPTED[term]]["spatial_quality"])
        q_removed = float(by_term[term][0.0]["spatial_quality"])
        contribution.append(100.0 * (q_removed - q_adopted) / q_adopted)
    order = np.argsort(contribution)
    ordered_terms = [TERMS[i] for i in order]
    values = np.asarray(contribution)[order]
    fig, ax = plt.subplots(figsize=(8.6, 6.0), constrained_layout=True)
    setup_axis(ax, "Leave-one-term-out effect on spatial quality")
    bars = ax.barh(np.arange(3), values, color=[COLORS[t] for t in ordered_terms], height=.58)
    ax.set_yticks(np.arange(3), [NAMES[t] for t in ordered_terms])
    ax.set_xlabel("Spatial error increase [%]", fontsize=15, labelpad=8)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.grid(axis="x", alpha=.22); ax.set_xlim(0, max(values)*1.23)
    ax.bar_label(bars, labels=[f"+{v:.1f}%" for v in values], padding=5, fontsize=15, fontweight="bold")
    save(fig, "01_leave_one_term_out_contribution")

    # Figures 2-4: independent coefficient curves.
    coefficient_plot(rows, "gradient_weight", "02_gradient_coefficient_sensitivity")
    coefficient_plot(rows, "multiscale_weight", "03_multiscale_coefficient_sensitivity")
    coefficient_plot(rows, "boundary_weight", "04_boundary_coefficient_sensitivity")
    slide_stack_plot(rows, by_term, contribution)
    two_panel_slide(rows, by_term, contribution, ("contribution", "gradient_weight"),
                    "00A_slide_figures_01_02")
    two_panel_slide(rows, by_term, contribution, ("multiscale_weight", "boundary_weight"),
                    "00B_slide_figures_03_04")

    # Figure 5: field-level change after removal.
    delta = np.asarray([
        [(float(by_term[t][0.0][f"r2_{field}"]) - float(by_term[t][ADOPTED[t]][f"r2_{field}"])) * 1e4
         for field in FIELDS]
        for t in TERMS
    ])
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 6.1), sharey=True, constrained_layout=True)
    for ax, term, values_for_term in zip(axes, TERMS, delta):
        colors = ["#C44E52" if value < 0 else "#4C72B0" for value in values_for_term]
        bars = ax.bar(np.arange(4), values_for_term, color=colors, width=.64)
        ax.axhline(0, color="black", lw=.9)
        ax.set_xticks(np.arange(4), [r"$n_e$", r"$n_i$", r"$T_e$", r"$\phi$"])
        ax.set_title(NAMES[term], color=COLORS[term], fontsize=16, fontweight="bold")
        ax.tick_params(axis="both", labelsize=13)
        ax.grid(axis="y", alpha=.22)
        ax.bar_label(bars, labels=[f"{value:+.2f}" for value in values_for_term], padding=3, fontsize=12)
    axes[0].set_ylabel(r"Point-accuracy change  ($\Delta R^2\times10^4$)", fontsize=15)
    save(fig, "05_fieldwise_effect_of_removal")

    # Figure 6: one conventional bar chart showing the metric disagreement.
    adopted_boundary = by_term["boundary_weight"][.25]
    removed_boundary = by_term["boundary_weight"][0.0]
    q_relative = 100.0 * (
        float(removed_boundary["spatial_quality"]) / float(adopted_boundary["spatial_quality"]) - 1.0
    )
    r2_adopted = np.mean([float(adopted_boundary[f"r2_{field}"]) for field in FIELDS])
    r2_removed = np.mean([float(removed_boundary[f"r2_{field}"]) for field in FIELDS])
    r2_relative = 100.0 * (r2_removed / r2_adopted - 1.0)
    fig, ax = plt.subplots(figsize=(8.8, 5.8), constrained_layout=True)
    setup_axis(ax, "Boundary-loss removal: point vs spatial metrics")
    values = [r2_relative, q_relative]
    bars = ax.barh([0, 1], values, color=["#4C72B0", COLORS["boundary_weight"]], height=.55)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks([0, 1], [r"Mean plasma-region $R^2$", "Spatial quality score"])
    ax.set_xlabel("Metric change after removing boundary loss [%]", fontsize=15, labelpad=8)
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(axis="x", alpha=.22); ax.set_xlim(min(-.8, r2_relative-.5), q_relative*1.22)
    ax.bar_label(bars, labels=[f"{r2_relative:+.4f}%", f"{q_relative:+.1f}%"], padding=6,
                 fontsize=14, fontweight="bold")
    save(fig, "06_point_metric_vs_spatial_metric")

    guide = f"""# Interpretation guide: GEC-CCP loss-coefficient figures

## Experimental design

- Model: FFNO.
- Seed: 413.
- Training data: 54 cases in the interpolation lane.
- The data split, optimizer, epoch budget, model architecture, and validation-based checkpoint-selection rule are fixed.
- One coefficient is varied at a time while the other two remain at their adopted values:
  - gradient: {ADOPTED['gradient_weight']:.2f};
  - multiscale: {ADOPTED['multiscale_weight']:.2f};
  - boundary: {ADOPTED['boundary_weight']:.2f}.
- Test metrics are used for reporting only, not checkpoint selection.

## Contribution method

The reported contribution is a one-factor-at-a-time leave-one-term-out sensitivity. For term j,

```text
C_j [%] = 100 * (Q_j(lambda_j=0) - Q_adopted) / Q_adopted
```

where `Q` is the fixed held-out spatial-quality score and lower is better. The other two coefficients remain at their adopted values. Therefore, a positive `C_j` means that removing term j worsens spatial reconstruction.

This is a conditional ablation effect, not a percentage decomposition. The three values are not additive and must not be summed to 100%. It is also not a Shapley value because coefficient interactions and all possible term orderings are not averaged.

The coefficient-sensitivity curves use

```text
S_j(lambda) [%] = 100 * (Q_j(lambda) - Q_adopted) / Q_adopted.
```

The field-wise plots use

```text
Delta R2_(j,k) = 10^4 * (R2_(j removed,k) - R2_(adopted,k)).
```

## Figure 1 — Leave-one-term-out contribution

Question: Which spatial loss term is necessary?

Interpretation:
- Boundary loss: removing it worsens spatial quality by {contribution[2]:.1f}%; this is the largest conditional contribution.
- Gradient loss: removing it worsens spatial quality by {contribution[0]:.1f}%; it provides a meaningful continuity constraint.
- Multiscale loss: removing it changes spatial quality by only {contribution[1]:.1f}% at the adopted operating point; it acts as a weak auxiliary regularizer.

## Figure 2 — Gradient coefficient

Question: How strongly should spatial gradients be constrained?

Interpretation: spatial quality improves monotonically from 0 to 0.50 in this single-seed FFNO experiment. The adopted value 0.10 is conservative. Values 0.25–0.50 require multi-seed confirmation before adoption.

## Figure 3 — Multiscale coefficient

Question: How strongly should coarse spatial structure be constrained?

Interpretation: 0.05 is the best tested value. Coefficients of 0.10 and above degrade spatial quality, consistent with excessive coarse-scale regularization suppressing useful local structure.

## Figure 4 — Boundary coefficient

Question: How strongly should boundary-local accuracy be emphasized?

Interpretation: zero boundary weight produces a large degradation, 0.25 is the best tested value, and 0.50 degrades performance again. Boundary supervision is necessary but can become over-constraining.

## Figure 5 — Field-wise removal effect

Question: Which plasma variable changes when each term is removed?

Interpretation: removing the gradient loss produces the clearest point-accuracy reduction for electron temperature. The boundary-loss effect is not reliably represented by global field-wise R2 because boundary pixels form a small subset of the plasma domain.

## Figure 6 — Point metric versus spatial metric

Question: Why is a global point metric insufficient?

Interpretation: after removing boundary loss, mean plasma-region R2 changes by {r2_relative:+.4f}% and can appear slightly better, whereas the spatial-quality score becomes {q_relative:.1f}% worse. A global point metric can therefore miss degradation localized near physically important boundaries.

## Statistical limitation

These are deterministic, single-seed conditional sensitivities. They support mechanism interpretation, not a statistical superiority claim. Multi-seed repetitions are required before changing the adopted coefficients.
"""
    (OUT / "INTERPRETATION_GUIDE.md").write_text(guide, encoding="utf-8")
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
