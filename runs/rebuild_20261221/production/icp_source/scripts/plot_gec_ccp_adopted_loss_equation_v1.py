#!/usr/bin/env python3
"""Render the adopted GEC-CCP supervised loss equations for conference slides."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


OUT = Path("runs/gec_ccp_loss_coefficient_sweep_v1/evaluation/explained_figures_en")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    equations = [
        (0.92, 30, r"$\mathcal{L}_{\mathrm{total}}="
                   r"\mathcal{L}_{\mathrm{Huber}}+0.10\,\mathcal{L}_{\nabla}"
                   r"+0.05\,\mathcal{L}_{\mathrm{MS}}+0.25\,\mathcal{L}_{\mathrm{B}}$"),
        (0.72, 25, r"$\mathcal{L}_{\mathrm{Huber}}="
                   r"\frac{1}{|\mathcal{M}|}\sum_{p\in\mathcal{M}}h_1(\hat y_p-y_p),\qquad"
                   r"h_1(e)=\frac{1}{2}e^2\ (|e|\leq1),\quad |e|-\frac{1}{2}\ (|e|>1)$"),
        (0.50, 25, r"$\mathcal{L}_{\nabla}="
                   r"\frac{1}{2}\sum_{q\in\{x,y\}}\frac{1}{|\mathcal{E}_q|}"
                   r"\sum_{p\in\mathcal{E}_q}h_1\!\left(D_q\hat y_p-D_qy_p\right)$"),
        (0.31, 25, r"$\mathcal{L}_{\mathrm{MS}}="
                   r"\frac{1}{2}\sum_{s\in\{2,4\}}\frac{1}{|\mathcal{M}_s|}"
                   r"\sum_{p\in\mathcal{M}_s}h_1\!\left(P_s(\hat y)_p-P_s(y)_p\right)$"),
        (0.13, 25, r"$\mathcal{L}_{\mathrm{B}}="
                   r"\frac{1}{|\mathcal{B}_2|}\sum_{p\in\mathcal{B}_2}h_1(\hat y_p-y_p),\qquad"
                   r"\mathcal{B}_2=\{p\in\mathcal{M}:|d_p|\leq2\ \mathrm{px}\}$"),
    ]

    fig = plt.figure(figsize=(16, 9), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    for y, size, equation in equations:
        ax.text(0.055, y, equation, fontsize=size, ha="left", va="center", color="black")
    ax.text(0.055, 0.035,
            r"$\mathcal{M}$: plasma mask,  $D_q$: finite difference,  $P_s$: masked average pooling,  $d_p$: wall distance",
            fontsize=18, ha="left", va="center", color="#333333")

    stem = OUT / "07_adopted_loss_equations"
    fig.savefig(stem.with_suffix(".png"), dpi=240, bbox_inches="tight", pad_inches=.22)
    fig.savefig(OUT / "07_adopted_loss_equations_transparent.png", dpi=240,
                bbox_inches="tight", pad_inches=.22, transparent=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.22)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=.22)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
