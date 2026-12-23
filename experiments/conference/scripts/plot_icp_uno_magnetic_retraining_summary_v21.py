#!/usr/bin/env python3
"""Plot the audited v18-v21 magnetic retraining progression."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
REPORT_ROOT = ROOT / "reports/icp_conference_materials"
OUT = REPORT_ROOT / "uno_sdf_magnetic_field_v21"
VERSIONS = ("v18", "v19", "v20", "v21")
LABELS = (
    "log |B|\nplasma mask",
    "physical |B|\nplasma mask",
    "physical |B|\nfull EM",
    "magnetic energy\nfull EM",
)
INK = "#172033"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GRID = "#D8DDE6"


def _load() -> tuple[np.ndarray, np.ndarray]:
    absolute: list[float] = []
    response: list[float] = []
    for version in VERSIONS:
        path = REPORT_ROOT / f"uno_sdf_magnetic_field_{version}/evaluation_summary.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        shifted = [row for row in payload["metrics"] if row["case"] != "anchor"]
        absolute.append(float(np.mean([row["physical_relative_l2_pct"] for row in shifted])))
        response.append(
            float(100.0 * np.mean([row["sdf_to_truth_response_norm_ratio"] for row in shifted]))
        )
    return np.asarray(absolute), np.asarray(response)


def _save(fig: plt.Figure) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (("png", {"dpi": 210}), ("pdf", {}), ("svg", {})):
        fig.savefig(OUT / f"05_retraining_progress_and_remaining_gap.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def main() -> None:
    absolute, response = _load()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 11,
            "axes.edgecolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.73, bottom=0.22, wspace=0.28)
    fig.text(0.08, 0.95, "Magnetic-specific retraining improved amplitude, but not structure response", fontsize=20, fontweight="bold", va="top")
    fig.text(0.08, 0.875, "Means over the two pre-declared shifted COMSOL cases; no shifted case was added to training.", fontsize=11, color="#667085", va="top")
    x = np.arange(len(VERSIONS))
    colors = ["#AAB2C0", "#8793A6", "#52647E", ORANGE]
    axes[0].bar(x, absolute, color=colors, edgecolor=INK, linewidth=0.7)
    axes[0].set_title("Absolute field error decreased", fontweight="bold")
    axes[0].set_ylabel("Mean relative L2 error (%)\nlower is better")
    axes[0].set_ylim(0, 95)
    for i, value in enumerate(absolute):
        axes[0].text(i, value + 2.2, f"{value:.1f}%", ha="center")
    axes[1].bar(x, response, color=colors, edgecolor=INK, linewidth=0.7)
    axes[1].axhline(100.0, color=BLUE, linestyle="--", linewidth=1.8, label="COMSOL response = 100%")
    axes[1].set_title("Predicted structure response remains nearly flat", fontweight="bold")
    axes[1].set_ylabel("Predicted / COMSOL response magnitude (%)")
    axes[1].set_ylim(0, 112)
    axes[1].legend(frameon=False, loc="upper left")
    for i, value in enumerate(response):
        axes[1].text(i, value + 2.2, f"{value:.1f}%", ha="center")
    for axis in axes:
        axis.set_xticks(x, LABELS)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    _save(fig)


if __name__ == "__main__":
    main()
