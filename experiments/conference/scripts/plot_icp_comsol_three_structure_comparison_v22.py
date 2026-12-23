#!/usr/bin/env python3
"""Compare saved COMSOL magnetic fields for left/original/right coil structures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.conference.scripts import evaluate_icp_uno_sdf_magnetic_field_v18 as base  # noqa: E402


OUT = ROOT / "reports/icp_conference_materials/uno_sdf_magnetic_field_v21"
TRUTH = ROOT / "artifacts/comsol_validation/uno_sdf_magnetic_v18"


def _relative_l2_change(field: np.ndarray, anchor: np.ndarray, valid: np.ndarray) -> float:
    return float(
        100.0
        * np.linalg.norm((np.asarray(field) - np.asarray(anchor))[valid])
        / max(np.linalg.norm(np.asarray(anchor)[valid]), 1.0e-30)
    )


def _save(fig: plt.Figure, stem: str) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    for suffix, kwargs in (("png", {"dpi": 210}), ("pdf", {}), ("svg", {})):
        path = OUT / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def main() -> None:
    base._style()
    truth, r, z, valid = base._load_truth(TRUTH)
    anchor = truth["anchor"]
    all_positive = np.concatenate([truth[name][valid] for name in base.CASES])
    all_positive = all_positive[all_positive > 0.0]
    field_norm = colors.LogNorm(
        vmin=max(float(np.quantile(all_positive, 0.01)), 1.0e-4),
        vmax=float(np.quantile(all_positive, 0.995)),
    )
    deltas = {name: truth[name] - anchor for name in base.CASES}
    shifted_abs = np.concatenate(
        [np.abs(deltas[name][valid]) for name in ("left_shift", "right_shift")]
    )
    delta_limit = float(np.quantile(shifted_abs, 0.995))
    delta_norm = colors.TwoSlopeNorm(vmin=-delta_limit, vcenter=0.0, vmax=delta_limit)
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]

    fig = plt.figure(figsize=(14.2, 10.0))
    grid = fig.add_gridspec(
        3,
        3,
        left=0.06,
        right=0.91,
        top=0.85,
        bottom=0.08,
        width_ratios=[0.82, 1.0, 1.0],
        hspace=0.30,
        wspace=0.18,
    )
    fig.text(
        0.065,
        0.965,
        "COMSOL magnetic-field distributions for three coil structures",
        fontsize=19,
        fontweight="bold",
        va="top",
    )
    fig.text(
        0.065,
        0.922,
        "RF magnetic-field amplitude |B| in mT; all rows use one color scale. The right column is the signed change from the original layout.",
        fontsize=10.2,
        color=base.MID,
        va="top",
    )

    field_image = None
    delta_image = None
    metric_rows: list[dict[str, float | str]] = []
    for row_index, name in enumerate(base.CASES):
        change = _relative_l2_change(truth[name], anchor, valid)
        metric_rows.append(
            {
                "case": name,
                "label": base.CASE_LABELS[name],
                "middle_coil_shift_cm": float(base.SHIFT_CM[name]),
                "field_change_relative_anchor_pct": change,
            }
        )

        structure_axis = fig.add_subplot(grid[row_index, 0])
        base._draw_structure(structure_axis, name)
        if row_index == 0:
            structure_axis.set_title("Input structure", fontweight="bold")
            structure_axis.legend(frameon=False, fontsize=7.8, loc="upper left")
        structure_axis.text(
            -0.23,
            0.50,
            base.CASE_LABELS[name],
            transform=structure_axis.transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontweight="bold",
        )

        field_axis = fig.add_subplot(grid[row_index, 1])
        field_image = field_axis.imshow(
            np.ma.masked_where(~valid, truth[name]),
            origin="lower",
            extent=extent,
            cmap="viridis",
            norm=field_norm,
            interpolation="nearest",
            aspect="equal",
        )
        base._overlay_coils(field_axis, name)
        field_axis.set_xlabel("Radius r (cm)")
        field_axis.set_ylabel("Height z (cm)")
        if row_index == 0:
            field_axis.set_title("COMSOL |B|", fontweight="bold")

        delta_axis = fig.add_subplot(grid[row_index, 2])
        delta_image = delta_axis.imshow(
            np.ma.masked_where(~valid, deltas[name]),
            origin="lower",
            extent=extent,
            cmap="coolwarm",
            norm=delta_norm,
            interpolation="nearest",
            aspect="equal",
        )
        base._overlay_coils(delta_axis, name)
        delta_axis.set_xlabel("Radius r (cm)")
        delta_axis.set_yticklabels([])
        if row_index == 0:
            delta_axis.set_title("COMSOL change from original", fontweight="bold")
        annotation = "Reference: 0.0%" if name == "anchor" else f"Change magnitude: {change:.1f}%"
        delta_axis.text(
            0.03,
            0.04,
            annotation,
            transform=delta_axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.8,
            bbox={"facecolor": base.WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 2.0},
        )

    if field_image is not None:
        cax = fig.add_axes([0.93, 0.54, 0.013, 0.27])
        fig.colorbar(field_image, cax=cax, label="|B| (mT)")
    if delta_image is not None:
        cax = fig.add_axes([0.93, 0.15, 0.013, 0.27])
        fig.colorbar(delta_image, cax=cax, label="Change in |B| (mT)")
    fig.text(
        0.91,
        0.025,
        "Source: saved COMSOL 6.4 results; valid electromagnetic domain 248,000 / 264,000 cells.",
        ha="right",
        color=base.MID,
        fontsize=8.6,
    )

    generated = _save(fig, "06_comsol_three_structure_comparison")
    with (OUT / "06_comsol_three_structure_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    contract = {
        "analytical_question": "How does the COMSOL magnetic field change when only the middle coil is shifted?",
        "takeaway": "The field changes by about 39% for both pre-declared shifts and the change is localized around the moved coil but extends through the EM domain.",
        "chart_family": "faceted spatial heatmap",
        "renderer": "standalone Matplotlib SVG/PNG/PDF",
        "rows": 3,
        "field_scale": "shared logarithmic mT scale",
        "difference_scale": "shared signed scale centered at zero",
        "source": (TRUTH / "fields").resolve().as_posix(),
        "generated_files": generated,
    }
    (OUT / "06_comsol_three_structure_chart_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"metrics": metric_rows, **contract}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
