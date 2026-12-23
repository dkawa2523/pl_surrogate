#!/usr/bin/env python
"""Plot the isolated Formal-200 epoch COMSOL comparison figures.

This script reads only the frozen representative inference pack produced by
``evaluate_formal_200epoch.py``.  It does not train a model, rerun COMSOL, or
modify the conference-continuity figures.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
EVALUATION = (
    ROOT
    / "reports/icp_conference_materials/icp_uno_epoch500_four_model_v47"
    / "formal_200epoch/unknown_structure_eval"
)
OUTPUT = EVALUATION.parent / "figure_00_comsol"
V43_RAW = ROOT / "data/outputs_icp_v43_structure_600"

MODELS = ("formal_dimension", "formal_sdf")
MODEL_LABELS = {
    "formal_dimension": "Formal Dimension\n(7 dimension variables)",
    "formal_sdf": "Formal SDF\n(geometry field)",
}
CASES = (
    "v43_te_n4_variant_1__center",
    "v43_te_n4_variant_2__center",
    "v43_te_n4_variant_3__center",
)
CASE_TITLES = (
    "A  Unequal spacing",
    "B  Height + size combination",
    "C  Coupled spacing / height / size",
)

INK = "#172033"
MID = "#667085"
GRID = "#D8DDE6"
WHITE = "#FFFFFF"
COIL = "#4C78A8"
DIMENSION_COLOR = "#0072B2"
SDF_COLOR = "#D55E00"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.9,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _key(model: str, case_id: str, field: str) -> str:
    return f"{model}__{case_id}__{field}"


def _layout(case_id: str) -> list[dict[str, str]]:
    return _read_csv(V43_RAW / "structure/coil_layout" / f"{case_id}__coil_layout.csv")


def _geometry_panel(ax: plt.Axes, case_id: str) -> None:
    active = [row for row in _layout(case_id) if int(row["active"]) == 1]
    for row in active:
        ax.add_patch(
            patches.Rectangle(
                (float(row["r_min"]), float(row["z_min"])),
                float(row["width"]),
                float(row["height"]),
                facecolor=COIL,
                edgecolor=INK,
                linewidth=0.8,
            )
        )
        ax.text(
            float(row["r_center"]),
            float(row["z_center"]),
            str(row["coil_index"]),
            ha="center",
            va="center",
            color=WHITE,
            fontsize=8,
            fontweight="bold",
        )
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(14.0, 21.0)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color=GRID, linewidth=0.55, alpha=0.7)
    ax.set_xlabel("radius r [cm]")
    ax.set_ylabel("coil height z [cm]")


def _metric_lookup(
    rows: list[dict[str, str]], metric: str = "ni_rel_l2_pct"
) -> dict[tuple[str, str], float]:
    return {
        (row["model"], row["case_id"]): float(row[metric])
        for row in rows
        if row["model"] in MODELS and row["case_id"] in CASES
    }


def _field(pack: Any, model: str, case_id: str, name: str) -> np.ndarray:
    return np.asarray(pack[_key(model, case_id, name)], dtype=np.float64)


def _save(fig: plt.Figure, stem: str) -> list[str]:
    paths: list[str] = []
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in (("png", {"dpi": 210}), ("svg", {}), ("pdf", {})):
        path = OUTPUT / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        paths.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    return paths


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.035, 0.985, title, ha="left", va="top", fontsize=20, fontweight="bold")
    fig.text(0.035, 0.946, subtitle, ha="left", va="top", fontsize=10.5, color=MID)


def figure_00(pack: Any, case_rows: list[dict[str, str]]) -> list[str]:
    """Direct geometry/COMSOL/Dimension/SDF comparison on one physical scale."""

    rel_l2 = _metric_lookup(case_rows)
    row_labels = (
        "Coil geometry",
        "COMSOL\n(reference)",
        MODEL_LABELS["formal_dimension"],
        MODEL_LABELS["formal_sdf"],
    )
    fig, axes = plt.subplots(
        4,
        3,
        figsize=(15.8, 12.8),
        gridspec_kw={"height_ratios": [0.55, 1.0, 1.0, 1.0]},
        constrained_layout=False,
    )
    _header(
        fig,
        "Unknown coil structures: direct comparison with COMSOL (Formal, 200 epochs)",
        "Same three held-out cases and one shared physical color scale.  The annotation is plasma-domain relative L2; lower is better.",
    )

    truth_fields = [_field(pack, MODELS[0], case_id, "ni_truth") for case_id in CASES]
    vmax = float(
        np.nanquantile(np.concatenate([field.reshape(-1) for field in truth_fields]), 0.995)
        / 1.0e17
    )
    vmax = max(vmax, 0.1)
    mappable = None

    for column, (case_id, title) in enumerate(zip(CASES, CASE_TITLES)):
        axes[0, column].set_title(title, fontsize=14, fontweight="bold", pad=10)
        _geometry_panel(axes[0, column], case_id)

        for row_index, model in enumerate(("truth", *MODELS), start=1):
            source_model = MODELS[0] if model == "truth" else model
            field_name = "ni_truth" if model == "truth" else "ni_prediction"
            field = _field(pack, source_model, case_id, field_name) / 1.0e17
            mask = _field(pack, source_model, case_id, "mask").astype(bool)
            r = _field(pack, source_model, case_id, "r_coords")
            z = _field(pack, source_model, case_id, "z_coords")
            displayed = np.where(mask, np.maximum(field, 0.0), np.nan)
            mappable = axes[row_index, column].pcolormesh(
                r,
                z,
                displayed,
                shading="auto",
                cmap="viridis",
                vmin=0.0,
                vmax=vmax,
                rasterized=True,
            )
            axes[row_index, column].set_xlim(float(np.nanmin(r)), float(np.nanmax(r)))
            axes[row_index, column].set_ylim(float(np.nanmin(z)), float(np.nanmax(z)))
            axes[row_index, column].set_aspect("equal", adjustable="box")

            if model != "truth":
                axes[row_index, column].text(
                    0.98,
                    0.96,
                    f"relative L2 = {rel_l2[(model, case_id)]:.1f}%",
                    transform=axes[row_index, column].transAxes,
                    ha="right",
                    va="top",
                    fontsize=9.5,
                    bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
                )
            if row_index < 3:
                axes[row_index, column].set_xticklabels([])
            else:
                axes[row_index, column].set_xlabel("radius r [cm]")
            if column > 0:
                axes[row_index, column].set_yticklabels([])
            else:
                axes[row_index, column].set_ylabel("plasma height z [cm]")

    for row_index, label in enumerate(row_labels):
        axes[row_index, 0].text(
            -0.34,
            0.5,
            label,
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
            fontsize=11,
            fontweight="bold" if row_index in (0, 1) else "normal",
        )

    if mappable is not None:
        cbar_ax = fig.add_axes([0.92, 0.075, 0.015, 0.79])
        cbar = fig.colorbar(mappable, cax=cbar_ax)
        cbar.set_label(r"ion density $n_i$ [$10^{17}$ m$^{-3}$]")
    fig.subplots_adjust(left=0.18, right=0.90, top=0.905, bottom=0.055, hspace=0.23, wspace=0.08)
    return _save(fig, "00_formal_200epoch_comsol_comparison")


def figure_00b(pack: Any, case_rows: list[dict[str, str]]) -> list[str]:
    """Signed error maps in the same units and scale for both representations."""

    rel_l2 = _metric_lookup(case_rows)
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 7.4), constrained_layout=False)
    _header(
        fig,
        "Where does each model differ from COMSOL?",
        r"Signed error = prediction - COMSOL in $10^{17}$ m$^{-3}$.  Red is overprediction; blue is underprediction; all panels share one scale.",
    )

    errors: dict[tuple[str, str], np.ndarray] = {}
    valid_values: list[np.ndarray] = []
    for model in MODELS:
        for case_id in CASES:
            truth = _field(pack, model, case_id, "ni_truth") / 1.0e17
            pred = _field(pack, model, case_id, "ni_prediction") / 1.0e17
            mask = _field(pack, model, case_id, "mask").astype(bool)
            error = np.where(mask, pred - truth, np.nan)
            errors[(model, case_id)] = error
            valid_values.append(np.abs(error[np.isfinite(error)]))
    error_limit = float(np.nanquantile(np.concatenate(valid_values), 0.995))
    error_limit = max(error_limit, 0.01)
    mappable = None

    for column, (case_id, title) in enumerate(zip(CASES, CASE_TITLES)):
        for row_index, model in enumerate(MODELS):
            r = _field(pack, model, case_id, "r_coords")
            z = _field(pack, model, case_id, "z_coords")
            ax = axes[row_index, column]
            mappable = ax.pcolormesh(
                r,
                z,
                errors[(model, case_id)],
                shading="auto",
                cmap="RdBu_r",
                vmin=-error_limit,
                vmax=error_limit,
                rasterized=True,
            )
            ax.set_xlim(float(np.nanmin(r)), float(np.nanmax(r)))
            ax.set_ylim(float(np.nanmin(z)), float(np.nanmax(z)))
            ax.set_aspect("equal", adjustable="box")
            ax.text(
                0.98,
                0.96,
                f"relative L2 = {rel_l2[(model, case_id)]:.1f}%",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=9.5,
                bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.85, "pad": 2.0},
            )
            if row_index == 0:
                ax.set_title(title, fontsize=13, fontweight="bold", pad=9)
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("radius r [cm]")
            if column > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("plasma height z [cm]")

    for row_index, model in enumerate(MODELS):
        axes[row_index, 0].text(
            -0.34,
            0.5,
            MODEL_LABELS[model] + "\nerror",
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
            fontsize=11,
        )
    if mappable is not None:
        cbar_ax = fig.add_axes([0.92, 0.095, 0.015, 0.75])
        cbar = fig.colorbar(mappable, cax=cbar_ax)
        cbar.set_label(r"prediction - COMSOL [$10^{17}$ m$^{-3}$]")
    fig.subplots_adjust(left=0.18, right=0.90, top=0.85, bottom=0.08, hspace=0.20, wspace=0.08)
    return _save(fig, "00b_formal_200epoch_comsol_error_maps")


def figure_01(pack: Any, case_rows: list[dict[str, str]]) -> list[str]:
    """Wafer-near radial Bohm-flux profiles for the same three cases."""

    errors = _metric_lookup(case_rows, "bohm_profile_rel_l2_pct")
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.9), sharey=True, constrained_layout=False)
    fig.text(
        0.035,
        0.985,
        "Wafer-near 1-D Bohm flux: direct comparison with COMSOL (Formal, 200 epochs)",
        ha="left",
        va="top",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.035,
        0.895,
        "Radial profile averaged over the 10 plasma-grid layers nearest the wafer and 20 equal-area radial bins.  All panels share one y-axis.",
        ha="left",
        va="top",
        fontsize=10.5,
        color=MID,
    )
    styles = {
        "formal_dimension": {
            "color": DIMENSION_COLOR,
            "linestyle": ":",
            "marker": "^",
            "label": "Formal Dimension",
        },
        "formal_sdf": {
            "color": SDF_COLOR,
            "linestyle": "--",
            "marker": "s",
            "label": "Formal SDF",
        },
    }

    all_profiles: list[np.ndarray] = []
    for case_id in CASES:
        all_profiles.append(_field(pack, MODELS[0], case_id, "bohm_profile_truth"))
        for model in MODELS:
            all_profiles.append(_field(pack, model, case_id, "bohm_profile_prediction"))
    lower = float(min(np.nanmin(profile) for profile in all_profiles))
    upper = float(max(np.nanmax(profile) for profile in all_profiles))
    padding = max(0.06 * (upper - lower), 1.0)

    for ax, case_id, title in zip(axes, CASES, CASE_TITLES):
        radius = _field(pack, MODELS[0], case_id, "radial_centers")
        truth = _field(pack, MODELS[0], case_id, "bohm_profile_truth")
        ax.plot(
            radius,
            truth,
            color=INK,
            linewidth=3.0,
            marker="o",
            markersize=4.5,
            markerfacecolor=WHITE,
            markeredgewidth=1.2,
            label="COMSOL",
            zorder=10,
        )
        for model in MODELS:
            style = styles[model]
            prediction = _field(pack, model, case_id, "bohm_profile_prediction")
            ax.plot(
                radius,
                prediction,
                color=str(style["color"]),
                linestyle=str(style["linestyle"]),
                linewidth=2.4,
                marker=str(style["marker"]),
                markersize=4.5,
                markevery=2,
                label=f"{style['label']}  ({errors[(model, case_id)]:.1f}%)",
            )
        ax.set_title(title, fontsize=13, fontweight="bold", pad=9)
        ax.set_xlabel("wafer radius r [cm]")
        ax.set_ylim(lower - padding, upper + padding)
        ax.grid(True, color=GRID, linewidth=0.65, alpha=0.78)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(20, 20), useMathText=True)
        ax.legend(loc="best", fontsize=8.8, frameon=True)
    axes[0].set_ylabel(r"Bohm ion flux $\Gamma_i$ [m$^{-2}$ s$^{-1}$]")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.73, bottom=0.16, wspace=0.10)
    return _save(fig, "01_formal_200epoch_wafer_bohm_profiles")


def main() -> int:
    _style()
    pack_path = EVALUATION / "representative_predictions.npz"
    metrics_path = EVALUATION / "case_metrics_unknown75.csv"
    if not pack_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(
            "Run evaluate_formal_200epoch.py before plotting; representative outputs are missing."
        )
    pack = np.load(pack_path, allow_pickle=False)
    rows = _read_csv(metrics_path)
    outputs = {
        "00_direct_comparison": figure_00(pack, rows),
        "00b_signed_error_maps": figure_00b(pack, rows),
        "01_wafer_bohm_profiles": figure_01(pack, rows),
    }
    manifest = {
        "purpose": "Direct visual comparison of Formal Dimension and Formal SDF predictions against frozen COMSOL fields.",
        "models": {
            "formal_dimension": {"training_epochs": 200, "selected_epoch": 36},
            "formal_sdf": {"training_epochs": 200, "selected_epoch": 152},
        },
        "representative_cases": list(CASES),
        "source_prediction_pack": str(pack_path.relative_to(ROOT)),
        "source_case_metrics": str(metrics_path.relative_to(ROOT)),
        "field_metric": "plasma-domain relative L2 of physical ion density",
        "figure_00_color_scale": "one physical scale across all COMSOL and prediction panels; vmax is the 99.5th percentile of the three COMSOL fields",
        "figure_00b_color_scale": "one symmetric physical signed-error scale across both models and all three cases; limit is the 99.5th percentile of absolute error",
        "figure_01_profile": "Bohm flux calculated from ni and Te, averaged over the 10 plasma-grid layers nearest the wafer and 20 equal-area radial bins; one shared y-axis",
        "scope_caveat": "The three columns are representative examples. Population-level claims use all 75 frozen unknown-structure cases.",
        "outputs": outputs,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
