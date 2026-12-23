#!/usr/bin/env python
"""Create direct, conference-readable figures from the completed v48 study."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = ROOT / "reports/icp_conference_materials/icp_uno_causal_response_v48"
DATASET = ROOT / "data/outputs_icp_stage4_plus_v43_vacuum_q3_v45"
V43 = ROOT / "data/outputs_icp_v43_structure_600"
MODELS = (
    "D0_formal_dimension",
    "E0_formal_sdf",
    "E1_causal_em",
    "E2_causal_em_pair",
    "E3_causal_em_pair_inventory",
)
LABELS = {
    "D0_formal_dimension": "Dimension",
    "E0_formal_sdf": "Formal SDF",
    "E1_causal_em": "SDF + EM bottleneck",
    "E2_causal_em_pair": "SDF + EM + response",
    "E3_causal_em_pair_inventory": "SDF + EM + response + inventory",
}
COLORS = {
    "D0_formal_dimension": "#6E6E6E",
    "E0_formal_sdf": "#0072B2",
    "E1_causal_em": "#009E73",
    "E2_causal_em_pair": "#E69F00",
    "E3_causal_em_pair_inventory": "#CC79A7",
}
CASES = (
    "v43_te_n4_variant_1__center",
    "v43_te_n4_variant_2__center",
    "v43_te_n4_variant_3__center",
)
CASE_LABELS = ("Unknown spacing", "Unknown height / size", "Coupled change")
SEEDS = (411, 823, 1237)


def _save(fig, name: str) -> None:
    REPORT.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT / f"{name}.png", dpi=190, bbox_inches="tight", facecolor="white")
    fig.savefig(REPORT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _representative(model: str, seed: int):
    path = REPORT / "per_run" / model / f"seed_{seed}" / "representative_predictions.npz"
    return np.load(path, allow_pickle=False)


def _metadata() -> dict[str, dict[str, str]]:
    with (DATASET / "design_metadata_v43.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _coords(pack, case: str) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(pack[f"{case}__r_coords"]), np.asarray(pack[f"{case}__z_coords"])


def _extent(r: np.ndarray, z: np.ndarray) -> list[float]:
    rr = r[0] if r.ndim == 2 else r
    zz = z[:, 0] if z.ndim == 2 else z
    return [float(rr.min()), float(rr.max()), float(zz.min()), float(zz.max())]


def figure_00(case_metrics: pd.DataFrame) -> None:
    rows = 2 + len(MODELS)
    fig, axes = plt.subplots(rows, len(CASES), figsize=(11.8, 15.5), sharex="col", sharey="col")
    metadata = _metadata()
    exemplar = _representative(MODELS[0], SEEDS[0])
    all_truth = np.concatenate(
        [np.asarray(exemplar[f"{case}__ni_truth"], dtype=float).reshape(-1) for case in CASES]
    )
    vmax = float(np.nanquantile(all_truth[all_truth > 0.0], 0.995))
    norm = Normalize(vmin=0.0, vmax=vmax)
    image = None
    for col, (case, title) in enumerate(zip(CASES, CASE_LABELS, strict=True)):
        r, z = _coords(exemplar, case)
        extent = _extent(r, z)
        mask = np.asarray(exemplar[f"{case}__mask"], dtype=bool)
        axes[0, col].imshow(mask, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1, alpha=0.24)
        layout = V43 / metadata[case]["coil_layout_csv"]
        with layout.open("r", encoding="utf-8-sig", newline="") as handle:
            for coil in csv.DictReader(handle):
                if int(float(coil["active"])) != 1:
                    continue
                axes[0, col].add_patch(
                    Rectangle(
                        (float(coil["r_min"]), float(coil["z_min"])),
                        float(coil["width"]),
                        float(coil["height"]),
                        facecolor="#D55E00",
                        edgecolor="black",
                        linewidth=0.7,
                    )
                )
        axes[0, col].set_title(title, fontsize=11)
        truth = np.asarray(exemplar[f"{case}__ni_truth"], dtype=float)
        image = axes[1, col].imshow(truth, origin="lower", extent=extent, cmap="viridis", norm=norm, aspect="auto")
        for row, model in enumerate(MODELS, start=2):
            predictions = np.stack(
                [np.asarray(_representative(model, seed)[f"{case}__ni_prediction"], dtype=float) for seed in SEEDS]
            )
            median_prediction = np.median(predictions, axis=0)
            axes[row, col].imshow(
                median_prediction, origin="lower", extent=extent, cmap="viridis", norm=norm, aspect="auto"
            )
            values = case_metrics.loc[
                (case_metrics["model"] == model) & (case_metrics["case_id"] == case), "ni_rel_l2_pct"
            ].to_numpy(dtype=float)
            axes[row, col].text(
                0.98,
                0.04,
                f"3-seed median error {np.median(values):.1f}%",
                transform=axes[row, col].transAxes,
                ha="right",
                va="bottom",
                fontsize=7.5,
                color="white",
                bbox={"facecolor": "black", "alpha": 0.55, "pad": 2, "edgecolor": "none"},
            )
    row_labels = ["Coil geometry", "COMSOL", *(LABELS[model] for model in MODELS)]
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(f"{label}\nz [cm]", fontsize=9)
    for axis in axes[-1]:
        axis.set_xlabel("r [cm]")
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes, location="right", fraction=0.018, pad=0.015)
        colorbar.set_label("Ion density $n_i$ [m$^{-3}$]; common scale")
    fig.suptitle(
        "00  Unknown coil structures: COMSOL vs three-seed UNO predictions",
        fontsize=15,
        x=0.06,
        ha="left",
    )
    fig.text(
        0.06,
        0.965,
        "Each model panel is the pixelwise median of seeds 411, 823, and 1237. Lower annotated error is better.",
        fontsize=9,
        ha="left",
    )
    _save(fig, "00_unknown_structure_field_comparison_three_seed")


def figure_01(case_metrics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=True)
    for axis, case, title in zip(axes, CASES, CASE_LABELS, strict=True):
        exemplar = _representative(MODELS[0], SEEDS[0])
        radius = np.asarray(exemplar[f"{case}__radial_centers"], dtype=float)
        truth = np.asarray(exemplar[f"{case}__bohm_profile_truth"], dtype=float)
        axis.plot(radius, truth, color="black", linewidth=2.6, label="COMSOL", zorder=10)
        for model in MODELS:
            profiles = np.stack(
                [
                    np.asarray(
                        _representative(model, seed)[f"{case}__bohm_profile_prediction"], dtype=float
                    )
                    for seed in SEEDS
                ]
            )
            axis.fill_between(
                radius,
                np.min(profiles, axis=0),
                np.max(profiles, axis=0),
                color=COLORS[model],
                alpha=0.10,
                linewidth=0,
            )
            axis.plot(radius, np.median(profiles, axis=0), color=COLORS[model], linewidth=1.5, label=LABELS[model])
        axis.set_title(title)
        axis.set_xlabel("Wafer radius r [cm]")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Bohm ion flux $\Gamma_i$ [m$^{-2}$ s$^{-1}$]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.07), frameon=False)
    fig.suptitle("01  Wafer Bohm-flux profiles for the same unknown structures", x=0.06, ha="left", fontsize=15)
    _save(fig, "01_bohm_profiles_three_seed")


def _simple_error_figure(summary: pd.DataFrame, metrics: tuple[str, str], titles: tuple[str, str], name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    x = np.arange(len(MODELS))
    for axis, metric, title in zip(axes, metrics, titles, strict=True):
        selected = summary.loc[
            (summary["layout_kind"] == "all_unknown") & (summary["metric"] == metric)
        ]
        for position, model in enumerate(MODELS):
            row = selected.loc[selected["model"] == model].iloc[0]
            center = float(row["seed_median_of_case_medians"])
            low = float(row["seed_min_of_case_medians"])
            high = float(row["seed_max_of_case_medians"])
            axis.errorbar(
                position,
                center,
                yerr=[[center - low], [high - center]],
                fmt="o",
                markersize=7,
                capsize=5,
                color=COLORS[model],
            )
            axis.text(position, high, f"{center:.1f}", ha="center", va="bottom", fontsize=8)
        axis.set_xticks(x, [LABELS[model] for model in MODELS], rotation=24, ha="right")
        axis.set_ylabel("Relative L2 error [%] — lower is better")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.22)
    fig.suptitle(name.replace("_", " "), x=0.06, ha="left", fontsize=15)
    _save(fig, name)


def figure_03_family(summary: pd.DataFrame) -> None:
    families = ("unknown_gap_topology", "unseen_rank_height_size", "coupled_transform")
    labels = ("Spacing", "Height / size", "Coupled")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5))
    x = np.arange(len(MODELS))
    width = 0.24
    for axis, metric, title in zip(
        axes,
        ("ni_rel_l2_pct", "bohm_profile_rel_l2_pct"),
        ("Ion-density error by unknown family", "Bohm-profile error by unknown family"),
        strict=True,
    ):
        for index, (family, family_label) in enumerate(zip(families, labels, strict=True)):
            values = []
            for model in MODELS:
                row = summary.loc[
                    (summary["model"] == model)
                    & (summary["layout_kind"] == family)
                    & (summary["metric"] == metric)
                ].iloc[0]
                values.append(float(row["seed_median_of_case_medians"]))
            axis.bar(x + (index - 1) * width, values, width=width, label=family_label, alpha=0.85)
        axis.set_xticks(x, [LABELS[model] for model in MODELS], rotation=24, ha="right")
        axis.set_ylabel("Relative L2 error [%]")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    fig.suptitle("03  Accuracy is reported separately for each structural change", x=0.06, ha="left", fontsize=15)
    _save(fig, "03_unknown_family_accuracy_three_seed")


def main() -> int:
    case_metrics = pd.read_csv(REPORT / "case_metrics_unknown75_all_seeds.csv")
    summary = pd.read_csv(REPORT / "three_seed_summary.csv")
    if set(case_metrics["seed"].unique()) != set(SEEDS):
        raise ValueError("three seeds are required before plotting")
    figure_00(case_metrics)
    figure_01(case_metrics)
    _simple_error_figure(
        summary,
        ("ni_rel_l2_pct", "bohm_profile_rel_l2_pct"),
        ("Ion-density field", "Wafer Bohm-flux profile"),
        "02_overall_unknown_accuracy_three_seed",
    )
    figure_03_family(summary)
    _simple_error_figure(
        summary,
        ("ni_delta_rel_l2_pct", "bohm_delta_rel_l2_pct"),
        ("Error in the COMSOL ion-density change", "Error in the COMSOL Bohm-profile change"),
        "04_structural_change_accuracy_three_seed",
    )
    print(REPORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
