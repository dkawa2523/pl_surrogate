#!/usr/bin/env python
"""Build the isolated seed-1237 E1 evaluation figures and validation report."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = ROOT / "reports/icp_conference_materials/icp_uno_causal_response_v48"
DATASET = ROOT / "data/outputs_icp_stage4_plus_v43_vacuum_q3_v45"
V43 = ROOT / "data/outputs_icp_v43_structure_600"
TRAIN_RUN = ROOT / "runs/icp_uno_causal_response_v48/final/E1_causal_em/seed_1237"
MODELS = ("D0_formal_dimension", "E0_formal_sdf", "E1_causal_em")
LABELS = {
    "D0_formal_dimension": "Dimension",
    "E0_formal_sdf": "Formal SDF",
    "E1_causal_em": "E1: SDF + EM bottleneck",
}
COLORS = {
    "D0_formal_dimension": "#6B7280",
    "E0_formal_sdf": "#0072B2",
    "E1_causal_em": "#E69F00",
}
LINESTYLES = {
    "D0_formal_dimension": "--",
    "E0_formal_sdf": ":",
    "E1_causal_em": "-",
}
MARKERS = {
    "unknown_gap_topology": "o",
    "unseen_rank_height_size": "s",
    "coupled_transform": "^",
}
FAMILIES = (
    "unknown_gap_topology",
    "unseen_rank_height_size",
    "coupled_transform",
)
FAMILY_LABELS = {
    "unknown_gap_topology": "Spacing / topology",
    "unseen_rank_height_size": "Height / size / count",
    "coupled_transform": "Coupled change",
}
CASES = (
    "v43_te_n4_variant_1__center",
    "v43_te_n4_variant_2__center",
    "v43_te_n4_variant_3__center",
)
CASE_LABELS = ("Unknown spacing", "Unknown height / size", "Coupled change")


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#343A40",
        "axes.linewidth": 0.8,
        "xtick.color": "#343A40",
        "ytick.color": "#343A40",
        "text.color": "#202124",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def _save(fig: plt.Figure, name: str) -> list[str]:
    REPORT.mkdir(parents=True, exist_ok=True)
    png = REPORT / f"{name}.png"
    svg = REPORT / f"{name}.svg"
    fig.savefig(png, dpi=210, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [png.relative_to(ROOT).as_posix(), svg.relative_to(ROOT).as_posix()]


def _load_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    case_frames = []
    response_frames = []
    for model in MODELS:
        base = REPORT / "per_run" / model / "seed_1237"
        case_frames.append(pd.read_csv(base / "case_metrics_unknown75.csv"))
        response_frames.append(pd.read_csv(base / "structural_response_metrics_unknown75.csv"))
    cases = pd.concat(case_frames, ignore_index=True)
    responses = pd.concat(response_frames, ignore_index=True)
    return cases, responses


def _representative(model: str) -> np.lib.npyio.NpzFile:
    return np.load(
        REPORT / "per_run" / model / "seed_1237" / "representative_predictions.npz",
        allow_pickle=False,
    )


def _metadata() -> dict[str, dict[str, str]]:
    with (DATASET / "design_metadata_v43.csv").open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _coords(pack: np.lib.npyio.NpzFile, case: str) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(pack[f"{case}__r_coords"]), np.asarray(pack[f"{case}__z_coords"])


def _extent(r: np.ndarray, z: np.ndarray) -> list[float]:
    rr = r[0] if r.ndim == 2 else r
    zz = z[:, 0] if z.ndim == 2 else z
    return [float(rr.min()), float(rr.max()), float(zz.min()), float(zz.max())]


def _rel_l2(truth: np.ndarray, prediction: np.ndarray, mask: np.ndarray | None = None) -> float:
    truth = np.asarray(truth, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if mask is not None:
        active = np.asarray(mask, dtype=bool)
        truth = truth[active]
        prediction = prediction[active]
    return float(100.0 * np.linalg.norm(prediction - truth) / max(np.linalg.norm(truth), 1.0e-30))


def _draw_geometry(axis: plt.Axes, case: str, pack: np.lib.npyio.NpzFile, metadata: dict[str, dict[str, str]]) -> None:
    r, z = _coords(pack, case)
    extent = _extent(r, z)
    mask = np.asarray(pack[f"{case}__mask"], dtype=bool)
    axis.imshow(mask, origin="lower", extent=extent, cmap="Greys", vmin=0, vmax=1, alpha=0.22, aspect="auto")
    layout = V43 / metadata[case]["coil_layout_csv"]
    with layout.open("r", encoding="utf-8-sig", newline="") as handle:
        for coil in csv.DictReader(handle):
            if int(float(coil["active"])) != 1:
                continue
            axis.add_patch(
                Rectangle(
                    (float(coil["r_min"]), float(coil["z_min"])),
                    float(coil["width"]),
                    float(coil["height"]),
                    facecolor="#E69F00",
                    edgecolor="#202124",
                    linewidth=0.8,
                )
            )
    axis.set_xlim(extent[0], extent[1])
    axis.set_ylim(extent[2], extent[3])


def figure_00(cases: pd.DataFrame) -> list[str]:
    pack = _representative("E1_causal_em")
    metadata = _metadata()
    truth_values = []
    error_values = []
    for case in CASES:
        truth = np.asarray(pack[f"{case}__ni_truth"], dtype=float)
        pred = np.asarray(pack[f"{case}__ni_prediction"], dtype=float)
        mask = np.asarray(pack[f"{case}__mask"], dtype=bool)
        truth_values.append(truth[mask])
        error_values.append(np.abs(pred - truth)[mask])
    field_vmax = float(np.quantile(np.concatenate(truth_values), 0.995))
    error_vmax_pct = float(100.0 * np.quantile(np.concatenate(error_values), 0.995) / field_vmax)
    field_norm = Normalize(vmin=0.0, vmax=field_vmax)
    error_norm = Normalize(vmin=0.0, vmax=max(error_vmax_pct, 1.0e-6))

    fig, axes = plt.subplots(4, 3, figsize=(11.7, 11.8), sharex="col", sharey="col")
    field_image = None
    error_image = None
    for col, (case, title) in enumerate(zip(CASES, CASE_LABELS, strict=True)):
        _draw_geometry(axes[0, col], case, pack, metadata)
        axes[0, col].set_title(title, weight="bold")
        r, z = _coords(pack, case)
        extent = _extent(r, z)
        mask = np.asarray(pack[f"{case}__mask"], dtype=bool)
        truth = np.asarray(pack[f"{case}__ni_truth"], dtype=float)
        pred = np.asarray(pack[f"{case}__ni_prediction"], dtype=float)
        truth_show = np.where(mask, truth, np.nan)
        pred_show = np.where(mask, pred, np.nan)
        error_pct = np.where(mask, 100.0 * np.abs(pred - truth) / field_vmax, np.nan)
        field_image = axes[1, col].imshow(
            truth_show, origin="lower", extent=extent, cmap="viridis", norm=field_norm, aspect="auto"
        )
        axes[2, col].imshow(
            pred_show, origin="lower", extent=extent, cmap="viridis", norm=field_norm, aspect="auto"
        )
        error_image = axes[3, col].imshow(
            error_pct, origin="lower", extent=extent, cmap="magma", norm=error_norm, aspect="auto"
        )
        row = cases.loc[(cases["model"] == "E1_causal_em") & (cases["case_id"] == case)].iloc[0]
        axes[2, col].text(
            0.98,
            0.04,
            f"ni error {row['ni_rel_l2_pct']:.2f}%\nBohm error {row['bohm_profile_rel_l2_pct']:.2f}%",
            transform=axes[2, col].transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.62, "pad": 3, "edgecolor": "none"},
        )
    row_labels = ("Coil geometry", "COMSOL $n_i$", "E1 prediction", "Absolute error")
    for row, label in enumerate(row_labels):
        axes[row, 0].set_ylabel(f"{label}\nz [cm]", weight="bold" if row < 3 else "normal")
    for axis in axes[-1]:
        axis.set_xlabel("r [cm]")
    for axis in axes.flat:
        axis.tick_params(labelsize=8)
    if field_image is not None:
        cbar = fig.colorbar(field_image, ax=axes[1:3, :], fraction=0.018, pad=0.018)
        cbar.set_label("Ion density $n_i$ [m$^{-3}$]; common scale")
    if error_image is not None:
        cbar = fig.colorbar(error_image, ax=axes[3, :], fraction=0.018, pad=0.018)
        cbar.set_label("$|E1-COMSOL|$ [% of common COMSOL peak]")
    fig.subplots_adjust(left=0.09, right=0.88, bottom=0.06, top=0.89, hspace=0.20, wspace=0.20)
    fig.suptitle(
        "00  E1 ion-density fields on three frozen unknown structures",
        x=0.055,
        y=0.992,
        ha="left",
        fontsize=15,
    )
    fig.text(
        0.055,
        0.957,
        "Seed 1237; identical color scale for COMSOL and E1. Evaluation cases were not used for training or checkpoint selection.",
        fontsize=9,
        color="#4B5563",
        ha="left",
    )
    return _save(fig, "00_e1_unknown_structure_field_comparison")


def figure_01(cases: pd.DataFrame) -> list[str]:
    packs = {model: _representative(model) for model in MODELS}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.25), sharey=True)
    for axis, case, title in zip(axes, CASES, CASE_LABELS, strict=True):
        pack = packs["E1_causal_em"]
        radius = np.asarray(pack[f"{case}__radial_centers"], dtype=float)
        truth = np.asarray(pack[f"{case}__bohm_profile_truth"], dtype=float)
        axis.plot(radius, truth, color="#111827", linewidth=2.7, label="COMSOL", zorder=10)
        for model in MODELS:
            profile = np.asarray(packs[model][f"{case}__bohm_profile_prediction"], dtype=float)
            axis.plot(
                radius,
                profile,
                color=COLORS[model],
                linestyle=LINESTYLES[model],
                linewidth=2.3 if model == "E1_causal_em" else 1.7,
                label=LABELS[model],
            )
        metric_rows = cases.loc[cases["case_id"] == case].set_index("model")
        text = "\n".join(
            f"{LABELS[m].split(':')[0]}: {float(metric_rows.loc[m, 'bohm_profile_rel_l2_pct']):.2f}%"
            for m in MODELS
        )
        axis.text(
            0.03,
            0.97,
            text,
            transform=axis.transAxes,
            va="top",
            fontsize=7.8,
            bbox={"facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.90, "pad": 3},
        )
        axis.set_title(title, weight="bold")
        axis.set_xlabel("Wafer radius r [cm]")
        axis.grid(axis="y", color="#D1D5DB", alpha=0.55, linewidth=0.7)
        axis.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0].set_ylabel("Bohm ion flux $\\Gamma_i$ [m$^{-2}$ s$^{-1}$]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.22, top=0.79, wspace=0.20)
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.02), frameon=False)
    fig.suptitle(
        "01  Wafer Bohm-flux profiles for the same unknown structures",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=15,
    )
    fig.text(
        0.055,
        0.92,
        "COMSOL is the thick black line; E1 is emphasized. Percentages are profile relative-L2 errors (lower is better).",
        fontsize=9,
        color="#4B5563",
    )
    return _save(fig, "01_e1_bohm_profiles")


def figure_02(cases: pd.DataFrame) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.7))
    specs = (
        ("ni_rel_l2_pct", "Ion-density field", "$n_i$ relative-L2 error [%]"),
        ("bohm_profile_rel_l2_pct", "Wafer Bohm-flux profile", "Bohm-profile relative-L2 error [%]"),
    )
    positions = np.arange(1, len(MODELS) + 1)
    for axis, (metric, title, ylabel) in zip(axes, specs, strict=True):
        values = [cases.loc[cases["model"] == model, metric].to_numpy(float) for model in MODELS]
        bp = axis.boxplot(
            values,
            positions=positions,
            widths=0.58,
            patch_artist=True,
            showfliers=True,
            whis=(10, 90),
            medianprops={"color": "#111827", "linewidth": 1.8},
            whiskerprops={"color": "#6B7280"},
            capprops={"color": "#6B7280"},
            flierprops={"marker": ".", "markersize": 3, "markerfacecolor": "#9CA3AF", "markeredgecolor": "none"},
        )
        for patch, model in zip(bp["boxes"], MODELS, strict=True):
            patch.set_facecolor(COLORS[model])
            patch.set_alpha(0.72)
            patch.set_edgecolor("#374151")
        for pos, model, array in zip(positions, MODELS, values, strict=True):
            median = float(np.median(array))
            p90 = float(np.quantile(array, 0.90))
            axis.text(pos, p90, f"med {median:.2f}\np90 {p90:.2f}", ha="center", va="bottom", fontsize=7.6)
        axis.set_xticks(positions, [LABELS[m] for m in MODELS], rotation=18, ha="right")
        axis.set_ylim(bottom=0.0)
        axis.set_ylabel(ylabel)
        axis.set_title(title, weight="bold")
        axis.grid(axis="y", color="#D1D5DB", alpha=0.6, linewidth=0.7)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.25, top=0.79, wspace=0.20)
    fig.suptitle(
        "02  Error distribution across all 75 frozen unknown structures",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=15,
    )
    fig.text(
        0.055,
        0.92,
        "Boxes show the interquartile range; whiskers are p10-p90. Exact medians and p90 values are labeled.",
        fontsize=9,
        color="#4B5563",
    )
    return _save(fig, "02_e1_unknown75_error_distribution")


def figure_03(cases: pd.DataFrame) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), sharex=True)
    specs = (
        ("ni_rel_l2_pct", "Ion-density field", "$n_i$ relative-L2 error [%]"),
        ("bohm_profile_rel_l2_pct", "Wafer Bohm-flux profile", "Bohm-profile relative-L2 error [%]"),
    )
    x = np.arange(len(FAMILIES), dtype=float)
    offsets = (-0.22, 0.0, 0.22)
    for axis, (metric, title, ylabel) in zip(axes, specs, strict=True):
        for offset, model in zip(offsets, MODELS, strict=True):
            medians = []
            p90s = []
            for family in FAMILIES:
                values = cases.loc[(cases["model"] == model) & (cases["layout_kind"] == family), metric].to_numpy(float)
                medians.append(float(np.median(values)))
                p90s.append(float(np.quantile(values, 0.90)))
            medians_a = np.asarray(medians)
            p90s_a = np.asarray(p90s)
            axis.vlines(x + offset, medians_a, p90s_a, color=COLORS[model], linewidth=1.5, alpha=0.8)
            axis.scatter(
                x + offset,
                medians_a,
                s=52,
                color=COLORS[model],
                edgecolor="#202124",
                linewidth=0.55,
                label=LABELS[model],
                zorder=3,
            )
            axis.scatter(x + offset, p90s_a, s=40, facecolor="white", edgecolor=COLORS[model], linewidth=1.4, zorder=3)
        axis.set_xticks(x, [FAMILY_LABELS[f] for f in FAMILIES], rotation=13, ha="right")
        axis.set_ylim(bottom=0.0)
        axis.set_ylabel(ylabel)
        axis.set_title(title, weight="bold")
        axis.grid(axis="y", color="#D1D5DB", alpha=0.6, linewidth=0.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.25, top=0.79, wspace=0.20)
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.02), frameon=False)
    fig.suptitle(
        "03  Accuracy by type of unseen structural change",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=15,
    )
    fig.text(
        0.055,
        0.92,
        "Filled circles are medians; open circles are p90. Each family contains 25 cases per model.",
        fontsize=9,
        color="#4B5563",
    )
    return _save(fig, "03_e1_unknown_family_accuracy")


def figure_04(cases: pd.DataFrame) -> list[str]:
    fig, axes = plt.subplots(2, 2, figsize=(9.7, 8.7))
    comparisons = ("D0_formal_dimension", "E0_formal_sdf")
    metrics = ("ni_rel_l2_pct", "bohm_profile_rel_l2_pct")
    metric_labels = {"ni_rel_l2_pct": "$n_i$ error [%]", "bohm_profile_rel_l2_pct": "Bohm-profile error [%]"}
    e1 = cases.loc[cases["model"] == "E1_causal_em"].set_index("case_id")
    family_handles = [
        Line2D([0], [0], marker=MARKERS[f], linestyle="none", markerfacecolor="#E69F00", markeredgecolor="#374151", label=FAMILY_LABELS[f])
        for f in FAMILIES
    ]
    for row, metric in enumerate(metrics):
        for col, reference in enumerate(comparisons):
            axis = axes[row, col]
            base = cases.loc[cases["model"] == reference].set_index("case_id")
            ids = sorted(set(e1.index) & set(base.index))
            x_values = base.loc[ids, metric].to_numpy(float)
            y_values = e1.loc[ids, metric].to_numpy(float)
            limit = float(max(np.max(x_values), np.max(y_values)) * 1.06)
            for family in FAMILIES:
                family_ids = [case_id for case_id in ids if e1.loc[case_id, "layout_kind"] == family]
                axis.scatter(
                    base.loc[family_ids, metric],
                    e1.loc[family_ids, metric],
                    marker=MARKERS[family],
                    s=34,
                    color="#E69F00",
                    edgecolor="#374151",
                    linewidth=0.45,
                    alpha=0.82,
                )
            axis.plot([0, limit], [0, limit], color="#111827", linestyle="--", linewidth=1.1)
            axis.set_xlim(0.0, limit)
            axis.set_ylim(0.0, limit)
            axis.set_aspect("equal", adjustable="box")
            wins = float(100.0 * np.mean(y_values < x_values))
            median_delta = float(np.median(y_values - x_values))
            axis.text(
                0.04,
                0.96,
                f"E1 lower in {wins:.1f}% of cases\nmedian change {median_delta:+.2f} pp",
                transform=axis.transAxes,
                va="top",
                fontsize=8.2,
                bbox={"facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.92, "pad": 3},
            )
            axis.set_xlabel(f"{LABELS[reference]} {metric_labels[metric]}")
            axis.set_ylabel(f"E1 {metric_labels[metric]}")
            if row == 0:
                axis.set_title(f"E1 vs {LABELS[reference]}", weight="bold")
            axis.grid(color="#E5E7EB", linewidth=0.6)
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.14, top=0.84, hspace=0.27, wspace=0.25)
    fig.legend(handles=family_handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.02), frameon=False)
    fig.suptitle(
        "04  Paired case-by-case comparison on the same 75 structures",
        x=0.055,
        y=0.988,
        ha="left",
        fontsize=15,
    )
    fig.text(
        0.055,
        0.943,
        "Each point is one identical COMSOL case. Points below the dashed equality line favor E1.",
        fontsize=9,
        color="#4B5563",
    )
    return _save(fig, "04_e1_paired_case_comparison")


def figure_05() -> list[str]:
    history_path = TRAIN_RUN / "models/u_no/eval_protocol/interp/train/scalars/metrics_partial.csv"
    history = pd.read_csv(history_path)
    epoch = history["epoch"].to_numpy(int)
    valid = history["selection_valid_flag"].to_numpy(float) > 0.5
    if not np.any(valid):
        raise ValueError("E1 learning history has no valid validation-selection epochs")
    valid_indices = np.flatnonzero(valid)
    best_index = int(
        valid_indices[
            np.nanargmin(history.loc[valid, "selection_score_group_default"].to_numpy(float))
        ]
    )
    best_epoch = int(epoch[best_index])
    best_score = float(history.iloc[best_index]["selection_score_group_default"])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    axes[0].plot(epoch, history["train_data_loss"], color="#6B7280", linestyle="--", linewidth=1.5, label="Train data loss")
    axes[0].plot(epoch, history["val_data_loss"], color="#E69F00", linewidth=2.0, label="Validation data loss")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch index")
    axes[0].set_ylabel("Loss [normalized]")
    axes[0].set_title("Supervised loss", weight="bold")
    axes[0].legend(frameon=False)
    axes[0].grid(color="#D1D5DB", alpha=0.6, linewidth=0.7)
    axes[1].plot(epoch, history["selection_score_group_default"], color="#0072B2", linewidth=1.8)
    axes[1].axvline(best_epoch, color="#E69F00", linestyle="--", linewidth=1.5)
    axes[1].scatter([best_epoch], [best_score], color="#E69F00", edgecolor="#202124", zorder=3)
    axes[1].text(best_epoch, best_score, f"  selected epoch {best_epoch}\n  score {best_score:.4f}", va="bottom", fontsize=8.5)
    axes[1].set_xlabel("Epoch index")
    axes[1].set_ylabel("Validation selection score [normalized]")
    axes[1].set_title("Checkpoint-selection objective", weight="bold")
    axes[1].grid(color="#D1D5DB", alpha=0.6, linewidth=0.7)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.79, wspace=0.20)
    fig.suptitle(
        "05  E1 learning history (200 epochs, seed 1237)",
        x=0.055,
        y=0.985,
        ha="left",
        fontsize=15,
    )
    fig.text(
        0.055,
        0.92,
        "The test set is not used in either curve. The checkpoint is selected only by the validation objective.",
        fontsize=9,
        color="#4B5563",
    )
    return _save(fig, "05_e1_learning_history")


def _summaries(cases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = ("ne_rel_l2_pct", "ni_rel_l2_pct", "Te_rel_l2_pct", "phi_rel_l2_pct", "bohm_profile_rel_l2_pct")
    rows = []
    for model in MODELS:
        for family in (*FAMILIES, "all_unknown"):
            selected = cases.loc[cases["model"] == model]
            if family != "all_unknown":
                selected = selected.loc[selected["layout_kind"] == family]
            for metric in metrics:
                values = selected[metric].to_numpy(float)
                rows.append(
                    {
                        "model": model,
                        "layout_kind": family,
                        "metric": metric,
                        "case_count": int(values.size),
                        "median": float(np.median(values)),
                        "p90": float(np.quantile(values, 0.90)),
                        "mean": float(np.mean(values)),
                        "max": float(np.max(values)),
                    }
                )
    summary = pd.DataFrame(rows)
    paired_rows = []
    e1 = cases.loc[cases["model"] == "E1_causal_em"].set_index("case_id")
    for reference in ("D0_formal_dimension", "E0_formal_sdf"):
        base = cases.loc[cases["model"] == reference].set_index("case_id")
        ids = sorted(set(e1.index) & set(base.index))
        for metric in metrics:
            delta = e1.loc[ids, metric].to_numpy(float) - base.loc[ids, metric].to_numpy(float)
            paired_rows.append(
                {
                    "reference": reference,
                    "metric": metric,
                    "case_count": len(ids),
                    "e1_win_rate_pct": float(100.0 * np.mean(delta < 0.0)),
                    "median_e1_minus_reference_pp": float(np.median(delta)),
                    "mean_e1_minus_reference_pp": float(np.mean(delta)),
                }
            )
    paired = pd.DataFrame(paired_rows)
    return summary, paired


def _validate(cases: pd.DataFrame, responses: pd.DataFrame) -> dict[str, object]:
    checks: dict[str, object] = {}
    checks["case_rows"] = int(len(cases))
    checks["response_rows"] = int(len(responses))
    checks["models"] = sorted(cases["model"].unique().tolist())
    checks["case_count_by_model"] = {m: int((cases["model"] == m).sum()) for m in MODELS}
    checks["aligned_case_ids"] = all(
        set(cases.loc[cases["model"] == MODELS[0], "case_id"])
        == set(cases.loc[cases["model"] == model, "case_id"])
        for model in MODELS[1:]
    )
    checks["family_counts_e1"] = {
        family: int(((cases["model"] == "E1_causal_em") & (cases["layout_kind"] == family)).sum())
        for family in FAMILIES
    }
    numeric = cases.select_dtypes(include=[np.number]).to_numpy(float)
    checks["all_numeric_finite"] = bool(np.isfinite(numeric).all())
    packs = {m: _representative(m) for m in MODELS}
    truth_equal = True
    recompute_ok = True
    recomputed = {}
    for case in CASES:
        reference_truth = np.asarray(packs[MODELS[0]][f"{case}__ni_truth"], dtype=float)
        for model in MODELS[1:]:
            truth_equal = truth_equal and bool(
                np.allclose(reference_truth, np.asarray(packs[model][f"{case}__ni_truth"], dtype=float), rtol=0, atol=0)
            )
        e1_pack = packs["E1_causal_em"]
        mask = np.asarray(e1_pack[f"{case}__mask"], dtype=bool)
        ni_value = _rel_l2(
            e1_pack[f"{case}__ni_truth"], e1_pack[f"{case}__ni_prediction"], mask
        )
        bohm_value = _rel_l2(
            e1_pack[f"{case}__bohm_profile_truth"], e1_pack[f"{case}__bohm_profile_prediction"]
        )
        row = cases.loc[(cases["model"] == "E1_causal_em") & (cases["case_id"] == case)].iloc[0]
        recompute_ok = recompute_ok and bool(np.isclose(ni_value, row["ni_rel_l2_pct"], rtol=1e-6, atol=1e-8))
        recompute_ok = recompute_ok and bool(np.isclose(bohm_value, row["bohm_profile_rel_l2_pct"], rtol=1e-6, atol=1e-8))
        recomputed[case] = {"ni_rel_l2_pct": ni_value, "bohm_profile_rel_l2_pct": bohm_value}
    checks["representative_truth_identical_across_models"] = truth_equal
    checks["representative_metrics_recomputed_match_csv"] = recompute_ok
    checks["representative_recomputed"] = recomputed
    checks["ready_for_single_seed_interim_evaluation"] = bool(
        checks["case_rows"] == 225
        and checks["response_rows"] == 225
        and checks["aligned_case_ids"]
        and checks["all_numeric_finite"]
        and truth_equal
        and recompute_ok
    )
    return checks


def _write_report(summary: pd.DataFrame, paired: pd.DataFrame, checks: dict[str, object], cases: pd.DataFrame) -> None:
    summary.to_csv(REPORT / "e1_seed1237_summary.csv", index=False)
    paired.to_csv(REPORT / "e1_seed1237_paired_comparison.csv", index=False)
    (REPORT / "e1_seed1237_validation_checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def value(model: str, metric: str, field: str = "median", family: str = "all_unknown") -> float:
        row = summary.loc[
            (summary["model"] == model)
            & (summary["layout_kind"] == family)
            & (summary["metric"] == metric)
        ].iloc[0]
        return float(row[field])

    def pair(reference: str, metric: str, field: str) -> float:
        return float(paired.loc[(paired["reference"] == reference) & (paired["metric"] == metric), field].iloc[0])

    representative_lines = []
    for case, label in zip(CASES, CASE_LABELS, strict=True):
        row = cases.loc[(cases["model"] == "E1_causal_em") & (cases["case_id"] == case)].iloc[0]
        representative_lines.append(
            f"| {label} | {row['ni_rel_l2_pct']:.2f}% | {row['bohm_profile_rel_l2_pct']:.2f}% |"
        )
    report = f"""# E1 seed 1237 evaluation

## Overall assessment: Share with caveats

E1 completed the fixed 200-epoch training and was evaluated on the frozen 75 unknown structures. The inference/evaluation path passed the case-alignment, finite-value, identical-COMSOL-truth, and independent metric-recomputation checks. This is a valid single-seed interim result, not a three-seed superiority result.

## Unknown-structure accuracy

| Model | median ni error | p90 ni error | median Bohm error | p90 Bohm error |
|---|---:|---:|---:|---:|
| Dimension | {value('D0_formal_dimension', 'ni_rel_l2_pct'):.2f}% | {value('D0_formal_dimension', 'ni_rel_l2_pct', 'p90'):.2f}% | {value('D0_formal_dimension', 'bohm_profile_rel_l2_pct'):.2f}% | {value('D0_formal_dimension', 'bohm_profile_rel_l2_pct', 'p90'):.2f}% |
| Formal SDF | {value('E0_formal_sdf', 'ni_rel_l2_pct'):.2f}% | {value('E0_formal_sdf', 'ni_rel_l2_pct', 'p90'):.2f}% | {value('E0_formal_sdf', 'bohm_profile_rel_l2_pct'):.2f}% | {value('E0_formal_sdf', 'bohm_profile_rel_l2_pct', 'p90'):.2f}% |
| E1 | {value('E1_causal_em', 'ni_rel_l2_pct'):.2f}% | {value('E1_causal_em', 'ni_rel_l2_pct', 'p90'):.2f}% | {value('E1_causal_em', 'bohm_profile_rel_l2_pct'):.2f}% | {value('E1_causal_em', 'bohm_profile_rel_l2_pct', 'p90'):.2f}% |

E1 has lower per-case `ni` error than Dimension in {pair('D0_formal_dimension', 'ni_rel_l2_pct', 'e1_win_rate_pct'):.1f}% of the 75 paired cases and lower Bohm-profile error in {pair('D0_formal_dimension', 'bohm_profile_rel_l2_pct', 'e1_win_rate_pct'):.1f}%. Against Formal SDF, the corresponding win rates are {pair('E0_formal_sdf', 'ni_rel_l2_pct', 'e1_win_rate_pct'):.1f}% and {pair('E0_formal_sdf', 'bohm_profile_rel_l2_pct', 'e1_win_rate_pct'):.1f}%.

## Three fixed representative cases

| Structural change | E1 ni error | E1 Bohm-profile error |
|---|---:|---:|
{chr(10).join(representative_lines)}

## Methodology and checks

- Dataset: 957 cases with the fixed 685/136/136 split.
- Evaluation population: 75 pre-declared unknown-structure cases within the frozen test split; 25 per family.
- Field metric: physical-space relative L2 within the plasma mask.
- Bohm metric: relative L2 of the wafer-near 20-bin radial profile computed from `ni` and `Te` over 10 layers.
- Checkpoint selection: validation only; selected epoch 172. Test data was never used for training or selection.
- Exact case IDs align across all three models, and the saved COMSOL truth is bitwise identical in the three representative packs.
- Representative `ni` and Bohm errors were recomputed independently from saved arrays and match the CSV values.

## Required caveats

1. Only seed 1237 is evaluated here. Random-seed stability is unknown until the planned three-seed study is complete.
2. The formal controls and E1 share the same cases and split, but E1 adds EM auxiliary supervision; conclusions must be described as a model-design comparison, not representation-only causality.
3. This report does not yet include E2, structural optimization, or COMSOL verification of optimized candidates.
4. A visually plausible field is not sufficient evidence by itself; use the 75-case distributions and paired comparison as the main accuracy evidence.
"""
    (REPORT / "VALIDATION_REPORT_E1_SEED1237.md").write_text(report, encoding="utf-8")


def main() -> int:
    REPORT.mkdir(parents=True, exist_ok=True)
    cases, responses = _load_tables()
    summary, paired = _summaries(cases)
    checks = _validate(cases, responses)
    if not bool(checks["ready_for_single_seed_interim_evaluation"]):
        raise ValueError(f"validation failed: {checks}")
    outputs = {
        "00": figure_00(cases),
        "01": figure_01(cases),
        "02": figure_02(cases),
        "03": figure_03(cases),
        "04": figure_04(cases),
        "05": figure_05(),
    }
    _write_report(summary, paired, checks, cases)
    (REPORT / "e1_seed1237_figure_manifest.json").write_text(
        json.dumps(outputs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"report": REPORT.relative_to(ROOT).as_posix(), "figures": outputs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
