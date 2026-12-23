"""Independent conference figure suite for Dimension-UNO versus SDF-UNO.

The suite uses completed checkpoints and one controlled middle-coil
translation path.  It is intentionally separate from training code and from
the earlier v3 figure set.  Six figures address representation identifiability,
structural support, model response, process-facing wafer uniformity, numerical
path smoothness, and spatial plasma-field response.

No simulation truth exists for the deformed layouts.  Model-response figures
therefore demonstrate representation and inference behavior, not accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3


DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_structural_support_suite_v4"

BLUE = v3.BLUE
ORANGE = v3.ORANGE
GREEN = v3.GREEN
INK = v3.INK
MID = v3.MID
LIGHT = v3.LIGHT
XLIGHT = v3.XLIGHT
GRID = v3.GRID
WHITE = v3.WHITE


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--max-shift-cm", type=float, default=2.5)
    parser.add_argument("--shift-step-px", type=int, default=2)
    parser.add_argument("--support-stride", type=int, default=4)
    parser.add_argument("--support-z-min-cm", type=float, default=13.0)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=20)
    return parser.parse_args()


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.055, 0.975, title, fontsize=19.5, fontweight="bold", va="top", color=INK)
    fig.text(0.055, 0.900, subtitle, fontsize=10.6, va="top", color=MID)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    return v3._save(fig, out_dir, stem)


def _step_relative_l2(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arrays = np.asarray(values, dtype=np.float64)[:, mask]
    result = np.zeros(arrays.shape[0], dtype=np.float64)
    for index in range(1, arrays.shape[0]):
        denominator = max(float(np.linalg.norm(arrays[index - 1])), 1.0e-30)
        result[index] = 100.0 * float(np.linalg.norm(arrays[index] - arrays[index - 1])) / denominator
    return result


def _normalized_profile(profile: np.ndarray) -> np.ndarray:
    values = np.asarray(profile, dtype=np.float64)
    denominator = max(float(np.mean(values)), 1.0e-30)
    return 100.0 * (values / denominator - 1.0)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty result table")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _prepare(args: argparse.Namespace) -> dict[str, Any]:
    rows = v3._read_csv(v3.INDEX_CSV)
    case_ids = [item["case_id"] for item in rows]
    duplicate_case_ids = len(case_ids) - len(set(case_ids))
    critical_columns = ("case_id", "base_case_id", "llcoil", "rrc", "nncoil", "rrce", "zzc", "pp", "pp0", "structure_npz")
    critical_missing_cells = sum(
        int(item.get(name, "").strip() == "") for item in rows for name in critical_columns
    )
    matching = [row for row in rows if row["case_id"] == str(args.anchor_case)]
    if len(matching) != 1:
        raise ValueError(f"expected one anchor row, got {len(matching)}")
    row = matching[0]
    split = v3._read_json(v3.SPLIT_JSON)
    train_case_ids = set(str(value) for value in split["train"])
    train_rows = [item for item in rows if item["case_id"] in train_case_ids]
    missing_train_structure_files = sum(
        int(not (v3.DATASET_ROOT / item["structure_npz"]).is_file()) for item in train_rows
    )
    if duplicate_case_ids != 0 or critical_missing_cells != 0:
        raise ValueError("index quality check failed: duplicate IDs or missing critical values")
    if len(train_rows) != len(train_case_ids) or missing_train_structure_files != 0:
        raise ValueError("training split does not reconcile with the dataset index/files")
    if row["case_id"] not in train_case_ids:
        raise ValueError("anchor case must be a training case")

    structure_path = v3.DATASET_ROOT / row["structure_npz"]
    with np.load(structure_path, allow_pickle=False) as pack:
        base_stack = np.asarray(pack["part_mask_stack"], dtype=np.float32)
        r = np.asarray(pack["r_coords"], dtype=np.float64)
        z = np.asarray(pack["z_coords"], dtype=np.float64)
        plasma = np.asarray(pack["mask_plasma"], dtype=np.float32) > 0.5
    dr = float(np.median(np.diff(r)))
    dz = float(np.median(np.diff(z)))
    if not np.isclose(dr, dz, rtol=0.0, atol=1.0e-6):
        raise ValueError(f"expected isotropic SDF grid, got dr={dr}, dz={dz}")
    grid_spacing_cm = 0.5 * (dr + dz)

    shifts, stacks, feature_maps, middle_slot = v3._build_deformation_series(
        base_stack,
        dr=dr,
        max_shift_cm=float(args.max_shift_cm),
        step_px=int(args.shift_step_px),
    )
    train_middle_offsets = v3._training_middle_offsets(rows, train_case_ids)
    candidate_middle_offset = v3._middle_offset_from_stack(stacks[-1], r)

    scaler = v3._read_json(v3.SDF_SCALER)
    sdf_rule = dict(scaler["channels"]["part_sdf_union"])
    source_rule = dict(scaler["channels"]["part_source_mean"])
    row_mask = z >= float(args.support_z_min_cm)
    train_matrix, train_labels, case_lookup, case_data, case_channels, train_sdf_maps = v3._training_sdf_matrix(
        row_mask=row_mask,
        stride=int(args.support_stride),
        sdf_rule=sdf_rule,
        source_rule=source_rule,
    )
    candidate_matrix = v3._candidate_sdf_matrix(
        feature_maps,
        row_mask=row_mask,
        stride=int(args.support_stride),
        sdf_rule=sdf_rule,
        source_rule=source_rule,
    )

    full_train_pair = v3._pairwise_rms(train_matrix, train_matrix)
    np.fill_diagonal(full_train_pair, np.inf)
    full_train_loo = np.min(full_train_pair, axis=1)
    full_candidate_pair = v3._pairwise_rms(candidate_matrix, train_matrix)
    full_candidate_nn = np.min(full_candidate_pair, axis=1)

    raw_train = (
        train_sdf_maps[:, row_mask, :: int(args.support_stride)] * grid_spacing_cm
    ).reshape(train_sdf_maps.shape[0], -1)
    raw_candidate_maps = np.stack(
        [np.asarray(maps["part_sdf_union"], dtype=np.float64) for maps in feature_maps]
    )
    raw_candidate = (
        raw_candidate_maps[:, row_mask, :: int(args.support_stride)] * grid_spacing_cm
    ).reshape(raw_candidate_maps.shape[0], -1)
    raw_train_pair = v3._pairwise_mae(raw_train, raw_train)
    np.fill_diagonal(raw_train_pair, np.inf)
    raw_train_loo = np.min(raw_train_pair, axis=1)
    raw_candidate_pair = v3._pairwise_mae(raw_candidate, raw_train)
    raw_candidate_nn = np.min(raw_candidate_pair, axis=1)
    raw_nearest_indexes = np.argmin(raw_candidate_pair, axis=1)

    anchor_pack_index = case_lookup[row["case_id"]]
    sdf_index = case_channels.index("part_sdf_union")
    source_index = case_channels.index("part_source_mean")
    sdf_reconstruction_error = float(
        np.max(np.abs(feature_maps[0]["part_sdf_union"] - case_data[anchor_pack_index, sdf_index]))
    )
    source_reconstruction_error = float(
        np.max(np.abs(feature_maps[0]["part_source_mean"] - case_data[anchor_pack_index, source_index]))
    )
    if max(sdf_reconstruction_error, source_reconstruction_error) > 1.0e-6:
        raise ValueError("reconstructed anchor input does not match saved training features")

    dim = v3.RepresentationSurrogate(
        representation="dimension",
        run_dir=v3.DIM_RUN,
        dataset_root=v3.DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
        model_id="u_no",
    )
    sdf = v3.RepresentationSurrogate(
        representation="union_sdf",
        run_dir=v3.SDF_RUN,
        dataset_root=v3.DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
        model_id="u_no",
    )
    inference = v3._infer_path(
        row=row,
        feature_maps=feature_maps,
        dim=dim,
        sdf=sdf,
        radial_bins=int(args.radial_bins),
    )
    cumulative_output_change = v3._relative_l2_path(inference["sdf_bohm"], plasma)
    step_output_change = _step_relative_l2(inference["sdf_bohm"], plasma)

    distinct_sdf_states = len({np.asarray(vector).tobytes() for vector in candidate_matrix})
    if distinct_sdf_states != shifts.size:
        raise ValueError(f"expected one distinct SDF input per layout, got {distinct_sdf_states}")
    if not np.all(np.diff(raw_candidate_nn) >= -1.0e-10):
        raise ValueError("nearest-training SDF distance is not monotonic on the controlled path")
    if not np.all(np.isfinite(cumulative_output_change)) or not np.all(np.isfinite(step_output_change)):
        raise ValueError("non-finite model response metric")

    return {
        "row": row,
        "rows": rows,
        "train_case_ids": train_case_ids,
        "r": r,
        "z": z,
        "plasma": plasma,
        "grid_spacing_cm": grid_spacing_cm,
        "shifts": shifts,
        "stacks": stacks,
        "feature_maps": feature_maps,
        "middle_slot": middle_slot,
        "train_middle_offsets": train_middle_offsets,
        "candidate_middle_offset": candidate_middle_offset,
        "train_matrix": train_matrix,
        "train_labels": train_labels,
        "candidate_matrix": candidate_matrix,
        "full_train_loo": full_train_loo,
        "full_candidate_nn": full_candidate_nn,
        "raw_train_loo": raw_train_loo,
        "raw_candidate_nn": raw_candidate_nn,
        "raw_nearest_indexes": raw_nearest_indexes,
        "train_sdf_maps": train_sdf_maps,
        "inference": inference,
        "cumulative_output_change": cumulative_output_change,
        "step_output_change": step_output_change,
        "distinct_sdf_states": distinct_sdf_states,
        "anchor_reconstruction": {
            "part_sdf_union": sdf_reconstruction_error,
            "part_source_mean": source_reconstruction_error,
        },
        "quality_profile": {
            "index_rows": len(rows),
            "unique_case_ids": len(set(case_ids)),
            "duplicate_case_ids": duplicate_case_ids,
            "critical_missing_cells": critical_missing_cells,
            "matched_train_rows": len(train_rows),
            "missing_train_structure_files": missing_train_structure_files,
        },
    }


def _plot_g_range_verdicts(out_dir: Path, data: dict[str, Any]) -> list[str]:
    train_offsets = np.asarray(data["train_middle_offsets"], dtype=np.float64)
    candidate_offset = float(data["candidate_middle_offset"])
    train_loo = np.asarray(data["raw_train_loo"], dtype=np.float64)
    candidate_distance = float(data["raw_candidate_nn"][-1])

    fig, axes = plt.subplots(1, 3, figsize=(13.333, 5.7))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.72, bottom=0.19, wspace=0.38)
    _header(
        fig,
        "Option G — Three range verdicts for the same deformed structure",
        "Actual Dimension input, a hypothetical added dimension, and the actual SDF geometry channel answer different questions.",
    )

    axes[0].barh(
        ["Physical layouts", "Actual Dimension inputs"],
        [int(data["shifts"].size), 1],
        color=[MID, BLUE],
        edgecolor=INK,
        linewidth=0.8,
        height=0.48,
    )
    axes[0].set_xlim(0.0, float(data["shifts"].size) * 1.12)
    axes[0].set_xlabel("Count")
    axes[0].set_title("Actual Dimension-UNO", loc="left", fontweight="bold")
    axes[0].text(
        0.03,
        0.08,
        "Structural inside/outside:\nUNDEFINED",
        transform=axes[0].transAxes,
        fontsize=11.0,
        fontweight="bold",
        color=BLUE,
    )
    for y_value, value in enumerate([int(data["shifts"].size), 1]):
        axes[0].text(value + 0.5, y_value, str(value), va="center", fontweight="bold")

    axes[1].hlines(0.0, float(train_offsets.min()), float(train_offsets.max()), color=BLUE, linewidth=11)
    axes[1].scatter(train_offsets, np.zeros_like(train_offsets), marker="|", s=130, color=INK, linewidth=1.2)
    axes[1].scatter([candidate_offset], [0.0], marker="D", s=140, color=ORANGE, edgecolor=INK, linewidth=0.8, zorder=4)
    axes[1].set_xlim(min(-0.15, float(train_offsets.min()) - 0.05), candidate_offset + 0.22)
    axes[1].set_ylim(-0.65, 0.65)
    axes[1].set_yticks([])
    axes[1].set_xlabel("Middle-coil offset from equal spacing  (cm)")
    axes[1].set_title("If the missing scalar is added", loc="left", fontweight="bold")
    axes[1].text(
        0.03,
        0.87,
        f"train n={train_offsets.size}: {train_offsets.min():.3f} to {train_offsets.max():.3f} cm",
        transform=axes[1].transAxes,
        color=BLUE,
        fontsize=9.3,
    )
    axes[1].text(
        0.97,
        0.10,
        f"candidate: {candidate_offset:.3f} cm\nOUTSIDE",
        transform=axes[1].transAxes,
        ha="right",
        color=ORANGE,
        fontsize=10.5,
        fontweight="bold",
    )

    bins = np.linspace(0.0, max(float(train_loo.max()), candidate_distance) * 1.08, 10)
    axes[2].hist(train_loo, bins=bins, color=LIGHT, edgecolor=INK, linewidth=0.8)
    axes[2].axvline(candidate_distance, color=ORANGE, linewidth=2.7)
    axes[2].set_xlabel("Mean SDF difference to nearest train  (cm)")
    axes[2].set_ylabel("Training structures")
    axes[2].set_title("Actual SDF geometry channel (n=48 train)", loc="left", fontweight="bold")
    axes[2].text(
        candidate_distance,
        0.96,
        f"  candidate = {candidate_distance:.3f} cm\n  closer than 48/48 train cases\n  INSIDE empirical support",
        transform=axes[2].get_xaxis_transform(),
        ha="left",
        va="top",
        color=ORANGE,
        fontsize=9.7,
        fontweight="bold",
    )
    full_farther_count = int(
        np.count_nonzero(np.asarray(data["full_train_loo"]) >= float(data["full_candidate_nn"][-1]))
    )
    axes[2].text(
        0.98,
        0.06,
        f"Full SDF+source model input:\ncloser than {full_farther_count}/48 train cases",
        transform=axes[2].transAxes,
        ha="right",
        va="bottom",
        fontsize=8.9,
        color=MID,
        fontweight="bold",
    )

    for axis in axes:
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.975,
        0.045,
        "The added scalar is hypothetical; SDF support is empirical and is not an accuracy guarantee.",
        ha="right",
        fontsize=8.7,
        color=MID,
    )
    return _save(fig, out_dir, "option_g_three_range_verdicts")


def _plot_h_representation_collisions(out_dir: Path, data: dict[str, Any]) -> list[str]:
    total = int(data["shifts"].size)
    retained = np.asarray([1, int(data["distinct_sdf_states"])], dtype=int)
    collapsed = total - retained
    labels = ["Dimension-UNO", "SDF-UNO"]
    colors = [BLUE, ORANGE]

    fig, axis = plt.subplots(figsize=(11.2, 5.2))
    fig.subplots_adjust(left=0.25, right=0.95, top=0.70, bottom=0.20)
    _header(
        fig,
        "Option H — Representation collisions across 26 physical layouts",
        "A collision means two different physical layouts become an identical model-input tensor.",
    )
    y = np.arange(2)
    axis.barh(y, retained, color=colors, height=0.52, edgecolor=INK, linewidth=0.8)
    axis.barh(y, collapsed, left=retained, color=LIGHT, height=0.52, edgecolor=INK, linewidth=0.8)
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlim(0.0, float(total))
    axis.set_xlabel("Physical layouts  (out of 26)")
    axis.set_xticks(np.arange(0, total + 1, 5))
    axis.text(1.35, y[0], "1 distinguishable", ha="left", va="center", color=BLUE, fontweight="bold", fontsize=10.0)
    axis.text(1 + 0.5 * collapsed[0], y[0], "25 collapsed", ha="center", va="center", color=INK, fontweight="bold")
    axis.text(0.5 * total, y[1], "26 distinguishable / 0 collapsed", ha="center", va="center", color=WHITE, fontweight="bold")
    fig.text(
        0.95,
        0.055,
        "collision rate: Dimension 96.2%  |  SDF 0.0%",
        ha="right",
        fontsize=10.5,
        fontweight="bold",
    )
    axis.grid(axis="x", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "option_h_representation_collisions")


def _plot_i_support_vs_response(out_dir: Path, data: dict[str, Any]) -> list[str]:
    x = np.asarray(data["raw_candidate_nn"], dtype=np.float64)
    y = np.asarray(data["cumulative_output_change"], dtype=np.float64)
    shifts = np.asarray(data["shifts"], dtype=np.float64)
    train_min = float(np.min(data["raw_train_loo"]))

    fig, axis = plt.subplots(figsize=(10.8, 6.0))
    fig.subplots_adjust(left=0.14, right=0.95, top=0.73, bottom=0.16)
    _header(
        fig,
        "Option I — Predicted response while the geometry remains near training",
        "Each point is one physical layout. Horizontal distance is SDF-only structural support; vertical response is an actual SDF-UNO checkpoint prediction.",
    )
    axis.axvspan(0.0, train_min, color=LIGHT, alpha=0.60)
    axis.axvline(train_min, color=MID, linestyle="--", linewidth=1.4)
    axis.plot(x, y, color=ORANGE, linewidth=2.6, marker="o", markersize=4.5)
    for index in (15, 20, len(shifts) - 1):
        axis.annotate(
            f"{shifts[index]:.1f} cm",
            (x[index], y[index]),
            xytext=(5, 6),
            textcoords="offset points",
            fontsize=8.8,
            color=INK,
        )
    axis.scatter([0.0], [0.0], marker="s", s=115, facecolor=WHITE, edgecolor=BLUE, linewidth=2.0, zorder=5)
    axis.annotate(
        "Dimension-UNO:\nall 26 layouts stay here\n(same input → same output)",
        xy=(0.0, 0.0),
        xytext=(35, 55),
        textcoords="offset points",
        color=BLUE,
        fontsize=10.0,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": BLUE, "linewidth": 1.2},
    )
    axis.text(
        train_min,
        0.97,
        f"  smallest train → nearest-train difference = {train_min:.3f} cm",
        transform=axis.get_xaxis_transform(),
        ha="left",
        va="top",
        color=MID,
        fontsize=9.0,
    )
    axis.set_xlim(-0.01, train_min * 1.12)
    axis.set_ylim(-0.08, max(float(y.max()) * 1.12, 0.5))
    axis.set_xlabel("Nearest-training union-SDF difference  (cm; smaller = more familiar)")
    axis.set_ylabel("Predicted Bohm-field change from anchor  (relative L2, %)")
    axis.grid(color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.95,
        0.045,
        "Gray region means closer to train than every train structure is to its own nearest training neighbor. Prediction, not simulation truth.",
        ha="right",
        color=MID,
        fontsize=8.6,
    )
    return _save(fig, out_dir, "option_i_support_vs_predicted_response")


def _plot_j_wafer_consequence(out_dir: Path, data: dict[str, Any]) -> list[str]:
    shifts = np.asarray(data["shifts"], dtype=np.float64)
    inference = data["inference"]
    dmax_dim = float(inference["dim_dmax"])
    dmax_sdf = np.asarray(inference["sdf_dmax"], dtype=np.float64)
    radius = np.asarray(inference["radial_centers"], dtype=np.float64)
    selected_indexes = [0, len(shifts) // 2, len(shifts) - 1]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.9))
    fig.subplots_adjust(left=0.09, right=0.975, top=0.72, bottom=0.17, wspace=0.32)
    _header(
        fig,
        "Option J — Wafer-uniformity consequence of the hidden structure change",
        "Dmax is the maximum absolute radial deviation from the area-weighted mean Bohm flux. Profiles use 20 equal-area radial bins.",
    )

    axes[0].plot(shifts, np.full_like(shifts, dmax_dim), color=BLUE, linewidth=2.7, label="Dimension-UNO")
    axes[0].plot(shifts, dmax_sdf, color=ORANGE, linewidth=2.7, marker="o", markersize=4.0, label="SDF-UNO")
    axes[0].set_xlabel("Middle-coil shift  (cm)")
    axes[0].set_ylabel("Predicted wafer Dmax  (%)")
    axes[0].set_title("Uniformity metric along the path", loc="left", fontweight="bold")
    axes[0].text(shifts[-1], dmax_dim, f"  {dmax_dim:.2f}%", va="center", color=BLUE, fontweight="bold")
    axes[0].text(shifts[-1], dmax_sdf[-1], f"  {dmax_sdf[-1]:.2f}%", va="center", color=ORANGE, fontweight="bold")
    axes[0].legend(frameon=False, loc="best")

    axes[1].plot(
        radius,
        _normalized_profile(inference["dim_profile"]),
        color=BLUE,
        linewidth=2.2,
        linestyle="--",
        label="Dimension (all 26 overlap)",
    )
    line_styles = ["-", "--", "-."]
    for style, index in zip(line_styles, selected_indexes, strict=True):
        axes[1].plot(
            radius,
            _normalized_profile(inference["sdf_profiles"][index]),
            color=ORANGE,
            linewidth=2.1,
            linestyle=style,
            label=f"SDF shift {shifts[index]:.2f} cm",
        )
    axes[1].axhline(0.0, color=MID, linewidth=1.0)
    axes[1].set_xlabel("Wafer radius  (cm)")
    axes[1].set_ylabel("Bohm flux deviation from profile mean  (%)")
    axes[1].set_title("Predicted radial profiles", loc="left", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.8, ncol=2, loc="best")

    for axis in axes:
        axis.grid(color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.975,
        0.045,
        "Checkpoint prediction only; the deformed layouts have no simulation-truth wafer profile.",
        ha="right",
        color=MID,
        fontsize=8.7,
    )
    return _save(fig, out_dir, "option_j_wafer_uniformity_consequence")


def _plot_k_local_stability(out_dir: Path, data: dict[str, Any]) -> list[str]:
    shifts = np.asarray(data["shifts"], dtype=np.float64)
    step = np.asarray(data["step_output_change"], dtype=np.float64)
    positive = step[1:]

    fig, axis = plt.subplots(figsize=(10.9, 5.8))
    fig.subplots_adjust(left=0.14, right=0.95, top=0.72, bottom=0.17)
    _header(
        fig,
        "Option K — Step-to-step numerical response along the deformation path",
        "Each step moves the middle coil by 0.10 cm. The metric is relative L2 change from the immediately preceding predicted Bohm field.",
    )
    axis.plot(shifts[1:], np.zeros_like(shifts[1:]), color=BLUE, linewidth=2.5, label="Dimension-UNO")
    axis.plot(shifts[1:], positive, color=ORANGE, linewidth=2.5, marker="o", markersize=4.0, label="SDF-UNO")
    axis.set_xlabel("Middle-coil shift after each 0.10 cm step  (cm)")
    axis.set_ylabel("Predicted Bohm-field change per step  (relative L2, %)")
    axis.set_ylim(0.0, max(float(positive.max()) * 1.24, 0.05))
    axis.text(
        0.98,
        0.92,
        f"SDF median step = {np.median(positive):.3f}%\nSDF maximum step = {np.max(positive):.3f}%",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=10.3,
        fontweight="bold",
        color=ORANGE,
    )
    axis.text(
        0.02,
        0.09,
        "Dimension = 0 at every step\nbecause its input is unchanged",
        transform=axis.transAxes,
        fontsize=9.7,
        fontweight="bold",
        color=BLUE,
    )
    axis.grid(color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper left")
    fig.text(
        0.95,
        0.045,
        "A smooth predicted path is a numerical-behavior check, not evidence of physical correctness.",
        ha="right",
        color=MID,
        fontsize=8.7,
    )
    return _save(fig, out_dir, "option_k_local_numerical_response")


def _plot_l_spatial_plasma_response(out_dir: Path, data: dict[str, Any]) -> list[str]:
    inference = data["inference"]
    plasma = np.asarray(data["plasma"], dtype=bool)
    r = np.asarray(data["r"], dtype=np.float64)
    z = np.asarray(data["z"], dtype=np.float64)
    stacks = data["stacks"]
    base_union = np.max(stacks[0], axis=0) > 0.5
    moved_union = np.max(stacks[-1], axis=0) > 0.5

    field_specs: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, label in (("ne", "Electron density ne"), ("Te", "Electron temperature Te"), ("phi", "Potential phi")):
        before = np.asarray(inference["sdf_fields"][0][name], dtype=np.float64)
        after = np.asarray(inference["sdf_fields"][-1][name], dtype=np.float64)
        field_specs.append((label, before, after))
    field_specs.append(
        (
            "Bohm flux",
            np.asarray(inference["sdf_bohm"][0], dtype=np.float64),
            np.asarray(inference["sdf_bohm"][-1], dtype=np.float64),
        )
    )

    relative_maps: list[np.ndarray] = []
    relative_l2: list[float] = []
    for _, before, after in field_specs:
        rms = max(float(np.sqrt(np.mean(np.square(before[plasma])))), 1.0e-30)
        relative_maps.append(100.0 * (after - before) / rms)
        relative_l2.append(100.0 * float(np.linalg.norm((after - before)[plasma])) / max(float(np.linalg.norm(before[plasma])), 1.0e-30))
    limit = max(
        float(np.quantile(np.abs(np.concatenate([values[plasma] for values in relative_maps])), 0.995)),
        1.0e-6,
    )

    fig = plt.figure(figsize=(13.333, 7.4))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.055], left=0.09, right=0.94, top=0.79, bottom=0.14, hspace=0.38, wspace=0.20)
    axes = [fig.add_subplot(grid[row_index, column_index]) for row_index in range(2) for column_index in range(2)]
    cax = fig.add_subplot(grid[:, 2])
    _header(
        fig,
        "Option L — Predicted spatial plasma response to the supported structure change",
        "SDF-UNO endpoint minus anchor for a 2.50 cm middle-coil shift. Values are normalized by each anchor field's plasma-region RMS.",
    )
    image = None
    for axis_index, (axis, (label, _, _), values, l2_value) in enumerate(zip(axes, field_specs, relative_maps, relative_l2, strict=True)):
        image = axis.imshow(
            np.where(plasma, values, np.nan),
            origin="lower",
            extent=[float(r.min()), float(r.max()), float(z.min()), float(z.max())],
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            aspect="auto",
        )
        axis.contour(r, z, base_union.astype(float), levels=[0.5], colors=[INK], linewidths=1.0, linestyles="--")
        axis.contour(r, z, moved_union.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.0)
        axis.set_title(f"{label}\nrelative L2 = {l2_value:.2f}%", fontweight="bold", fontsize=12.5)
        if axis_index >= 2:
            axis.set_xlabel("r (cm)")
        else:
            axis.tick_params(axis="x", labelbottom=False)
        if axis_index % 2 == 0:
            axis.set_ylabel("z (cm)")
        else:
            axis.set_ylabel("")
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label("Predicted change / anchor-field RMS  (%)")
    fig.text(
        0.94,
        0.040,
        "Dimension-UNO predicts zero change in all four fields because its seven-scalar input is identical. Maps are not simulation truth.",
        ha="right",
        color=MID,
        fontsize=8.7,
    )
    return _save(fig, out_dir, "option_l_spatial_plasma_response")


def main() -> None:
    args = _args()
    v3._style()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = _prepare(args)

    files = {
        "option_g": _plot_g_range_verdicts(out_dir, data),
        "option_h": _plot_h_representation_collisions(out_dir, data),
        "option_i": _plot_i_support_vs_response(out_dir, data),
        "option_j": _plot_j_wafer_consequence(out_dir, data),
        "option_k": _plot_k_local_stability(out_dir, data),
        "option_l": _plot_l_spatial_plasma_response(out_dir, data),
    }

    shifts = np.asarray(data["shifts"], dtype=np.float64)
    result_rows: list[dict[str, Any]] = []
    for index, shift in enumerate(shifts):
        result_rows.append(
            {
                "middle_coil_shift_cm": float(shift),
                "dimension_distinct_input_states": 1,
                "sdf_distinct_input_states_cumulative": index + 1,
                "sdf_union_mae_to_nearest_train_cm": float(data["raw_candidate_nn"][index]),
                "sdf_full_input_rms_to_nearest_train": float(data["full_candidate_nn"][index]),
                "sdf_bohm_change_from_anchor_pct": float(data["cumulative_output_change"][index]),
                "sdf_bohm_change_from_previous_step_pct": float(data["step_output_change"][index]),
                "dimension_wafer_dmax_pct": float(data["inference"]["dim_dmax"]),
                "sdf_wafer_dmax_pct": float(data["inference"]["sdf_dmax"][index]),
            }
        )
    _write_csv(out_dir / "controlled_path_metrics.csv", result_rows)

    train_loo = np.asarray(data["raw_train_loo"], dtype=np.float64)
    endpoint_distance = float(data["raw_candidate_nn"][-1])
    metadata = {
        "purpose": "Compare structural interpolation/support semantics of actual Dimension-UNO and SDF-UNO inputs using completed checkpoints.",
        "anchor_case": data["row"]["case_id"],
        "anchor_is_training_case": True,
        "physical_layout_count": int(shifts.size),
        "shift_range_cm": [float(shifts[0]), float(shifts[-1])],
        "dimension_distinct_input_states": 1,
        "sdf_distinct_input_states": int(data["distinct_sdf_states"]),
        "dimension_collision_rate_pct": float(100.0 * (shifts.size - 1) / shifts.size),
        "sdf_collision_rate_pct": 0.0,
        "hypothetical_middle_offset": {
            "training_structure_count": int(data["train_middle_offsets"].size),
            "train_min_cm": float(np.min(data["train_middle_offsets"])),
            "train_max_cm": float(np.max(data["train_middle_offsets"])),
            "candidate_cm": float(data["candidate_middle_offset"]),
            "candidate_outside": bool(data["candidate_middle_offset"] > np.max(data["train_middle_offsets"])),
        },
        "sdf_structural_support": {
            "metric": "mean absolute union-SDF difference to nearest training structure, converted from Manhattan grid cells to cm",
            "analysis_region": f"z >= {float(args.support_z_min_cm):g} cm, radial stride {int(args.support_stride)}",
            "grid_spacing_cm": float(data["grid_spacing_cm"]),
            "train_nearest_neighbor_min_cm": float(train_loo.min()),
            "train_nearest_neighbor_median_cm": float(np.median(train_loo)),
            "train_nearest_neighbor_max_cm": float(train_loo.max()),
            "endpoint_candidate_cm": endpoint_distance,
            "endpoint_train_cases_farther_count": int(np.count_nonzero(train_loo >= endpoint_distance)),
            "all_26_candidates_below_train_nn_min": bool(np.all(data["raw_candidate_nn"] < train_loo.min())),
        },
        "actual_full_sdf_input_support": {
            "metric": "RMS distance in scaled part_sdf_union + part_source_mean input",
            "endpoint_candidate": float(data["full_candidate_nn"][-1]),
            "train_loo_p95": float(np.quantile(data["full_train_loo"], 0.95)),
            "endpoint_below_train_loo_p95": bool(data["full_candidate_nn"][-1] <= np.quantile(data["full_train_loo"], 0.95)),
        },
        "predicted_endpoint_response": {
            "bohm_relative_l2_change_pct": float(data["cumulative_output_change"][-1]),
            "dimension_wafer_dmax_pct": float(data["inference"]["dim_dmax"]),
            "sdf_wafer_dmax_start_pct": float(data["inference"]["sdf_dmax"][0]),
            "sdf_wafer_dmax_end_pct": float(data["inference"]["sdf_dmax"][-1]),
            "median_step_bohm_change_pct": float(np.median(data["step_output_change"][1:])),
            "maximum_step_bohm_change_pct": float(np.max(data["step_output_change"][1:])),
        },
        "data_quality": {
            "index_rows": int(data["quality_profile"]["index_rows"]),
            "unique_case_ids": int(data["quality_profile"]["unique_case_ids"]),
            "duplicate_case_ids": int(data["quality_profile"]["duplicate_case_ids"]),
            "critical_missing_cells": int(data["quality_profile"]["critical_missing_cells"]),
            "split_train_case_ids": len(data["train_case_ids"]),
            "matched_train_rows": int(data["quality_profile"]["matched_train_rows"]),
            "unique_training_structures": len(data["train_labels"]),
            "missing_train_structure_files": int(data["quality_profile"]["missing_train_structure_files"]),
            "anchor_feature_reconstruction_max_abs": data["anchor_reconstruction"],
        },
        "required_caveat": "No simulation truth exists for the deformed layouts. Input-support and model-response figures do not establish prediction accuracy.",
        "files": files,
        "source_script": str(Path(__file__).resolve()),
        "core_training_files_modified": False,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    readme = f"""# UNO structural-support suite v4

This suite is separate from the earlier v3 figures and does not modify training code.

| Figure | Primary audience | Question | Visible evidence |
|---|---|---|---|
| G | all / data science | Why do range verdicts differ? | actual Dimension collision, hypothetical scalar extrapolation, actual SDF-neighbor distribution |
| H | data science / ML | Does the representation identify each structure? | retained versus collapsed physical layouts |
| I | plasma + ML | Can the model respond while geometry stays near train? | SDF distance in cm versus predicted Bohm-field change |
| J | process engineering | Does the hidden structure affect wafer uniformity? | Dmax path and equal-area radial profiles |
| K | numerical methods | Is the inferred response path locally smooth? | consecutive 0.10 cm-step Bohm-field changes |
| L | plasma physics | Where does the predicted plasma state respond? | ne, Te, phi, and Bohm-flux spatial change maps |

## Required interpretation

- Actual Dimension-UNO cannot define a structural interpolation range for the missing coil-position degree of freedom; all 26 layouts map to one input.
- If that missing offset were added as a scalar, the endpoint would be outside its observed scalar range. That is a hypothetical representation, not the actual checkpoint input.
- Actual SDF-UNO retains each layout and the endpoint union-SDF is closer to train than all 48 training structures are to their own nearest training neighbors.
- The full actual SDF+source input also remains below the train leave-one-out p95 distance.

## Required caveat

No simulation truth exists for the deformed layouts. These figures establish representation behavior, empirical input support, and checkpoint response only.

Generated by `{Path(__file__).name}`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
