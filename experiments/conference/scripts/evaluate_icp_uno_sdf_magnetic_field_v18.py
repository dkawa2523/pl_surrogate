#!/usr/bin/env python3
"""Evaluate magnetic-field SDF-UNO on saved left/anchor/right COMSOL truth."""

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
from matplotlib import colors, patches
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3  # noqa: E402
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7  # noqa: E402
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (  # noqa: E402
    RepresentationSurrogate,
)


DATASET_ROOT = ROOT / "data/derived_icp_sdf_magnetic_field_v18"
SOURCE_INDEX = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_vacuum_field_v1/index_ignited.csv"
SOURCE_STRUCTURE_ROOT = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_multifield_structure_v1"
SOURCE_FIELD_ROOT = SOURCE_STRUCTURE_ROOT
TRUTH_ROOT = ROOT / "artifacts/comsol_validation/uno_sdf_magnetic_v18"
DEFAULT_RUN = ROOT / "runs/icp_sdf_magnetic_field_v18/full"
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_sdf_magnetic_field_v18"
TARGET = "B_log10_mT"
FIELD_FLOOR_MT = 1.0e-6
CASES = ("left_shift", "anchor", "right_shift")
CASE_LABELS = {
    "left_shift": "Middle coil −2.5 cm",
    "anchor": "Original layout",
    "right_shift": "Middle coil +2.5 cm",
}
SHIFT_CM = {"left_shift": -2.5, "anchor": 0.0, "right_shift": 2.5}

INK = "#172033"
BLACK = "#202124"
BLUE = "#0072B2"
ORANGE = "#D55E00"
MID = "#667085"
LIGHT = "#D9DEE8"
GRID = "#D8DDE6"
WHITE = "#FFFFFF"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--truth-dir", type=Path, default=TRUTH_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--target-key", default=TARGET)
    parser.add_argument(
        "--prediction-mode", choices=("log10", "physical", "energy_square"), default="log10",
        help="Convert the trained target back to physical mT for COMSOL comparison.",
    )
    parser.add_argument("--anchor-case", default="case_g023_op03")
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.labelsize": 10.0,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    outputs: list[str] = []
    for suffix, kwargs in (("png", {"dpi": 210}), ("pdf", {}), ("svg", {})):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _complex_value(token: str) -> complex:
    text = str(token).strip()
    if not text or text.lower() in {"nan", "+nan", "-nan"}:
        return complex(float("nan"), float("nan"))
    return complex(text.replace("i", "j").replace("I", "j"))


def _load_magnetic_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = np.genfromtxt(
        path,
        delimiter=",",
        comments="%",
        dtype=str,
        encoding="utf-8",
    )
    if raw.ndim != 2 or raw.shape[1] != 5:
        raise ValueError(f"unexpected magnetic CSV shape {raw.shape}: {path}")
    r_flat = raw[:, 0].astype(np.float64)
    z_flat = raw[:, 1].astype(np.float64)
    r = np.unique(r_flat)
    z = np.unique(z_flat)
    if raw.shape[0] != r.size * z.size:
        raise ValueError(f"magnetic CSV is not a tensor grid: {path}")
    br = np.asarray([_complex_value(value) for value in raw[:, 2]], dtype=np.complex128)
    bz = np.asarray([_complex_value(value) for value in raw[:, 4]], dtype=np.complex128)
    valid = np.isfinite(br.real) & np.isfinite(br.imag) & np.isfinite(bz.real) & np.isfinite(bz.imag)
    b_mT = np.zeros(raw.shape[0], dtype=np.float64)
    b_mT[valid] = 1.0e3 * np.sqrt(np.square(np.abs(br[valid])) + np.square(np.abs(bz[valid])))
    return r, z, b_mT.reshape(z.size, r.size), valid.reshape(z.size, r.size)


def _load_truth(truth_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    truth: dict[str, np.ndarray] = {}
    ref_r: np.ndarray | None = None
    ref_z: np.ndarray | None = None
    ref_valid: np.ndarray | None = None
    for name in CASES:
        r, z, field, valid = _load_magnetic_csv(
            truth_dir / "fields" / f"{name}__magnetic_field.csv"
        )
        if ref_r is None:
            ref_r, ref_z, ref_valid = r, z, valid
        elif not np.array_equal(r, ref_r) or not np.array_equal(z, ref_z):
            raise ValueError(f"COMSOL magnetic grid mismatch for {name}")
        elif not np.array_equal(valid, ref_valid):
            raise ValueError(f"COMSOL magnetic valid-domain mismatch for {name}")
        truth[name] = field
    assert ref_r is not None and ref_z is not None and ref_valid is not None
    return truth, ref_r, ref_z, ref_valid


def _load_anchor(anchor_case: str) -> tuple[dict[str, str], np.ndarray, np.ndarray, np.ndarray]:
    matches = [row for row in _read_csv(SOURCE_INDEX) if row["case_id"] == anchor_case]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one anchor row, got {len(matches)}")
    row = matches[0]
    source_rows = {
        item["case_id"]: item
        for item in _read_csv(SOURCE_STRUCTURE_ROOT / "index.csv")
    }
    source = source_rows[anchor_case]
    with np.load(SOURCE_STRUCTURE_ROOT / source["structure_npz"], allow_pickle=False) as pack:
        stack = np.asarray(pack["part_mask_stack"], dtype=np.float32)
        r = np.asarray(pack["r_coords"], dtype=np.float64)
        z = np.asarray(pack["z_coords"], dtype=np.float64)
    return row, stack, r, z


def _build_stacks(base: np.ndarray, r: np.ndarray) -> dict[str, np.ndarray]:
    dr = float(np.median(np.diff(r)))
    active = v3._active_part_indices(base)
    middle = active[1]
    stacks: dict[str, np.ndarray] = {}
    for name in CASES:
        stack = np.asarray(base, dtype=np.float32).copy()
        shift_px = int(round(SHIFT_CM[name] / dr))
        stack[middle] = v7._shift_mask(base[middle], column_shift=shift_px)
        v7._check_no_overlap(stack, active, name)
        stacks[name] = stack
    return stacks


def _decoded(row: dict[str, str], model: RepresentationSurrogate) -> dict[str, torch.Tensor]:
    return {
        name: torch.tensor([float(row[name])], dtype=torch.float32, device=model.device)
        for name in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
    }


def _predict(
    run_dir: Path,
    dataset_root: Path,
    row: dict[str, str],
    stacks: dict[str, np.ndarray],
    *,
    target_key: str,
    prediction_mode: str,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], RepresentationSurrogate]:
    model = RepresentationSurrogate(
        representation="union_sdf",
        run_dir=run_dir,
        dataset_root=dataset_root,
        protocol="structure_holdout",
        wafer_layers=10,
        model_id="u_no",
    )
    predictions: dict[str, np.ndarray] = {}
    feature_maps: dict[str, dict[str, np.ndarray]] = {}
    for name in CASES:
        maps = v3.part_source_maps_from_stack(stacks[name])
        feature_maps[name] = maps
        union_mask = (np.asarray(maps["part_sdf_union"]) <= 0.0).astype(np.float32)
        with torch.no_grad():
            fields, _, _ = model.predict_from_sdf(
                _decoded(row, model),
                count=3,
                mask=torch.from_numpy(union_mask[None]).to(model.device),
                sdf=torch.from_numpy(np.asarray(maps["part_sdf_union"], dtype=np.float32)[None]).to(model.device),
                source=torch.from_numpy(np.asarray(maps["part_source_mean"], dtype=np.float32)[None]).to(model.device),
            )
        raw_field = fields[target_key].detach().cpu().numpy()[0].astype(np.float64)
        if prediction_mode == "log10":
            predictions[name] = np.maximum(np.power(10.0, raw_field) - FIELD_FLOOR_MT, 0.0)
        elif prediction_mode == "energy_square":
            # The magnetic-energy head is unconstrained.  Apply the same
            # numerical field floor used by the log metric after enforcing
            # non-negative energy, so zero-energy pixels remain visible on a
            # logarithmic field plot without changing physical-scale errors.
            predictions[name] = np.sqrt(
                np.maximum(raw_field, 0.0) + FIELD_FLOOR_MT * FIELD_FLOOR_MT
            )
        else:
            predictions[name] = np.maximum(raw_field, 0.0)
    return predictions, feature_maps, model


def _relative_l2(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    delta = np.asarray(pred, dtype=np.float64)[mask] - np.asarray(truth, dtype=np.float64)[mask]
    return float(100.0 * np.linalg.norm(delta) / max(np.linalg.norm(truth[mask]), 1.0e-30))


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1.0e-30))


def _metrics(
    truth: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    valid: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    truth_anchor = truth["anchor"]
    pred_anchor = predictions["anchor"]
    for name in CASES:
        threshold = float(np.quantile(truth[name][valid], 0.90))
        high = valid & (truth[name] >= threshold)
        log_truth = np.log10(truth[name][valid] + FIELD_FLOOR_MT)
        log_pred = np.log10(predictions[name][valid] + FIELD_FLOOR_MT)
        truth_delta = truth[name][valid] - truth_anchor[valid]
        pred_delta = predictions[name][valid] - pred_anchor[valid]
        delta_norm = float(np.linalg.norm(truth_delta))
        if name == "anchor" or delta_norm <= 1.0e-30:
            delta_error = 0.0
            delta_cosine = 1.0
            response_ratio = 1.0
        else:
            delta_error = float(
                100.0 * np.linalg.norm(pred_delta - truth_delta) / max(delta_norm, 1.0e-30)
            )
            delta_cosine = _cosine(pred_delta, truth_delta)
            response_ratio = float(np.linalg.norm(pred_delta) / max(delta_norm, 1.0e-30))
        rows.append(
            {
                "case": name,
                "label": CASE_LABELS[name],
                "valid_cells": int(np.count_nonzero(valid)),
                "high_field_cells": int(np.count_nonzero(high)),
                "log_rmse_decades": float(np.sqrt(np.mean(np.square(log_pred - log_truth)))),
                "physical_relative_l2_pct": _relative_l2(predictions[name], truth[name], valid),
                "high_field_relative_l2_pct": _relative_l2(predictions[name], truth[name], high),
                "same_input_no_response_relative_l2_pct": _relative_l2(truth_anchor, truth[name], valid),
                "truth_change_relative_anchor_pct": float(
                    100.0 * delta_norm / max(np.linalg.norm(truth_anchor[valid]), 1.0e-30)
                ),
                "sdf_delta_error_relative_truth_pct": delta_error,
                "sdf_delta_cosine": delta_cosine,
                "sdf_to_truth_response_norm_ratio": response_ratio,
            }
        )
    return rows


def _anchor_feature_reproduction(
    run_dir: Path,
    anchor_case: str,
    feature_maps: dict[str, dict[str, np.ndarray]],
) -> dict[str, float]:
    path = run_dir / "preprocessing/features/case_structure_feature_pack.npz"
    with np.load(path, allow_pickle=False) as pack:
        data = np.asarray(pack["data"], dtype=np.float32)
        channels = [str(value) for value in pack["channels"]]
        case_ids = [str(value) for value in pack["case_ids"]]
    matches = [index for index, case_id in enumerate(case_ids) if case_id == anchor_case]
    if len(matches) != 1:
        raise ValueError(f"anchor case not unique in saved structure pack: {matches}")
    case_index = matches[0]
    result: dict[str, float] = {}
    for name in ("part_sdf_union", "part_source_mean"):
        saved = data[case_index, channels.index(name)]
        rebuilt = np.asarray(feature_maps["anchor"][name], dtype=np.float32)
        result[name] = float(np.max(np.abs(saved - rebuilt)))
    if max(result.values()) > 1.0e-6:
        raise ValueError(f"rebuilt anchor SDF inputs differ from training inputs: {result}")
    return result


def _coil_rectangles(name: str) -> list[tuple[float, float, float, float]]:
    ll = 0.9982
    rc = 7.949
    pitch = (20.9332 - rc) / 3.0
    z0 = 14.0 + 3.2936
    rectangles = [(rc + index * pitch, z0, ll, ll) for index in range(3)]
    x, z, width, height = rectangles[1]
    rectangles[1] = (x + SHIFT_CM[name], z, width, height)
    return rectangles


def _overlay_coils(axis: plt.Axes, name: str) -> None:
    for index, (x, z, width, height) in enumerate(_coil_rectangles(name)):
        axis.add_patch(
            patches.Rectangle(
                (x, z), width, height,
                facecolor="none", edgecolor=ORANGE if index == 1 else WHITE,
                linewidth=1.2, linestyle="-" if index == 1 else "--",
            )
        )


def _draw_structure(axis: plt.Axes, name: str) -> None:
    for index, (x, z, width, height) in enumerate(_coil_rectangles("anchor")):
        if index == 1:
            axis.add_patch(
                patches.Rectangle(
                    (x, z), width, height, fill=False, edgecolor=BLUE,
                    linewidth=1.5, linestyle="--", label="Original middle coil",
                )
            )
    for index, (x, z, width, height) in enumerate(_coil_rectangles(name)):
        axis.add_patch(
            patches.Rectangle(
                (x, z), width, height,
                facecolor=ORANGE if index == 1 else MID,
                edgecolor=INK, linewidth=0.8, alpha=0.92,
                label="Current middle coil" if index == 1 else None,
            )
        )
    axis.set_xlim(6.5, 22.5)
    axis.set_ylim(16.5, 20.2)
    axis.set_aspect("equal")
    axis.set_xlabel("Radius r (cm)")
    axis.set_ylabel("Height z (cm)")
    axis.grid(color=GRID, linewidth=0.6)
    axis.spines[["top", "right"]].set_visible(False)


def _plot_main(
    out_dir: Path,
    truth: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    metrics: list[dict[str, Any]],
    r: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
) -> list[str]:
    all_truth = np.concatenate([truth[name][valid] for name in CASES])
    positive = all_truth[all_truth > 0.0]
    vmin = max(float(np.quantile(positive, 0.01)), 1.0e-4)
    vmax = float(np.quantile(positive, 0.995))
    field_norm = colors.LogNorm(vmin=vmin, vmax=vmax)
    error_limit = 1.0
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    fig = plt.figure(figsize=(16.0, 10.2))
    grid = fig.add_gridspec(
        3, 4, left=0.055, right=0.92, top=0.86, bottom=0.08,
        width_ratios=[0.90, 1.0, 1.0, 1.0], hspace=0.30, wspace=0.18,
    )
    fig.text(0.06, 0.965, "Magnetic-field prediction for unseen middle-coil positions", fontsize=19, fontweight="bold", va="top")
    fig.text(
        0.06, 0.925,
        "RF magnetic-field amplitude |B| in mT; identical color scale for COMSOL and SDF-UNO. Error is absolute log10 difference in decades.",
        fontsize=10.2, color=MID, va="top",
    )
    field_image = None
    error_image = None
    for row_index, name in enumerate(CASES):
        metric = metrics[row_index]
        structure_axis = fig.add_subplot(grid[row_index, 0])
        _draw_structure(structure_axis, name)
        if row_index == 0:
            structure_axis.set_title("Input structure", fontweight="bold")
            structure_axis.legend(frameon=False, fontsize=7.8, loc="upper left")
        structure_axis.text(
            -0.22, 0.50, CASE_LABELS[name], transform=structure_axis.transAxes,
            rotation=90, va="center", ha="center", fontweight="bold",
        )
        log_error = np.zeros_like(truth[name], dtype=np.float64)
        log_error[valid] = np.abs(
            np.log10(predictions[name][valid] + FIELD_FLOOR_MT)
            - np.log10(truth[name][valid] + FIELD_FLOOR_MT)
        )
        displays = (
            (truth[name], "COMSOL |B|", "field"),
            (predictions[name], "SDF-UNO |B|", "field"),
            (log_error, "|log error|", "error"),
        )
        for field_column, (values, title, kind) in enumerate(displays):
            column = field_column + 1
            axis = fig.add_subplot(grid[row_index, column])
            masked = np.ma.masked_where(~valid, values)
            if kind == "field":
                image = axis.imshow(masked, origin="lower", extent=extent, cmap="viridis", norm=field_norm, interpolation="nearest", aspect="equal")
                field_image = image
            else:
                image = axis.imshow(masked, origin="lower", extent=extent, cmap="magma", vmin=0.0, vmax=error_limit, interpolation="nearest", aspect="equal")
                error_image = image
            _overlay_coils(axis, name)
            axis.set_xlabel("Radius r (cm)")
            if field_column == 0:
                axis.set_ylabel("Height z (cm)")
            else:
                axis.set_yticklabels([])
            if row_index == 0:
                axis.set_title(title, fontweight="bold")
            if field_column == 2:
                axis.text(
                    0.03, 0.04,
                    f"all-field L2 {metric['physical_relative_l2_pct']:.1f}%\nlog RMSE {metric['log_rmse_decades']:.3f} decades",
                    transform=axis.transAxes, ha="left", va="bottom", fontsize=8.8,
                    bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 2.0},
                )
    if field_image is not None:
        cax = fig.add_axes([0.94, 0.52, 0.012, 0.30])
        fig.colorbar(field_image, cax=cax, label="|B| (mT)")
    if error_image is not None:
        cax = fig.add_axes([0.94, 0.14, 0.012, 0.30])
        fig.colorbar(error_image, cax=cax, label="Absolute log10 error (decades)")
    fig.text(0.92, 0.025, "Valid electromagnetic domain: 248,000 of 264,000 grid cells; no new COMSOL training cases.", ha="right", color=MID, fontsize=8.6)
    return _save(fig, out_dir, "00_magnetic_truth_prediction_error")


def _plot_absolute_summary(out_dir: Path, metrics: list[dict[str, Any]]) -> list[str]:
    # The no-response comparator is defined only for changed structures. At
    # the anchor it is identically zero by construction and is not an accuracy
    # baseline, so showing it there would be visually misleading.
    shifted = [row for row in metrics if row["case"] != "anchor"]
    x = np.arange(len(shifted), dtype=np.float64)
    sdf = np.asarray([float(row["physical_relative_l2_pct"]) for row in shifted])
    baseline = np.asarray([float(row["same_input_no_response_relative_l2_pct"]) for row in shifted])
    width = 0.34
    fig, axis = plt.subplots(figsize=(9.5, 5.7))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.79, bottom=0.16)
    fig.text(0.12, 0.95, "Absolute magnetic-field error on shifted structures", fontsize=18, fontweight="bold", va="top")
    fig.text(0.12, 0.895, "Relative L2 over the 248,000-cell electromagnetic domain; lower is better. The original layout is shown in the main figure.", color=MID, fontsize=9.8, va="top")
    bars1 = axis.bar(x - width / 2, sdf, width, color=ORANGE, edgecolor=INK, linewidth=0.7, label="SDF-UNO")
    bars2 = axis.bar(x + width / 2, baseline, width, color=WHITE, edgecolor=BLUE, linewidth=1.4, hatch="//", label="Same-input no-response baseline")
    axis.bar_label(bars1, labels=[f"{value:.1f}%" for value in sdf], padding=3, fontsize=9.2)
    axis.bar_label(bars2, labels=[f"{value:.1f}%" for value in baseline], padding=3, fontsize=9.2)
    axis.set_xticks(x, [str(row["label"]) for row in shifted])
    axis.set_ylabel("Relative L2 error (%)")
    axis.set_ylim(0.0, 1.25 * max(float(sdf.max()), float(baseline.max()), 1.0))
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper right")
    return _save(fig, out_dir, "01_absolute_field_error")


def _plot_response_summary(out_dir: Path, metrics: list[dict[str, Any]]) -> list[str]:
    shifted = [row for row in metrics if row["case"] != "anchor"]
    x = np.arange(len(shifted), dtype=np.float64)
    truth = np.asarray([float(row["truth_change_relative_anchor_pct"]) for row in shifted])
    pred = truth * np.asarray([float(row["sdf_to_truth_response_norm_ratio"]) for row in shifted])
    width = 0.34
    fig, axis = plt.subplots(figsize=(8.8, 5.6))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.17)
    fig.text(0.13, 0.95, "Magnetic response to moving only the middle coil", fontsize=18, fontweight="bold", va="top")
    fig.text(0.13, 0.895, "L2 magnitude of the field change from the original layout; a dimension-only same-input model is fixed at 0%.", color=MID, fontsize=9.5, va="top")
    bars1 = axis.bar(x - width / 2, truth, width, color=BLACK, edgecolor=INK, linewidth=0.7, label="COMSOL truth")
    bars2 = axis.bar(x + width / 2, pred, width, color=ORANGE, edgecolor=INK, linewidth=0.7, hatch="//", label="SDF-UNO")
    axis.bar_label(bars1, labels=[f"{value:.1f}%" for value in truth], padding=3, fontsize=9.3)
    axis.bar_label(bars2, labels=[f"{value:.1f}%" for value in pred], padding=3, fontsize=9.3)
    axis.axhline(0.0, color=BLUE, linewidth=1.5, linestyle=":", label="Same-input baseline: 0%")
    axis.set_xticks(x, [str(row["label"]) for row in shifted])
    axis.set_ylabel("Field-change magnitude / anchor-field magnitude (%)")
    axis.set_ylim(0.0, 1.25 * max(float(truth.max()), float(pred.max()), 1.0))
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper right")
    return _save(fig, out_dir, "02_structure_response_magnitude")


def _plot_response_maps(
    out_dir: Path,
    truth: dict[str, np.ndarray],
    predictions: dict[str, np.ndarray],
    r: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
) -> list[str]:
    shifted = ("left_shift", "right_shift")
    truth_delta = {name: truth[name] - truth["anchor"] for name in shifted}
    pred_delta = {name: predictions[name] - predictions["anchor"] for name in shifted}
    limit = float(
        np.quantile(
            np.abs(np.concatenate([truth_delta[name][valid] for name in shifted])),
            0.995,
        )
    )
    limit = max(limit, 1.0e-6)
    norm = colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.88, top=0.82, bottom=0.10, hspace=0.20, wspace=0.15)
    fig.text(0.09, 0.95, "Spatial magnetic-field change from the original layout", fontsize=18, fontweight="bold", va="top")
    fig.text(0.09, 0.895, "Signed change in RF |B| amplitude (mT); identical centered scale for COMSOL and SDF-UNO.", color=MID, fontsize=9.7, va="top")
    image = None
    for row_index, name in enumerate(shifted):
        for column, (label, field) in enumerate((("COMSOL truth", truth_delta[name]), ("SDF-UNO", pred_delta[name]))):
            axis = axes[row_index, column]
            image = axis.imshow(np.ma.masked_where(~valid, field), origin="lower", extent=extent, cmap="coolwarm", norm=norm, interpolation="nearest", aspect="equal")
            _overlay_coils(axis, name)
            axis.set_title(label if row_index == 0 else "")
            axis.set_xlabel("Radius r (cm)")
            if column == 0:
                axis.set_ylabel("Height z (cm)")
                axis.text(-0.20, 0.5, CASE_LABELS[name], transform=axis.transAxes, rotation=90, va="center", ha="center", fontweight="bold")
    if image is not None:
        cax = fig.add_axes([0.90, 0.17, 0.018, 0.56])
        fig.colorbar(image, cax=cax, label="Change in |B| (mT)")
    return _save(fig, out_dir, "03_structure_response_maps")


def _plot_training(out_dir: Path, run_dir: Path) -> list[str]:
    path = run_dir / "models/u_no/eval_protocol/structure_holdout/train/scalars/metrics.csv"
    rows = _read_csv(path)
    epoch = np.asarray([float(row["epoch"]) for row in rows])
    train = np.asarray([float(row["train_data_loss"]) for row in rows])
    val = np.asarray([float(row["val_data_loss"]) for row in rows])
    selected = np.asarray([float(row.get("selected_epoch_flag", 0.0)) for row in rows]) > 0.5
    fig, axis = plt.subplots(figsize=(8.8, 5.4))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.78, bottom=0.16)
    fig.text(0.12, 0.95, "Magnetic-field training history", fontsize=18, fontweight="bold", va="top")
    fig.text(0.12, 0.895, "Magnetic-specific point, gradient, and multiscale objective; model selection uses structure-holdout validation only.", color=MID, fontsize=9.5, va="top")
    axis.plot(epoch, train, color=BLUE, linewidth=2.2, marker="o", label="Train")
    axis.plot(epoch, val, color=ORANGE, linewidth=2.2, marker="s", linestyle="--", label="Validation")
    if np.any(selected):
        axis.scatter(epoch[selected], val[selected], s=85, facecolor=WHITE, edgecolor=INK, linewidth=1.4, zorder=5, label="Selected epoch")
    axis.set_xlabel("Additional training epoch")
    axis.set_ylabel("Total supervised loss")
    axis.grid(color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    return _save(fig, out_dir, "04_training_history")


def _write_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = _args()
    run_dir = args.run_dir.resolve()
    truth_dir = args.truth_dir.resolve()
    out_dir = args.out_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (run_dir / "leaderboard.csv").is_file():
        raise FileNotFoundError(f"completed magnetic run is required: {run_dir}")

    _style()
    truth, truth_r, truth_z, valid = _load_truth(truth_dir)
    row, base_stack, source_r, source_z = _load_anchor(str(args.anchor_case))
    if not np.allclose(truth_r, source_r, rtol=0.0, atol=1.0e-6) or not np.allclose(
        truth_z, source_z, rtol=0.0, atol=1.0e-6
    ):
        raise ValueError("COMSOL truth and training grids differ")
    stacks = _build_stacks(base_stack, source_r)
    predictions, feature_maps, model = _predict(
        run_dir,
        dataset_root,
        row,
        stacks,
        target_key=str(args.target_key),
        prediction_mode=str(args.prediction_mode),
    )
    metrics = _metrics(truth, predictions, valid)
    anchor_feature_reproduction = _anchor_feature_reproduction(
        run_dir, str(args.anchor_case), feature_maps
    )

    # Validate that the re-exported anchor agrees with the original training
    # field used to construct the v18 target.
    source_rows = {
        item["case_id"]: item
        for item in _read_csv(SOURCE_FIELD_ROOT / "index.csv")
    }
    source_row = source_rows[str(args.anchor_case)]
    with np.load(SOURCE_FIELD_ROOT / source_row["fields_npz"], allow_pickle=False) as pack:
        source_anchor = 1.0e3 * np.sqrt(
            np.square(np.asarray(pack["Br"], dtype=np.float64))
            + np.square(np.asarray(pack["Bz"], dtype=np.float64))
        )
    anchor_reproduction = _relative_l2(source_anchor, truth["anchor"], valid)
    if anchor_reproduction > 1.0e-3:
        raise ValueError(f"saved/re-exported anchor magnetic field mismatch: {anchor_reproduction:.6g}%")

    generated: list[str] = []
    generated += _plot_main(out_dir, truth, predictions, metrics, truth_r, truth_z, valid)
    generated += _plot_absolute_summary(out_dir, metrics)
    generated += _plot_response_summary(out_dir, metrics)
    generated += _plot_response_maps(out_dir, truth, predictions, truth_r, truth_z, valid)
    generated += _plot_training(out_dir, run_dir)
    _write_metrics(out_dir / "magnetic_metrics.csv", metrics)
    np.savez_compressed(
        out_dir / "magnetic_comparison_arrays.npz",
        r=truth_r,
        z=truth_z,
        valid=valid.astype(np.uint8),
        **{f"truth_{name}": truth[name].astype(np.float32) for name in CASES},
        **{f"pred_{name}": predictions[name].astype(np.float32) for name in CASES},
    )
    chart_contract = {
        "analytical_question": "Does current SDF-UNO learn and respond to magnetic fields over the coil-spanning EM domain?",
        "takeaway_rule": "Use absolute-field accuracy and non-flat left/right response; do not infer plasma accuracy from magnetic accuracy.",
        "surface": "standalone static SVG/PNG/PDF",
        "palette": "two-root cap: blue/orange plus neutral; heatmaps use perceptually ordered scientific maps",
        "non_color_distinction": "hatching, line style, direct labels, and faceting",
        "scope": "359 existing ignited cases; 60 structure groups; 248,000 valid EM cells per case",
        "source": "existing COMSOL magnetic CSV and saved solved left/anchor/right MPH files",
    }
    (out_dir / "chart_contract.json").write_text(json.dumps(chart_contract, indent=2) + "\n", encoding="utf-8")
    summary = {
        "schema": "icp_uno_sdf_magnetic_field_evaluation_v18",
        "run_dir": run_dir.as_posix(),
        "truth_dir": truth_dir.as_posix(),
        "anchor_case": str(args.anchor_case),
        "valid_em_cells": int(np.count_nonzero(valid)),
        "grid_cells": int(valid.size),
        "anchor_reexport_reproduction_relative_l2_pct": anchor_reproduction,
        "anchor_structure_feature_reproduction_max_abs": anchor_feature_reproduction,
        "target": str(args.target_key),
        "target_definition": {
            "log10": "log10(|B| [mT] + 1e-6)",
            "physical": "physical |B| in mT; v19 training values winsorized above 5 mT",
            "energy_square": "min(|B| [mT], 5 mT)^2; proportional to magnetic energy density",
        }[str(args.prediction_mode)],
        "prediction_definition": {
            "log10": "inverse log10 target clipped at 0 mT",
            "physical": "direct physical-mT target clipped at 0 mT",
            "energy_square": "sqrt(max(predicted magnetic-energy proxy, 0) + (1e-6 mT)^2)",
        }[str(args.prediction_mode)],
        "metrics": metrics,
        "sdf_inputs_distinct": len(
            {
                np.asarray(feature_maps[name]["part_sdf_union"], dtype=np.float32).tobytes()
                + np.asarray(feature_maps[name]["part_source_mean"], dtype=np.float32).tobytes()
                for name in CASES
            }
        ),
        "same_input_baseline_definition": "anchor COMSOL field reused for shifted cases; optimistic no-response representation limit, not a trained magnetic Dimension-UNO",
        "model_output_keys": list(model.output_keys),
        "new_comsol_training_cases": 0,
        "generated_files": generated,
    }
    (out_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
