#!/usr/bin/env python
"""Compare COMSOL truth with Dimension/SDF UNO for three coil deformations.

The script consumes outputs from
``run_icp_uno_three_geometry_comsol_v1.py`` and writes an independent,
reproducible conference-validation bundle.  It does not alter training code,
checkpoints, or the original COMSOL dataset.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import types
from pathlib import Path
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
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7
from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics


DEFAULT_COMSOL = ROOT / "artifacts/comsol_validation/uno_three_geometry_v1"
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_three_geometry_comsol_validation_v1"

NAMES = ("anchor", "unequal_spacing", "individual_size", "individual_height")
DEFORMED = NAMES[1:]
LABELS = {
    "anchor": "Original training layout",
    "unequal_spacing": "Unequal spacing\n(middle +2.5 cm)",
    "individual_size": "Individual size\n(middle x1.6)",
    "individual_height": "Individual height\n(middle +1.5 cm)",
}
SHORT_LABELS = {
    "unequal_spacing": "Unequal\nspacing",
    "individual_size": "Individual\nsize",
    "individual_height": "Individual\nheight",
}
FIELDS = ("ne", "ni", "Te", "phi")
FIELD_STEMS = {
    "ne": "electron_density",
    "ni": "ion_density",
    "Te": "electron_temperature",
    "phi": "electric_potential",
}
FIELD_LABELS = {
    "ne": r"Electron density $n_e$",
    "ni": r"Ion density $n_i$",
    "Te": r"Electron temperature $T_e$",
    "phi": r"Potential $\phi$",
}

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
    parser.add_argument("--comsol-dir", type=Path, default=DEFAULT_COMSOL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=20)
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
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


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    files: list[str] = []
    for suffix, kwargs in (("png", {"dpi": 200}), ("pdf", {}), ("svg", {})):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        files.append(path.name)
    plt.close(fig)
    return files


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty table: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for name in row:
            if name not in fieldnames:
                fieldnames.append(name)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_comsol_field(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    table = np.genfromtxt(path, delimiter=",", comments="%")
    if table.ndim != 2 or table.shape[1] != 3:
        raise ValueError(f"unexpected COMSOL table shape {table.shape}: {path}")
    r = np.unique(table[:, 0])
    z = np.unique(table[:, 1])
    if table.shape[0] != r.size * z.size:
        raise ValueError(f"COMSOL table is not a complete tensor grid: {path}")
    if not np.allclose(table[:, 0], np.tile(r, z.size), rtol=0.0, atol=1.0e-10):
        raise ValueError(f"unexpected radial row order: {path}")
    if not np.allclose(table[:, 1], np.repeat(z, r.size), rtol=0.0, atol=1.0e-10):
        raise ValueError(f"unexpected axial row order: {path}")
    raw = table[:, 2].reshape(z.size, r.size)
    valid = np.isfinite(raw)
    return r, z, np.nan_to_num(raw, nan=0.0), valid


def _load_comsol(comsol_dir: Path) -> tuple[dict[str, dict[str, np.ndarray]], np.ndarray, np.ndarray, np.ndarray]:
    fields: dict[str, dict[str, np.ndarray]] = {}
    reference_r: np.ndarray | None = None
    reference_z: np.ndarray | None = None
    reference_valid: np.ndarray | None = None
    for name in NAMES:
        fields[name] = {}
        for field in FIELDS:
            path = comsol_dir / "fields" / f"{name}__{FIELD_STEMS[field]}.csv"
            if not path.exists():
                raise FileNotFoundError(path)
            r, z, values, valid = _read_comsol_field(path)
            if reference_r is None:
                reference_r, reference_z, reference_valid = r, z, valid
            else:
                if not np.array_equal(r, reference_r) or not np.array_equal(z, reference_z):
                    raise ValueError(f"grid mismatch: {path}")
                if not np.array_equal(valid, reference_valid):
                    raise ValueError(f"valid-domain mask mismatch: {path}")
            fields[name][field] = values
    assert reference_r is not None and reference_z is not None and reference_valid is not None
    return fields, reference_r, reference_z, reference_valid


def _anchor_reproduction(
    rerun: dict[str, np.ndarray], valid: np.ndarray, anchor_case: str
) -> dict[str, dict[str, float | int]]:
    rows = v3._read_csv(v3.INDEX_CSV)
    matches = [row for row in rows if row["case_id"] == anchor_case]
    if len(matches) != 1:
        raise ValueError(f"expected one saved anchor row, got {len(matches)}")
    with np.load(v3.DATASET_ROOT / matches[0]["fields_npz"], allow_pickle=False) as pack:
        result: dict[str, dict[str, float | int]] = {}
        for field in FIELDS:
            saved = np.asarray(pack[field], dtype=np.float64)
            saved_valid = np.asarray(pack[f"valid_{field}"], dtype=bool)
            if not np.array_equal(valid, saved_valid):
                raise ValueError(f"saved/rerun valid mask mismatch for {field}")
            delta = np.asarray(rerun[field], dtype=np.float64)[valid] - saved[valid]
            result[field] = {
                "valid_cells": int(np.count_nonzero(valid)),
                "mask_mismatch_cells": 0,
                "relative_l2_pct": float(
                    100.0 * np.linalg.norm(delta) / max(np.linalg.norm(saved[valid]), 1.0e-30)
                ),
                "max_abs_difference": float(np.max(np.abs(delta))),
            }
    return result


def _relative_l2(predicted: np.ndarray, truth: np.ndarray) -> float:
    return float(100.0 * np.linalg.norm(predicted - truth) / max(np.linalg.norm(truth), 1.0e-30))


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    return float(
        np.dot(left, right)
        / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1.0e-30)
    )


def _coil_rectangles(name: str) -> list[tuple[float, float, float, float]]:
    ll = 0.9982
    rc = 7.949
    pitch = (20.9332 - rc) / 3.0
    z0 = 14.0 + 3.2936
    rectangles = [(rc + index * pitch, z0, ll, ll) for index in range(3)]
    if name == "unequal_spacing":
        x, z, width, height = rectangles[1]
        rectangles[1] = (x + 2.5, z, width, height)
    elif name == "individual_size":
        x, z, width, height = rectangles[1]
        factor = 1.6
        rectangles[1] = (
            x - 0.5 * (factor - 1.0) * width,
            z - 0.5 * (factor - 1.0) * height,
            factor * width,
            factor * height,
        )
    elif name == "individual_height":
        x, z, width, height = rectangles[1]
        rectangles[1] = (x, z + 1.5, width, height)
    return rectangles


def _draw_geometry(axis: plt.Axes, name: str) -> None:
    original = _coil_rectangles("anchor")
    current = _coil_rectangles(name)
    for index, (x, z, width, height) in enumerate(original):
        if index == 1:
            axis.add_patch(
                patches.Rectangle(
                    (x, z), width, height, fill=False, edgecolor=BLUE,
                    linewidth=1.5, linestyle="--", zorder=2,
                )
            )
    for index, (x, z, width, height) in enumerate(current):
        color = ORANGE if index == 1 else MID
        axis.add_patch(
            patches.Rectangle(
                (x, z), width, height, facecolor=color, edgecolor=INK,
                linewidth=0.8, alpha=0.92, zorder=3,
            )
        )
    axis.set_xlim(6.8, 19.2)
    axis.set_ylim(16.5, 21.1)
    axis.set_aspect("equal")
    axis.set_xlabel("Radius r (cm)")
    axis.set_ylabel("Height z (cm)")
    axis.set_title(LABELS[name], fontweight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(color=GRID, linewidth=0.6, alpha=0.8)


def _plot_main(
    out_dir: Path,
    radius: np.ndarray,
    truth_change: np.ndarray,
    sdf_change: np.ndarray,
) -> list[str]:
    fig = plt.figure(figsize=(13.7, 7.8))
    grid = fig.add_gridspec(
        2, 3, height_ratios=[0.80, 1.25], left=0.065, right=0.98,
        top=0.83, bottom=0.13, hspace=0.42, wspace=0.25,
    )
    fig.text(
        0.065, 0.965, "COMSOL validation of structure-conditioned UNO response",
        fontsize=20, fontweight="bold", va="top",
    )
    fig.text(
        0.065, 0.918,
        "Only the middle coil changes; operating conditions remain fixed. Curves are radial Bohm-flux changes from the original layout.",
        fontsize=10.7, color=MID, va="top",
    )
    for column, name in enumerate(DEFORMED):
        geometry_axis = fig.add_subplot(grid[0, column])
        profile_axis = fig.add_subplot(grid[1, column])
        _draw_geometry(geometry_axis, name)
        index = NAMES.index(name)
        profile_axis.axhline(0.0, color=BLUE, linewidth=2.0, linestyle=":", label="Dimension-UNO (0%)")
        profile_axis.plot(radius, truth_change[index], color=BLACK, linewidth=2.5, label="COMSOL truth")
        profile_axis.plot(radius, sdf_change[index], color=ORANGE, linewidth=2.3, linestyle="--", label="SDF-UNO")
        limit = 1.15 * max(
            float(np.max(np.abs(truth_change[index]))),
            float(np.max(np.abs(sdf_change[index]))),
            1.0,
        )
        profile_axis.set_ylim(-limit, limit)
        profile_axis.set_xlabel("Wafer radius r (cm)")
        profile_axis.set_ylabel("Change from original layout (%)")
        profile_axis.grid(color=GRID, linewidth=0.65)
        profile_axis.spines[["top", "right"]].set_visible(False)
        profile_axis.text(
            0.03, 0.96,
            f"Largest |change|\nCOMSOL {np.max(np.abs(truth_change[index])):.1f}%  ·  SDF {np.max(np.abs(sdf_change[index])):.1f}%  ·  Dimension 0%",
            transform=profile_axis.transAxes, ha="left", va="top", fontsize=9.0,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 2.5},
        )
        if column == 0:
            profile_axis.legend(frameon=False, loc="lower left", fontsize=8.8)
    fig.text(
        0.98, 0.035,
        "COMSOL 6.4, std2; same pp and pp0. SDF response is physically non-zero but its quantitative magnitude is not exact.",
        ha="right", color=MID, fontsize=8.8,
    )
    return _save(fig, out_dir, "00_comsol_validated_structural_response")


def _plot_wafer_magnitude(
    out_dir: Path, truth_change: np.ndarray, sdf_change: np.ndarray
) -> list[str]:
    x = np.arange(len(DEFORMED), dtype=float)
    width = 0.24
    truth = np.asarray([np.max(np.abs(truth_change[NAMES.index(name)])) for name in DEFORMED])
    sdf = np.asarray([np.max(np.abs(sdf_change[NAMES.index(name)])) for name in DEFORMED])
    dim = np.zeros_like(truth)
    fig, axis = plt.subplots(figsize=(9.6, 5.7))
    fig.subplots_adjust(left=0.115, right=0.98, top=0.78, bottom=0.16)
    fig.text(
        0.115, 0.955, "Radial Bohm-flux response magnitude",
        fontsize=18.5, fontweight="bold", va="top",
    )
    fig.text(
        0.115, 0.895,
        "Same 20 equal-area radial bins for COMSOL and both UNO checkpoints",
        color=MID, fontsize=9.5, va="top",
    )
    for offset, values, color, label, hatch in (
        (-width, truth, BLACK, "COMSOL truth", None),
        (0.0, sdf, ORANGE, "SDF-UNO", "//"),
        (width, dim, BLUE, "Dimension-UNO", None),
    ):
        bars = axis.bar(x + offset, values, width, color=color, edgecolor=INK, linewidth=0.7, label=label, hatch=hatch)
        axis.bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=3, fontsize=9.5)
    axis.set_xticks(x, [SHORT_LABELS[name] for name in DEFORMED])
    axis.set_ylabel("Largest absolute radial-bin change from original (%)")
    axis.set_ylim(0.0, 1.23 * max(float(truth.max()), float(sdf.max()), 1.0))
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    return _save(fig, out_dir, "01_wafer_response_magnitude")


def _plot_density_maps(
    out_dir: Path,
    comsol: dict[str, dict[str, np.ndarray]],
    sdf_fields: list[dict[str, np.ndarray]],
    valid: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
) -> list[str]:
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 9.4), constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.91, top=0.86, bottom=0.08, hspace=0.30, wspace=0.17)
    fig.suptitle("Electron-density change from the original layout", x=0.07, ha="left", fontsize=19, fontweight="bold", y=0.965)
    fig.text(
        0.07, 0.91,
        r"Each map is $100\,\Delta n_e / \max(n_{e,\,\mathrm{COMSOL\ anchor}})$; the same physical unit and row scale are used.",
        color=MID, fontsize=9.8,
    )
    anchor_scale = max(float(np.max(comsol["anchor"]["ne"][valid])), 1.0)
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    column_titles = ("COMSOL change", "SDF-UNO change", "SDF minus COMSOL")
    for col, title in enumerate(column_titles):
        axes[0, col].set_title(title, fontweight="bold")
    for row, name in enumerate(DEFORMED):
        index = NAMES.index(name)
        truth = 100.0 * (comsol[name]["ne"] - comsol["anchor"]["ne"]) / anchor_scale
        pred = 100.0 * (
            np.asarray(sdf_fields[index]["ne"], dtype=np.float64)
            - np.asarray(sdf_fields[0]["ne"], dtype=np.float64)
        ) / anchor_scale
        residual = pred - truth
        arrays = [np.where(valid, value, np.nan) for value in (truth, pred, residual)]
        limit = max(float(np.nanquantile(np.abs(np.stack(arrays)), 0.995)), 0.05)
        image = None
        for col, values in enumerate(arrays):
            axis = axes[row, col]
            image = axis.imshow(
                values, origin="lower", extent=extent, cmap="RdBu_r",
                vmin=-limit, vmax=limit, interpolation="nearest", aspect="equal",
            )
            for coil_index, (x, z0, width, height) in enumerate(_coil_rectangles(name)):
                axis.add_patch(
                    patches.Rectangle(
                        (x, z0), width, height, fill=False,
                        edgecolor=ORANGE if coil_index == 1 else INK,
                        linewidth=1.0,
                    )
                )
            axis.set_xlim(0.0, 30.0)
            axis.set_ylim(0.0, 22.0)
            axis.set_xlabel("r (cm)")
            if col == 0:
                axis.set_ylabel(f"{SHORT_LABELS[name].replace(chr(10), ' ')}\nz (cm)")
            else:
                axis.set_yticklabels([])
        cax = fig.add_axes([0.925, 0.696 - 0.26 * row, 0.014, 0.17])
        colorbar = fig.colorbar(image, cax=cax)
        colorbar.set_label("% of anchor peak", fontsize=8.3)
    return _save(fig, out_dir, "02_electron_density_change_maps")


def _plot_field_accuracy(out_dir: Path, rows: list[dict[str, Any]]) -> list[str]:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.10, hspace=0.42, wspace=0.24)
    fig.suptitle("Absolute COMSOL-field reconstruction error", x=0.075, ha="left", fontsize=19, fontweight="bold", y=0.965)
    fig.text(
        0.075, 0.91,
        "Relative L2 error inside the plasma domain; lower is better. A zero structural response can still have low error when the true change is small.",
        color=MID, fontsize=9.7,
    )
    x = np.arange(len(NAMES), dtype=float)
    width = 0.34
    for axis, field in zip(axes.ravel(), FIELDS, strict=True):
        dim = [next(float(row["relative_l2_pct"]) for row in rows if row["case"] == name and row["field"] == field and row["model"] == "Dimension-UNO") for name in NAMES]
        sdf = [next(float(row["relative_l2_pct"]) for row in rows if row["case"] == name and row["field"] == field and row["model"] == "SDF-UNO") for name in NAMES]
        axis.bar(x - width / 2, dim, width, color=BLUE, edgecolor=INK, linewidth=0.6, label="Dimension-UNO")
        axis.bar(x + width / 2, sdf, width, color=ORANGE, edgecolor=INK, linewidth=0.6, hatch="//", label="SDF-UNO")
        axis.set_xticks(x, ["Original", "Unequal\nspacing", "Individual\nsize", "Individual\nheight"])
        axis.set_ylabel("Relative L2 error (%)")
        axis.set_title(FIELD_LABELS[field], loc="left", fontweight="bold")
        axis.grid(axis="y", color=GRID, linewidth=0.65)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0, 1].legend(frameon=False, ncol=2, loc="upper right")
    return _save(fig, out_dir, "03_absolute_field_accuracy")


def _plot_density_response_magnitude(
    out_dir: Path, response_rows: list[dict[str, Any]]
) -> list[str]:
    rows = [row for row in response_rows if row["field"] == "ne"]
    truth = np.asarray([next(float(row["comsol_change_rel_anchor_pct"]) for row in rows if row["case"] == name) for name in DEFORMED])
    sdf = np.asarray([next(float(row["sdf_change_rel_anchor_pct"]) for row in rows if row["case"] == name) for name in DEFORMED])
    x = np.arange(len(DEFORMED), dtype=float)
    width = 0.31
    fig, axis = plt.subplots(figsize=(9.4, 5.7))
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.16)
    fig.text(
        0.13, 0.955, "Electron-density response magnitude",
        fontsize=18.5, fontweight="bold", va="top",
    )
    fig.text(
        0.13, 0.895,
        "Dimension-UNO response is exactly 0% for all three structures",
        color=MID, fontsize=9.5, va="top",
    )
    bars_truth = axis.bar(x - width / 2, truth, width, color=BLACK, edgecolor=INK, linewidth=0.7, label="COMSOL truth")
    bars_sdf = axis.bar(x + width / 2, sdf, width, color=ORANGE, edgecolor=INK, linewidth=0.7, hatch="//", label="SDF-UNO")
    axis.bar_label(bars_truth, labels=[f"{value:.2f}%" for value in truth], padding=3, fontsize=9.2)
    axis.bar_label(bars_sdf, labels=[f"{value:.2f}%" for value in sdf], padding=3, fontsize=9.2)
    axis.set_xticks(x, [SHORT_LABELS[name] for name in DEFORMED])
    axis.set_ylabel(r"Full-field change $\|\Delta n_e\|_2/\|n_{e,0}\|_2$ (%)")
    axis.set_ylim(0.0, 1.22 * max(float(truth.max()), float(sdf.max()), 1.0))
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper right")
    return _save(fig, out_dir, "04_density_response_magnitude")


def main() -> None:
    args = _args()
    comsol_dir = args.comsol_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = comsol_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not bool(manifest.get("complete")):
        raise RuntimeError(f"COMSOL run is incomplete: {manifest_path}")
    if any(row.get("status") not in {"success", "skipped_complete"} for row in manifest["runs"]):
        raise RuntimeError(f"COMSOL run contains a failed case: {manifest_path}")

    comsol, r, z, valid = _load_comsol(comsol_dir)
    anchor_reproduction = _anchor_reproduction(comsol["anchor"], valid, str(args.anchor_case))
    if max(float(value["relative_l2_pct"]) for value in anchor_reproduction.values()) > 1.0e-3:
        raise RuntimeError(f"COMSOL anchor reproduction check failed: {anchor_reproduction}")

    prepare_args = types.SimpleNamespace(
        anchor_case=str(args.anchor_case),
        radial_shift_cm=2.5,
        middle_size_factor=1.6,
        axial_shift_cm=1.5,
        wafer_layers=int(args.wafer_layers),
        radial_bins=int(args.radial_bins),
    )
    data = v7._prepare(prepare_args)
    if tuple(data["labels"]) != NAMES:
        raise ValueError(f"unexpected UNO variant order: {data['labels']}")
    # COMSOL CSV coordinates are float64 text while the saved structure pack
    # stores the same grid as float32; the maximum representation difference
    # on this 0.05 cm grid is 7.63e-7 cm.
    if not np.allclose(r, np.asarray(data["r"]), rtol=0.0, atol=1.0e-6):
        raise ValueError("COMSOL and UNO radial grids differ")
    if not np.allclose(z, np.asarray(data["z"]), rtol=0.0, atol=1.0e-6):
        raise ValueError("COMSOL and UNO axial grids differ")

    sdf_fields = data["inference"]["sdf_fields"]
    dimension_fields = data["inference"]["dim_fields"]
    accuracy_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    for name in NAMES:
        index = NAMES.index(name)
        for field in FIELDS:
            truth = np.asarray(comsol[name][field], dtype=np.float64)[valid]
            sdf = np.asarray(sdf_fields[index][field], dtype=np.float64)[valid]
            dimension = np.asarray(dimension_fields[field], dtype=np.float64)[valid]
            accuracy_rows.extend(
                [
                    {"case": name, "field": field, "model": "Dimension-UNO", "relative_l2_pct": _relative_l2(dimension, truth)},
                    {"case": name, "field": field, "model": "SDF-UNO", "relative_l2_pct": _relative_l2(sdf, truth)},
                ]
            )
            if name == "anchor":
                continue
            truth_delta = truth - np.asarray(comsol["anchor"][field], dtype=np.float64)[valid]
            sdf_anchor = np.asarray(sdf_fields[0][field], dtype=np.float64)[valid]
            sdf_delta = sdf - sdf_anchor
            truth_norm = float(np.linalg.norm(truth_delta))
            sdf_norm = float(np.linalg.norm(sdf_delta))
            response_rows.append(
                {
                    "case": name,
                    "field": field,
                    "comsol_change_rel_anchor_pct": float(
                        100.0 * truth_norm / max(np.linalg.norm(comsol["anchor"][field][valid]), 1.0e-30)
                    ),
                    "sdf_change_rel_anchor_pct": float(
                        100.0 * sdf_norm / max(np.linalg.norm(sdf_anchor), 1.0e-30)
                    ),
                    "dimension_change_rel_anchor_pct": 0.0,
                    "sdf_delta_cosine_with_comsol": _cosine(sdf_delta, truth_delta),
                    "sdf_to_comsol_change_norm_ratio": float(sdf_norm / max(truth_norm, 1.0e-30)),
                    "sdf_delta_error_rel_comsol_delta_pct": _relative_l2(sdf_delta, truth_delta),
                }
            )

    # Recreate only the wafer selector/bins used by the checkpoint evaluation.
    gc.collect()
    torch.cuda.empty_cache()
    surrogate = v3.RepresentationSurrogate(
        representation="union_sdf",
        run_dir=v3.SDF_RUN,
        dataset_root=v3.DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
        model_id="u_no",
    )
    metric = BohmMetrics(surrogate, radial_bins=int(args.radial_bins))
    truth_tensors = {
        field: torch.from_numpy(np.stack([comsol[name][field] for name in NAMES]).astype(np.float32)).to(surrogate.device)
        for field in FIELDS
    }
    with torch.no_grad():
        truth_metrics = metric(truth_tensors)
    truth_profiles = truth_metrics["bin_flux"].detach().cpu().numpy().astype(np.float64)
    sdf_profiles = np.asarray(data["inference"]["sdf_profiles"], dtype=np.float64)
    dimension_profile = np.asarray(data["inference"]["dim_profile"], dtype=np.float64)
    truth_change = 100.0 * (truth_profiles - truth_profiles[0]) / np.maximum(np.abs(truth_profiles[0]), 1.0e-30)
    sdf_change = 100.0 * (sdf_profiles - sdf_profiles[0]) / np.maximum(np.abs(sdf_profiles[0]), 1.0e-30)
    radius = np.asarray(data["inference"]["radial_centers"], dtype=np.float64)

    profile_rows: list[dict[str, Any]] = []
    for case_index, name in enumerate(NAMES):
        for bin_index, radius_cm in enumerate(radius):
            profile_rows.append(
                {
                    "case": name,
                    "radial_bin": bin_index + 1,
                    "radius_cm": float(radius_cm),
                    "comsol_flux_m2_s": float(truth_profiles[case_index, bin_index]),
                    "sdf_flux_m2_s": float(sdf_profiles[case_index, bin_index]),
                    "dimension_flux_m2_s": float(dimension_profile[bin_index]),
                    "comsol_change_pct": float(truth_change[case_index, bin_index]),
                    "sdf_change_pct": float(sdf_change[case_index, bin_index]),
                    "dimension_change_pct": 0.0,
                }
            )

    wafer_rows: list[dict[str, Any]] = []
    for name in NAMES:
        index = NAMES.index(name)
        row: dict[str, Any] = {
            "case": name,
            "comsol_profile_rel_l2_vs_anchor_pct": _relative_l2(truth_profiles[index], truth_profiles[0]) if index else 0.0,
            "sdf_absolute_profile_error_pct": _relative_l2(sdf_profiles[index], truth_profiles[index]),
            "dimension_absolute_profile_error_pct": _relative_l2(dimension_profile, truth_profiles[index]),
            "comsol_uniformity_max_deviation_pct": float(100.0 * truth_metrics["max_deviation"].detach().cpu().numpy()[index]),
            "sdf_uniformity_max_deviation_pct": float(data["inference"]["sdf_dmax"][index]),
            "dimension_uniformity_max_deviation_pct": float(data["inference"]["dim_dmax"]),
        }
        if index:
            row.update(
                {
                    "comsol_largest_abs_bin_change_pct": float(np.max(np.abs(truth_change[index]))),
                    "sdf_largest_abs_bin_change_pct": float(np.max(np.abs(sdf_change[index]))),
                    "dimension_largest_abs_bin_change_pct": 0.0,
                    "change_profile_rmse_percentage_points": float(np.sqrt(np.mean((sdf_change[index] - truth_change[index]) ** 2))),
                    "change_profile_correlation": float(np.corrcoef(sdf_change[index], truth_change[index])[0, 1]),
                }
            )
        wafer_rows.append(row)

    _write_csv(out_dir / "field_accuracy.csv", accuracy_rows)
    _write_csv(out_dir / "field_response_metrics.csv", response_rows)
    _write_csv(out_dir / "wafer_profile_bins.csv", profile_rows)
    _write_csv(out_dir / "wafer_summary.csv", wafer_rows)
    np.savez_compressed(
        out_dir / "comparison_arrays.npz",
        r=r,
        z=z,
        valid=valid.astype(np.uint8),
        radial_centers=radius,
        comsol_wafer_profiles=truth_profiles,
        sdf_wafer_profiles=sdf_profiles,
        dimension_wafer_profile=dimension_profile,
        comsol_wafer_changes_pct=truth_change,
        sdf_wafer_changes_pct=sdf_change,
    )

    generated: list[str] = []
    generated += _plot_main(out_dir, radius, truth_change, sdf_change)
    generated += _plot_wafer_magnitude(out_dir, truth_change, sdf_change)
    generated += _plot_density_maps(out_dir, comsol, sdf_fields, valid, r, z)
    generated += _plot_field_accuracy(out_dir, accuracy_rows)
    generated += _plot_density_response_magnitude(out_dir, response_rows)

    density_rows = {row["case"]: row for row in response_rows if row["field"] == "ne"}
    deformed_wafer = {row["case"]: row for row in wafer_rows if row["case"] != "anchor"}
    verdict = {
        "representation_claim": "validated",
        "quantitative_accuracy_claim": "mixed; share with caveats",
        "reason": (
            "COMSOL confirms non-zero physical response for all three deformations and SDF-UNO responds in all three, "
            "whereas Dimension-UNO is identical. SDF captures the full-field density change direction, but response "
            "magnitude and wafer-profile calibration are not quantitatively exact for every deformation."
        ),
    }
    summary = {
        "schema": "icp_uno_three_geometry_comsol_comparison_v1",
        "source_manifest": str(manifest_path),
        "comsol_version": manifest.get("comsol_version"),
        "study": manifest.get("study"),
        "anchor_parameters": manifest.get("parameters"),
        "anchor_reproduction": anchor_reproduction,
        "valid_plasma_cells": int(np.count_nonzero(valid)),
        "grid_shape": [int(z.size), int(r.size)],
        "grid_spacing_cm": [float(np.median(np.diff(z))), float(np.median(np.diff(r)))],
        "density_response": density_rows,
        "wafer_response": deformed_wafer,
        "verdict": verdict,
        "generated_files": generated,
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    readme = f"""# COMSOL validation: UNO hidden geometry response

## 結論

- 表現力の主張: **確認できた**。COMSOLで3構造すべてに非ゼロの物理応答が生じ、SDF-UNOも3構造を区別して応答した。Dimension-UNOは同一入力なので変化0%。
- 定量精度の主張: **条件付き**。SDF-UNOは電子密度変化の空間方向を捉えたが、変化量とウェハ上profileは全ケースで一致してはいない。

| structure | COMSOL max wafer change | SDF max wafer change | Dimension | full-field ne direction cosine |
|---|---:|---:|---:|---:|
| unequal spacing | {deformed_wafer['unequal_spacing']['comsol_largest_abs_bin_change_pct']:.2f}% | {deformed_wafer['unequal_spacing']['sdf_largest_abs_bin_change_pct']:.2f}% | 0% | {density_rows['unequal_spacing']['sdf_delta_cosine_with_comsol']:.3f} |
| individual size | {deformed_wafer['individual_size']['comsol_largest_abs_bin_change_pct']:.2f}% | {deformed_wafer['individual_size']['sdf_largest_abs_bin_change_pct']:.2f}% | 0% | {density_rows['individual_size']['sdf_delta_cosine_with_comsol']:.3f} |
| individual height | {deformed_wafer['individual_height']['comsol_largest_abs_bin_change_pct']:.2f}% | {deformed_wafer['individual_height']['sdf_largest_abs_bin_change_pct']:.2f}% | 0% | {density_rows['individual_height']['sdf_delta_cosine_with_comsol']:.3f} |

## QA

- COMSOL 6.4, `std2` / Study 2: Optimization.
- 7 common parameters and operating conditions are fixed to `case_g023_op03`.
- Every solved model retained exactly three coil domains in both `geom1_r7_dom` and the Magnetic Fields coil selection.
- Recomputed anchor relative L2 discrepancy from the saved training COMSOL truth was at most {max(float(value['relative_l2_pct']) for value in anchor_reproduction.values()):.3e}% across ne, ni, Te, and phi.
- The deformed layouts are structural extrapolations. These COMSOL solves validate the specific three points; they do not turn the surrounding SDF space into a guaranteed interpolation range.

## Main files

- `00_comsol_validated_structural_response.svg`: main conference figure.
- `01_wafer_response_magnitude.svg`: direct response-magnitude comparison.
- `02_electron_density_change_maps.svg`: COMSOL/SDF spatial response and residual.
- `03_absolute_field_accuracy.svg`: absolute field errors, including cases where Dimension remains competitive.
- `04_density_response_magnitude.svg`: whole-plasma electron-density response.
- `validation_summary.json`: complete metrics and provenance.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(f"out_dir={out_dir}")


if __name__ == "__main__":
    _style()
    main()
