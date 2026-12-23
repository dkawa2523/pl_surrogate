#!/usr/bin/env python
"""Evaluate COMSOL/Dimension/v29 profiles for the v32 gradient geometries."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402
from experiments.conference.scripts import run_icp_uno_gradient_geometry_comsol_v32 as cv32  # noqa: E402


COMSOL_DIR = ROOT / "artifacts/comsol_validation/uno_gradient_geometry_v32"
OUT_DIR = ROOT / "reports/icp_conference_materials/uno_local_field_height_gradient_levels_v34"
SURROGATE = OUT_DIR / "surrogate_predictions.npz"
FIELD_STEMS = {"ni": "ion_density", "Te": "electron_temperature"}

INK, MID, GRID = "#111827", "#667085", "#E5E7EB"
BLUE, ORANGE, GREY, FIXED = "#2F6BFF", "#E69F00", "#9CA3AF", "#D0D5DD"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _relative_l2(first: np.ndarray, second: np.ndarray) -> float:
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    return float(100.0 * np.linalg.norm(a - b) / max(np.linalg.norm(b), 1.0e-30))


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    a, b = np.asarray(first, dtype=np.float64).ravel(), np.asarray(second, dtype=np.float64).ravel()
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1.0e-30))


def _read_field(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    table = np.genfromtxt(path, delimiter=",", comments="%")
    if table.ndim != 2 or table.shape[1] != 3:
        raise ValueError(f"unexpected COMSOL table: {path} {table.shape}")
    r, z = np.unique(table[:, 0]), np.unique(table[:, 1])
    if table.shape[0] != r.size * z.size:
        raise ValueError(f"incomplete COMSOL tensor grid: {path}")
    if not np.allclose(table[:, 0], np.tile(r, z.size), rtol=0.0, atol=1.0e-10):
        raise ValueError(f"unexpected COMSOL radial order: {path}")
    if not np.allclose(table[:, 1], np.repeat(z, r.size), rtol=0.0, atol=1.0e-10):
        raise ValueError(f"unexpected COMSOL axial order: {path}")
    raw = table[:, 2].reshape(z.size, r.size)
    return r, z, np.nan_to_num(raw, nan=0.0), np.isfinite(raw)


def _truth_profiles(cases: list[str]) -> tuple[np.ndarray, np.ndarray]:
    reference_r: np.ndarray | None = None
    reference_z: np.ndarray | None = None
    reference_valid: np.ndarray | None = None
    fields: dict[str, dict[str, np.ndarray]] = {}
    for case in cases:
        fields[case] = {}
        for field, stem in FIELD_STEMS.items():
            r, z, values, valid = _read_field(COMSOL_DIR / "fields" / f"{case}__{stem}.csv")
            if reference_r is None:
                reference_r, reference_z, reference_valid = r, z, valid
            elif not np.array_equal(r, reference_r) or not np.array_equal(z, reference_z) or not np.array_equal(valid, reference_valid):
                raise ValueError(f"COMSOL grid/domain mismatch: {case} {field}")
            fields[case][field] = values
    assert reference_r is not None and reference_z is not None and reference_valid is not None

    row = next(item for item in v25._rows(v25.DATASET / "index_ignited.csv") if item["case_id"] == v25.ANCHOR_CASE)
    with np.load(v25.DATASET / row["structure_npz"], allow_pickle=False) as structure:
        mask = np.asarray(structure["mask_plasma"], dtype=bool)
        saved_r = np.asarray(structure["r_coords"], dtype=np.float64)
    if not np.allclose(reference_r, saved_r, rtol=0.0, atol=1.0e-6):
        raise ValueError("COMSOL and training radial grids differ")
    selector, columns, _ = v25._wafer_selector(mask)
    with np.load(v25.CACHE_PATH, allow_pickle=False) as cache:
        radius = np.asarray(cache["radial_centers"], dtype=np.float64)
        edges = np.asarray(cache["radial_edges"], dtype=np.float64)
    profiles = []
    for case in cases:
        flux = np.maximum(fields[case]["ni"], 1.0e8) * np.sqrt(
            np.maximum(fields[case]["Te"], 0.05) * v25.E_CHARGE / v25.ARGON_ION_MASS
        )
        profiles.append(v25._radial_profile(flux, selector, columns, reference_r, edges))
    return radius, np.asarray(profiles)


def _layouts() -> dict[str, list[dict[str, float]]]:
    path = ROOT / f"data/outputs_icp_stage4_enriched_360/structure/coil_layout/{v25.ANCHOR_CASE}__coil_layout.csv"
    anchor = v25._active_coils(path, 0.0)
    mild = [dict(coil) for coil in anchor]
    strong = [dict(coil) for coil in anchor]
    for index in range(len(anchor)):
        mild[index]["z_center"] += float(cv32.MILD_HEIGHT_OFFSETS_CM[index])
        strong[index]["z_center"] += float(cv32.HEIGHT_OFFSETS_CM[index])
    return {"anchor": anchor, "height_gradient_mild": mild, "height_gradient": strong}


def _draw_layout(axis: plt.Axes, layout: list[dict[str, float]], limits: tuple[float, float], ylabel: bool) -> None:
    tones = ("#F6D58A", ORANGE, "#C77C00")
    for index, coil in enumerate(layout):
        axis.add_patch(Rectangle(
            (coil["r_center"] - coil["width"] / 2, coil["z_center"] - coil["height"] / 2),
            coil["width"], coil["height"], facecolor=tones[index], edgecolor="#7A4A00", linewidth=1.1,
        ))
        axis.text(coil["r_center"], coil["z_center"] + coil["height"] / 2 + 0.16,
                  f"{coil['width']:.2f} cm", ha="center", va="bottom", fontsize=6.8, color=MID)
    axis.set_xlim(0, 30)
    axis.set_ylim(*limits)
    axis.set_xlabel("radial position r (cm)", fontsize=7.8)
    if ylabel:
        axis.set_ylabel("axial z (cm)", fontsize=7.8)
    else:
        axis.tick_params(labelleft=False)
    axis.tick_params(labelsize=7, length=2)
    axis.spines[["top", "right"]].set_visible(False)


def _plot(cases: list[str], radius: np.ndarray, truth: np.ndarray, dimension: np.ndarray,
          local: np.ndarray, layouts: dict[str, list[dict[str, float]]], errors: dict[tuple[str, str], float]) -> list[str]:
    titles = {
        "anchor": "Original equal-size/equal-height coils",
        "height_gradient_mild": "Mild height gradient: z offset -0.25 / 0 / +0.25 cm",
        "height_gradient": "Stronger height gradient: z offset -0.5 / 0 / +0.5 cm",
    }
    columns = len(cases)
    fig = plt.figure(figsize=(5.1 * columns, 6.7))
    grid = fig.add_gridspec(2, columns, height_ratios=(0.9, 3.2), hspace=0.20, wspace=0.23)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.865, bottom=0.13)
    fig.suptitle("Bohm-flux profiles for two height-only coil gradients", fontsize=17, weight="bold", y=0.972)
    fig.text(0.5, 0.925, "All coils retain the 1.00 cm anchor size; effective heights are inside the v29 central 50%; no gradient COMSOL labels were used for training.",
             ha="center", color=MID, fontsize=9.5)
    all_layouts = [layouts[case] for case in cases]
    lower = min(coil["z_center"] - coil["height"] / 2 for layout in all_layouts for coil in layout) - 0.55
    upper = max(coil["z_center"] + coil["height"] / 2 for layout in all_layouts for coil in layout) + 0.65
    profile_axes: list[plt.Axes] = []
    for index, case in enumerate(cases):
        geometry_axis = fig.add_subplot(grid[0, index])
        _draw_layout(geometry_axis, layouts[case], (lower, upper), index == 0)
        geometry_axis.set_title(titles[case], fontsize=10.7, weight="bold", pad=4)
        axis = fig.add_subplot(grid[1, index], sharey=profile_axes[0] if profile_axes else None)
        profile_axes.append(axis)
        axis.plot(radius, truth[index], color=INK, linewidth=2.8, label="COMSOL")
        axis.plot(radius, dimension, color=GREY, linewidth=1.9, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, local[index], color=BLUE, linewidth=2.5, label="Local-field SDF v29")
        axis.text(0.025, 0.04,
                  f"relative L2: SDF {errors[(case, 'Local-field SDF v29')]:.2f}% | Dimension {errors[(case, 'Dimension-UNO')]:.2f}%",
                  transform=axis.transAxes, fontsize=8.2, color="#344054",
                  bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#D0D5DD", "alpha": 0.94})
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        else:
            axis.tick_params(labelleft=False)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = profile_axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=3, frameon=False, fontsize=9.2)
    generated = []
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        path = OUT_DIR / f"00_bohm_flux_height_gradient_levels_comsol_comparison.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white", **kwargs)
        generated.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    ET.parse(OUT_DIR / "00_bohm_flux_height_gradient_levels_comsol_comparison.svg")
    return generated


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = COMSOL_DIR / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    completed = set(manifest.get("completed_variants", []))
    cases = ["anchor", "height_gradient_mild", "height_gradient"]
    if not set(cases).issubset(completed):
        missing = sorted(set(cases) - completed)
        raise RuntimeError(f"required COMSOL height-gradient cases are missing: {missing}")
    radius, truth = _truth_profiles(cases)
    with np.load(SURROGATE, allow_pickle=False) as pack:
        saved_cases = [str(value) for value in pack["case_names"]]
        dimension = np.asarray(pack["dimension"], dtype=np.float64)
        all_local = np.asarray(pack["local_field_v29"], dtype=np.float64)
        local = np.stack([all_local[saved_cases.index(case)] for case in cases])

    rows, response_rows = [], []
    errors: dict[tuple[str, str], float] = {}
    for index, case in enumerate(cases):
        for model, prediction in (("Dimension-UNO", dimension), ("Local-field SDF v29", local[index])):
            error = _relative_l2(prediction, truth[index])
            rows.append({"case": case, "model": model, "relative_l2_error_pct": error})
            errors[(case, model)] = error
        if index:
            pred_delta, truth_delta = local[index] - local[0], truth[index] - truth[0]
            response_rows.append({
                "case": case,
                "comsol_change_rel_anchor_pct": _relative_l2(truth[index], truth[0]),
                "sdf_change_rel_anchor_pct": _relative_l2(local[index], local[0]),
                "dimension_change_rel_anchor_pct": 0.0,
                "response_norm_ratio_pred_over_comsol": float(np.linalg.norm(pred_delta) / max(np.linalg.norm(truth_delta), 1.0e-30)),
                "response_direction_cosine": _cosine(pred_delta, truth_delta),
            })
    _write_csv(OUT_DIR / "profile_accuracy.csv", rows)
    _write_csv(OUT_DIR / "response_metrics.csv", response_rows)
    np.savez_compressed(OUT_DIR / "comparison_arrays.npz", radial_centers=radius, comsol=truth,
                        dimension=dimension, local_field_v29=local, case_names=np.asarray(cases))
    generated = _plot(cases, radius, truth, dimension, local, _layouts(), errors)
    summary = {
        "schema": "icp_uno_height_gradient_levels_evaluation_v34",
        "height_offsets_cm": {
            "height_gradient_mild": list(cv32.MILD_HEIGHT_OFFSETS_CM),
            "height_gradient": list(cv32.HEIGHT_OFFSETS_CM),
        },
        "cases": cases,
        "profile_accuracy": rows,
        "response_fidelity": response_rows,
        "generated_files": generated,
        "comsol_manifest": str(manifest_path.relative_to(ROOT)),
    }
    (OUT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
