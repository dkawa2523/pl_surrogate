#!/usr/bin/env python
"""Evaluate fixed local-field SDF v29 on unseen coil size and height changes.

The script is intentionally independent from ``src/``.  It does not train or
modify a model and it does not run or create COMSOL teacher cases.  It reuses
the completed COMSOL 6.4 validation cases created by
``run_icp_uno_three_geometry_comsol_v1.py`` and compares their Bohm-flux
profiles with the fixed three-seed v29 ensemble and the fixed Dimension-UNO
prediction.

Cases:

* anchor: unchanged three-coil layout;
* individual_size: only the middle coil side length is multiplied by 1.6;
* individual_height: only the middle coil is shifted +1.5 cm in z.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3  # noqa: E402
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7  # noqa: E402
from experiments.conference.scripts import run_icp_local_field_operator_v29 as v29  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402
from experiments.icp_stage4.axisymmetric_vacuum_field import coil_layout_vacuum_field  # noqa: E402
from plasma_surrogate.preprocessing.spatial_features import part_sdf_maps_from_stack  # noqa: E402


DEFAULT_COMSOL = ROOT / "artifacts/comsol_validation/uno_three_geometry_v1"
DEFAULT_TRUTH = ROOT / "reports/icp_conference_materials/uno_three_geometry_comsol_validation_v1/comparison_arrays.npz"
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_local_field_size_height_v31"
CASES = ("anchor", "individual_size", "individual_height")
CASE_TITLES = (
    "Original coil layout",
    "Middle coil: side length x1.6",
    "Middle coil: axial position +1.5 cm",
)
SOURCE_CASE_INDICES = (0, 2, 3)
SEEDS = (411, 823, 1237)
SIZE_FACTOR = 1.6
HEIGHT_SHIFT_CM = 1.5

INK = "#111827"
MID = "#667085"
GRID = "#E5E7EB"
BLUE = "#2F6BFF"
BLUE_DARK = "#1E429F"
ORANGE = "#E69F00"
ORANGE_DARK = "#7A4A00"
GREY = "#9CA3AF"
FIXED = "#D0D5DD"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comsol-dir", type=Path, default=DEFAULT_COMSOL)
    parser.add_argument("--truth", type=Path, default=DEFAULT_TRUTH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seeds", default=",".join(str(value) for value in SEEDS))
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(truth, dtype=np.float64)
    return float(100.0 * np.linalg.norm(pred - ref) / max(np.linalg.norm(ref), 1.0e-30))


def _cosine(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64).ravel()
    b = np.asarray(second, dtype=np.float64).ravel()
    return float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1.0e-30))


def _load_and_check_comsol(comsol_dir: Path) -> dict[str, Any]:
    manifest_path = comsol_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not bool(manifest.get("complete")):
        raise RuntimeError(f"COMSOL validation is incomplete: {manifest_path}")
    runs = {str(row["name"]): row for row in manifest["runs"]}
    for case in CASES:
        if case not in runs or runs[case].get("status") not in {"success", "skipped_complete"}:
            raise RuntimeError(f"COMSOL case is unavailable: {case}")
        for relative in runs[case].get("outputs", {}).values():
            path = comsol_dir / relative
            if not path.is_file() or path.stat().st_size < 1000:
                raise RuntimeError(f"COMSOL output is missing or too small: {path}")
    size = runs["individual_size"]
    height = runs["individual_height"]
    if size.get("operation") != "Scale" or size.get("settings", {}).get("factor") != ["1.6", "1.6"]:
        raise RuntimeError("unexpected COMSOL size intervention")
    if height.get("operation") != "Move" or height.get("settings", {}).get("displ") != ["0[cm]", "1.5[cm]"]:
        raise RuntimeError("unexpected COMSOL height intervention")
    for case in CASES:
        selection = runs[case]["selection_qa"]
        if sorted(selection["coil_domain_entities"]) != sorted(selection["magnetic_fields_coil_entities"]):
            raise RuntimeError(f"COMSOL coil-domain selection mismatch: {case}")
    return manifest


def _layout_variants(layout_path: Path) -> list[list[dict[str, float]]]:
    anchor = v25._active_coils(layout_path, 0.0)
    if len(anchor) != 3:
        raise ValueError(f"expected three active coils, got {len(anchor)}")
    middle = len(anchor) // 2
    size = [dict(coil) for coil in anchor]
    size[middle]["width"] *= SIZE_FACTOR
    size[middle]["height"] *= SIZE_FACTOR
    height = [dict(coil) for coil in anchor]
    height[middle]["z_center"] += HEIGHT_SHIFT_CM
    return [[dict(coil) for coil in anchor], size, height]


def _mask_geometry(mask: np.ndarray, r: np.ndarray, z: np.ndarray) -> dict[str, float]:
    rows, columns = np.where(np.asarray(mask) > 0.5)
    dr = float(np.median(np.diff(r)))
    dz = float(np.median(np.diff(z)))
    return {
        "r_center_cm": float(0.5 * (r[columns.min()] + r[columns.max()])),
        "z_center_cm": float(0.5 * (z[rows.min()] + z[rows.max()])),
        "width_cm": float((columns.max() - columns.min() + 1) * dr),
        "height_cm": float((rows.max() - rows.min() + 1) * dz),
        "active_pixels": int(rows.size),
    }


def _raw_inputs(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, float]]], list[dict[str, Any]]]:
    row = next(item for item in v25._rows(v25.DATASET / "index_ignited.csv") if item["case_id"] == v25.ANCHOR_CASE)
    with np.load(v25.DATASET / row["structure_npz"], allow_pickle=False) as stored:
        base = np.asarray(stored["part_mask_stack"], dtype=np.float32)
        r = np.asarray(stored["r_coords"], dtype=np.float32)
        z = np.asarray(stored["z_coords"], dtype=np.float32)
        stored_sdfs = [np.asarray(stored[f"sdf_coil_{slot + 1:02d}"], dtype=np.float32) for slot in range(6)]
    active = v3._active_part_indices(base)
    if len(active) != 3:
        raise ValueError(f"expected three active mask slots, got {active}")
    middle_slot = active[1]
    dz = float(np.median(np.diff(z)))
    height_pixels = int(round(HEIGHT_SHIFT_CM / dz))

    anchor = base.copy()
    size = base.copy()
    size[middle_slot] = v7._resize_square(base[middle_slot], SIZE_FACTOR)
    height = base.copy()
    height[middle_slot] = v7._shift_mask(base[middle_slot], row_shift=height_pixels)
    stacks = [anchor, size, height]
    for case, stack in zip(CASES, stacks, strict=True):
        v7._check_no_overlap(stack, active, f"v31 {case}")

    layout_path = ROOT / f"data/outputs_icp_stage4_enriched_360/structure/coil_layout/{v25.ANCHOR_CASE}__coil_layout.csv"
    layouts = _layout_variants(layout_path)
    coils_all: list[np.ndarray] = []
    vacuum_all: list[np.ndarray] = []
    input_rows: list[dict[str, Any]] = []
    for case_index, (case, stack, layout) in enumerate(zip(CASES, stacks, layouts, strict=True)):
        sdf_maps = (
            {f"sdf_coil_{slot + 1:02d}": stored_sdfs[slot] for slot in range(6)}
            if case == "anchor"
            else part_sdf_maps_from_stack(stack, slot_count=6)
        )
        per_coil = np.zeros((6, 2, v29.GRID_H, v29.GRID_W), dtype=np.float32)
        for slot in range(6):
            per_coil[slot, 0] = v25._pool(np.tanh(sdf_maps[f"sdf_coil_{slot + 1:02d}"] / 40.0))
            per_coil[slot, 1] = v25._pool(stack[slot])
        vacuum_dict = coil_layout_vacuum_field(
            r_coords=r,
            z_coords=z,
            coils=layout,
            length_unit_to_m=1.0e-2,
            quadrature_order=1,
        )
        vacuum_raw = np.stack(
            [v25._pool(vacuum_dict[key]) for key in ("vacuum_aphi_unit", "vacuum_br_unit", "vacuum_bz_unit", "vacuum_bmag_unit")]
        )
        coils_all.append(per_coil)
        vacuum_all.append(vacuum_raw)
        mask_geometry = _mask_geometry(stack[middle_slot], r, z)
        layout_geometry = layout[len(layout) // 2]
        input_rows.append(
            {
                "case": case,
                **{f"mask_{key}": value for key, value in mask_geometry.items()},
                "layout_r_center_cm": float(layout_geometry["r_center"]),
                "layout_z_center_cm": float(layout_geometry["z_center"]),
                "layout_width_cm": float(layout_geometry["width"]),
                "layout_height_cm": float(layout_geometry["height"]),
                "sdf_input_l2_change_vs_anchor": 0.0 if case_index == 0 else float(np.linalg.norm(per_coil - coils_all[0])),
                "vacuum_input_relative_l2_change_vs_anchor_pct": 0.0 if case_index == 0 else _relative_l2(vacuum_raw, vacuum_all[0]),
            }
        )

    if not np.isclose(input_rows[1]["layout_width_cm"] / input_rows[0]["layout_width_cm"], SIZE_FACTOR):
        raise RuntimeError("v29 size layout does not match the COMSOL factor")
    if not np.isclose(input_rows[1]["layout_height_cm"] / input_rows[0]["layout_height_cm"], SIZE_FACTOR):
        raise RuntimeError("v29 size layout does not match the COMSOL factor")
    if not np.isclose(input_rows[2]["layout_z_center_cm"] - input_rows[0]["layout_z_center_cm"], HEIGHT_SHIFT_CM):
        raise RuntimeError("v29 height layout does not match the COMSOL displacement")

    counts = np.full(len(CASES), len(active), dtype=np.int64)
    condition_raw = v25._condition_features(
        np.full(len(CASES), float(row["pp"])),
        np.full(len(CASES), float(row["pp0"])),
        counts,
    )
    condition = ((condition_raw - state["condition_mean"]) / state["condition_std"]).astype(np.float32)
    vacuum = np.arcsinh(
        np.asarray(vacuum_all, dtype=np.float32) / state["vacuum_scale"][None, :, None, None]
    ).astype(np.float32)
    return np.asarray(coils_all), counts, condition, vacuum, layouts, input_rows


@torch.no_grad()
def _predict_seed(checkpoint: Path, device: torch.device) -> tuple[np.ndarray, list[list[dict[str, float]]], list[dict[str, Any]]]:
    model, payload = v29._restore(checkpoint, device)
    state = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    coils, counts, condition, vacuum, layouts, input_rows = _raw_inputs(state)
    output = model(
        torch.from_numpy(coils).to(device),
        torch.from_numpy(counts).to(device),
        torch.from_numpy(condition).to(device),
        torch.from_numpy(vacuum).to(device),
    )
    _, _, flux = v25._decode_profile(output["profile"].cpu().numpy(), condition, state)
    return flux, layouts, input_rows


def _draw_layout(
    axis: plt.Axes,
    layout: list[dict[str, float]],
    anchor: list[dict[str, float]],
    y_limits: tuple[float, float],
    show_ylabel: bool,
) -> None:
    middle = len(layout) // 2
    for index, coil in enumerate(layout):
        face = ORANGE if index == middle else FIXED
        edge = ORANGE_DARK if index == middle else MID
        axis.add_patch(
            Rectangle(
                (coil["r_center"] - coil["width"] / 2.0, coil["z_center"] - coil["height"] / 2.0),
                coil["width"],
                coil["height"],
                facecolor=face,
                edgecolor=edge,
                linewidth=1.1,
            )
        )
    original = anchor[middle]
    axis.add_patch(
        Rectangle(
            (original["r_center"] - original["width"] / 2.0, original["z_center"] - original["height"] / 2.0),
            original["width"],
            original["height"],
            fill=False,
            edgecolor=BLUE,
            linewidth=1.35,
            linestyle="--",
        )
    )
    axis.set_xlim(0.0, 30.0)
    axis.set_ylim(*y_limits)
    axis.set_xlabel("radial position r (cm)", fontsize=7.8)
    if show_ylabel:
        axis.set_ylabel("axial z (cm)", fontsize=7.8)
    else:
        axis.tick_params(labelleft=False)
    axis.tick_params(labelsize=7.0, length=2)
    axis.spines[["top", "right"]].set_visible(False)


def _plot(
    out_dir: Path,
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    local: np.ndarray,
    layouts: list[list[dict[str, float]]],
    error_lookup: dict[tuple[str, str], float],
) -> list[str]:
    fig = plt.figure(figsize=(15.4, 6.7))
    grid = fig.add_gridspec(2, 3, height_ratios=(0.78, 3.2), hspace=0.20, wspace=0.23)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.865, bottom=0.13)
    fig.suptitle("Bohm-flux profiles for unseen coil size and height changes", fontsize=17, weight="bold", y=0.972)
    fig.text(
        0.5,
        0.925,
        "The v29 ensemble is fixed; the size/height COMSOL cases were not used for training or model selection.",
        ha="center",
        color=MID,
        fontsize=9.8,
    )
    lower_edges = [coil["z_center"] - coil["height"] / 2.0 for layout in layouts for coil in layout]
    upper_edges = [coil["z_center"] + coil["height"] / 2.0 for layout in layouts for coil in layout]
    y_limits = (min(lower_edges) - 0.45, max(upper_edges) + 0.45)
    profile_axes: list[plt.Axes] = []
    for index, (case, title) in enumerate(zip(CASES, CASE_TITLES, strict=True)):
        layout_axis = fig.add_subplot(grid[0, index])
        _draw_layout(layout_axis, layouts[index], layouts[0], y_limits, index == 0)
        layout_axis.set_title(title, fontsize=11.2, weight="bold", pad=4)
        axis = fig.add_subplot(grid[1, index], sharey=profile_axes[0] if profile_axes else None)
        profile_axes.append(axis)
        axis.plot(radius, truth[index], color=INK, linewidth=2.8, label="COMSOL")
        axis.plot(radius, dimension, color=GREY, linewidth=1.9, linestyle="--", label="Dimension-UNO")
        axis.plot(radius, local[index], color=BLUE, linewidth=2.5, label="Local-field SDF v29")
        axis.text(
            0.025,
            0.04,
            f"relative L2: SDF {error_lookup[(case, 'Local-field SDF v29')]:.2f}% | Dimension {error_lookup[(case, 'Dimension-UNO')]:.2f}%",
            transform=axis.transAxes,
            fontsize=8.35,
            color="#344054",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#D0D5DD", "alpha": 0.94},
        )
        axis.set_xlabel("wafer radius r (cm)")
        if index == 0:
            axis.set_ylabel(r"Bohm flux $\Gamma_B$ (m$^{-2}$ s$^{-1}$)")
        else:
            axis.tick_params(labelleft=False)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = profile_axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=3, frameon=False, fontsize=9.2)
    fig.text(
        0.985,
        0.018,
        "COMSOL 6.4 / std2; dashed blue rectangle = original middle coil",
        ha="right",
        fontsize=7.8,
        color=MID,
    )
    generated: list[str] = []
    for suffix, kwargs in (("svg", {}), ("png", {"dpi": 210})):
        path = out_dir / f"00_bohm_flux_local_field_size_height_comsol_comparison.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor="white", **kwargs)
        generated.append(str(path.relative_to(ROOT)))
    plt.close(fig)
    return generated


def main() -> None:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(value.strip()) for value in str(args.seeds).split(",") if value.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    manifest = _load_and_check_comsol(args.comsol_dir.resolve())
    with np.load(args.truth.resolve(), allow_pickle=False) as pack:
        radius = np.asarray(pack["radial_centers"], dtype=np.float64)
        truth_all = np.asarray(pack["comsol_wafer_profiles"], dtype=np.float64)
        dimension = np.asarray(pack["dimension_wafer_profile"], dtype=np.float64)
    truth = truth_all[np.asarray(SOURCE_CASE_INDICES)]
    if truth.shape != (3, v29.RADIAL_BINS) or dimension.shape != (v29.RADIAL_BINS,):
        raise ValueError(f"unexpected profile shapes: truth={truth.shape}, dimension={dimension.shape}")
    if not np.all(np.isfinite(truth)) or not np.all(np.isfinite(dimension)):
        raise ValueError("COMSOL or Dimension-UNO profiles contain non-finite values")

    device = v29._device()
    per_seed: list[np.ndarray] = []
    layouts: list[list[dict[str, float]]] | None = None
    input_rows: list[dict[str, Any]] | None = None
    for seed in seeds:
        checkpoint = v29.RUN_ROOT / f"seed_{seed}/best.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        prediction, layouts, seed_input_rows = _predict_seed(checkpoint, device)
        per_seed.append(prediction)
        if input_rows is None:
            input_rows = seed_input_rows
        else:
            for first, current in zip(input_rows, seed_input_rows, strict=True):
                for key in first:
                    if isinstance(first[key], (float, int)) and not np.isclose(float(first[key]), float(current[key]), rtol=1.0e-6, atol=1.0e-8):
                        raise RuntimeError(f"input preprocessing differs by seed: {first['case']} {key}")
        gc.collect()
        torch.cuda.empty_cache()
    local = np.mean(np.asarray(per_seed, dtype=np.float64), axis=0)
    if not np.all(np.isfinite(local)):
        raise ValueError("v29 prediction contains non-finite values")

    existing_v29 = v29.REPORT_ROOT / "comparison_arrays.npz"
    with np.load(existing_v29, allow_pickle=False) as pack:
        original_anchor = np.asarray(pack["local_field_v29"], dtype=np.float64)[1]
    anchor_reproduction_pct = _relative_l2(local[0], original_anchor)
    if anchor_reproduction_pct > 1.0e-4:
        raise RuntimeError(f"v29 anchor reproduction failed: {anchor_reproduction_pct:.6g}%")

    rows: list[dict[str, Any]] = []
    error_lookup: dict[tuple[str, str], float] = {}
    for index, case in enumerate(CASES):
        for model, prediction in (
            ("Dimension-UNO", dimension),
            ("Local-field SDF v29", local[index]),
        ):
            error = _relative_l2(prediction, truth[index])
            rows.append({"case": case, "model": model, "relative_l2_error_pct": error})
            error_lookup[(case, model)] = error

    response_rows: list[dict[str, Any]] = []
    for index, case in ((1, "individual_size"), (2, "individual_height")):
        pred_delta = local[index] - local[0]
        truth_delta = truth[index] - truth[0]
        response_rows.append(
            {
                "case": case,
                "comsol_change_rel_anchor_pct": _relative_l2(truth[index], truth[0]),
                "sdf_change_rel_anchor_pct": _relative_l2(local[index], local[0]),
                "dimension_change_rel_anchor_pct": 0.0,
                "response_norm_ratio_pred_over_comsol": float(np.linalg.norm(pred_delta) / max(np.linalg.norm(truth_delta), 1.0e-30)),
                "response_direction_cosine": _cosine(pred_delta, truth_delta),
                "delta_relative_l2_error_pct": _relative_l2(pred_delta, truth_delta),
            }
        )

    profile_rows: list[dict[str, Any]] = []
    for case_index, case in enumerate(CASES):
        for bin_index, radius_cm in enumerate(radius):
            profile_rows.append(
                {
                    "case": case,
                    "radial_bin": bin_index + 1,
                    "radius_cm": float(radius_cm),
                    "comsol_flux_m2_s": float(truth[case_index, bin_index]),
                    "dimension_flux_m2_s": float(dimension[bin_index]),
                    "local_field_sdf_v29_flux_m2_s": float(local[case_index, bin_index]),
                }
            )

    assert layouts is not None and input_rows is not None
    _write_csv(out_dir / "profile_accuracy.csv", rows)
    _write_csv(out_dir / "response_metrics.csv", response_rows)
    _write_csv(out_dir / "profile_bins.csv", profile_rows)
    _write_csv(out_dir / "input_geometry_qa.csv", input_rows)
    np.savez_compressed(
        out_dir / "comparison_arrays.npz",
        radial_centers=radius,
        comsol=truth,
        dimension=dimension,
        local_field_v29=local,
        per_seed=np.asarray(per_seed),
        case_names=np.asarray(CASES),
    )
    generated = _plot(out_dir, radius, truth, dimension, local, layouts, error_lookup)
    summary = {
        "schema": "icp_local_field_size_height_v31",
        "evaluation_only": True,
        "retraining": False,
        "new_comsol_teacher_cases": 0,
        "model_selection_uses_these_cases": False,
        "model": {"name": "Local-field SDF v29", "seeds": seeds},
        "comsol": {
            "version": manifest.get("comsol_version"),
            "study": manifest.get("study"),
            "completed_local": manifest.get("completed_local"),
            "source_manifest": str((args.comsol_dir.resolve() / "run_manifest.json").relative_to(ROOT)),
        },
        "cases": {
            "anchor": "unchanged",
            "individual_size": {"middle_coil_side_length_factor": SIZE_FACTOR},
            "individual_height": {"middle_coil_axial_shift_cm": HEIGHT_SHIFT_CM},
        },
        "v29_anchor_reproduction_relative_l2_pct": anchor_reproduction_pct,
        "absolute_profile_accuracy": rows,
        "response_fidelity": response_rows,
        "input_geometry_qa": input_rows,
        "generated_files": generated,
    }
    (out_dir / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    report_lines = [
        "# Validation report: local-field SDF v29 on coil size and height",
        "",
        "## Overall assessment",
        "",
        "The fixed v29 ensemble was evaluated against completed COMSOL 6.4 cases. No retraining or external-case model selection was performed.",
        "",
        f"- v29 anchor reproduction error: {anchor_reproduction_pct:.8f}%",
        f"- COMSOL manifest complete: {bool(manifest.get('complete'))}",
        "- COMSOL magnetic-field coil domains match the geometry coil domains in all three cases.",
        "- The v29 mask/SDF layout and analytical-vacuum layout use the same x1.6 size factor and +1.5 cm axial displacement as COMSOL.",
        "- All plotted profiles contain 20 finite radial bins on one shared scale.",
        "",
        "## Profile accuracy",
        "",
        "| case | Dimension-UNO relative L2 | Local-field SDF v29 relative L2 |",
        "|---|---:|---:|",
    ]
    for case in CASES:
        report_lines.append(
            f"| {case} | {error_lookup[(case, 'Dimension-UNO')]:.3f}% | {error_lookup[(case, 'Local-field SDF v29')]:.3f}% |"
        )
    report_lines.extend(["", "## Response fidelity", "", "| case | magnitude ratio | direction cosine |", "|---|---:|---:|"])
    for row in response_rows:
        report_lines.append(
            f"| {row['case']} | {row['response_norm_ratio_pred_over_comsol']:.3f} | {row['response_direction_cosine']:.3f} |"
        )
    report_lines.extend(
        [
            "",
            "## Required caveat",
            "",
            "These are two pre-existing external geometry cases. They are useful direct checks but are not a statistical guarantee for arbitrary unseen coil size or height changes.",
            "",
        ]
    )
    (out_dir / "VALIDATION_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")
    print(json.dumps({"errors": rows, "response": response_rows, "generated": generated}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

