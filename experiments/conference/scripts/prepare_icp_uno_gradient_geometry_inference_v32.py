#!/usr/bin/env python
"""Prepare fixed-v29 and Dimension-UNO predictions for gradient geometries.

This is an inference-only companion to
``run_icp_uno_gradient_geometry_comsol_v32.py``.  It creates the anchor,
size-only, and height-only layouts without touching ``src/``, the training
data, or checkpoints.
COMSOL truth is deliberately not approximated when it is unavailable.
"""

from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3  # noqa: E402
from experiments.conference.scripts import plot_icp_uno_three_geometry_freedoms_v7 as v7  # noqa: E402
from experiments.conference.scripts import run_icp_local_field_operator_v29 as v29  # noqa: E402
from experiments.conference.scripts import run_icp_two_route_accuracy_v25 as v25  # noqa: E402
from experiments.conference.scripts import run_icp_uno_gradient_geometry_comsol_v32 as comsol_v32  # noqa: E402
from experiments.icp_stage4.axisymmetric_vacuum_field import coil_layout_vacuum_field  # noqa: E402
from plasma_surrogate.preprocessing.spatial_features import part_sdf_maps_from_stack  # noqa: E402


OUT_DIR = ROOT / "reports/icp_conference_materials/uno_local_field_height_gradient_levels_v34"
DIMENSION_SOURCE = ROOT / "reports/icp_conference_materials/uno_three_geometry_comsol_validation_v1/comparison_arrays.npz"
CASES = ("anchor", "height_gradient_mild", "height_gradient")
SEEDS = (411, 823, 1237)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty rows: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _relative_l2(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    return float(100.0 * np.linalg.norm(a - b) / max(np.linalg.norm(b), 1.0e-30))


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


def _layouts() -> list[list[dict[str, float]]]:
    path = ROOT / f"data/outputs_icp_stage4_enriched_360/structure/coil_layout/{v25.ANCHOR_CASE}__coil_layout.csv"
    anchor = v25._active_coils(path, 0.0)
    if len(anchor) != 3:
        raise ValueError(f"expected three active coils, got {len(anchor)}")
    mild = [dict(coil) for coil in anchor]
    strong = [dict(coil) for coil in anchor]
    for index in range(len(anchor)):
        mild[index]["z_center"] += float(comsol_v32.MILD_HEIGHT_OFFSETS_CM[index])
        strong[index]["z_center"] += float(comsol_v32.HEIGHT_OFFSETS_CM[index])
    return [[dict(coil) for coil in anchor], mild, strong]


def _raw_inputs(state: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[list[dict[str, float]]], list[dict[str, Any]]]:
    row = next(item for item in v25._rows(v25.DATASET / "index_ignited.csv") if item["case_id"] == v25.ANCHOR_CASE)
    with np.load(v25.DATASET / row["structure_npz"], allow_pickle=False) as stored:
        base = np.asarray(stored["part_mask_stack"], dtype=np.float32)
        r = np.asarray(stored["r_coords"], dtype=np.float32)
        z = np.asarray(stored["z_coords"], dtype=np.float32)
        stored_sdfs = [np.asarray(stored[f"sdf_coil_{slot + 1:02d}"], dtype=np.float32) for slot in range(6)]
    active = v3._active_part_indices(base)
    if len(active) != 3:
        raise ValueError(f"expected three active slots, got {active}")
    dz = float(np.median(np.diff(z)))

    anchor = base.copy()
    mild = base.copy()
    strong = base.copy()
    for active_index, slot in enumerate(active):
        mild_pixels = int(round(float(comsol_v32.MILD_HEIGHT_OFFSETS_CM[active_index]) / dz))
        strong_pixels = int(round(float(comsol_v32.HEIGHT_OFFSETS_CM[active_index]) / dz))
        mild[slot] = v7._shift_mask(base[slot], row_shift=mild_pixels)
        strong[slot] = v7._shift_mask(base[slot], row_shift=strong_pixels)
    stacks = [anchor, mild, strong]
    for case, stack in zip(CASES, stacks, strict=True):
        v7._check_no_overlap(stack, active, case)

    layouts = _layouts()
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
        for coil_index, slot in enumerate(active):
            mask_geometry = _mask_geometry(stack[slot], r, z)
            layout_geometry = layout[coil_index]
            offsets = {
                "height_gradient_mild": comsol_v32.MILD_HEIGHT_OFFSETS_CM,
                "height_gradient": comsol_v32.HEIGHT_OFFSETS_CM,
            }
            height_offset = float(offsets.get(case, (0.0, 0.0, 0.0))[coil_index])
            input_rows.append(
                {
                    "case": case,
                    "coil_index": coil_index + 1,
                    **{f"mask_{key}": value for key, value in mask_geometry.items()},
                    "layout_r_center_cm": float(layout_geometry["r_center"]),
                    "layout_z_center_cm": float(layout_geometry["z_center"]),
                    "layout_width_cm": float(layout_geometry["width"]),
                    "layout_height_cm": float(layout_geometry["height"]),
                    "effective_height_parameter_cm": float(comsol_v32.ANCHOR_PARAMETERS["zzc"])
                    + height_offset,
                    "within_train_size_range": bool(
                        comsol_v32.TRAIN_RANGES["coil_side_length_cm"][0]
                        <= float(layout_geometry["width"])
                        <= comsol_v32.TRAIN_RANGES["coil_side_length_cm"][1]
                    ),
                    "within_train_height_range": bool(
                        comsol_v32.TRAIN_RANGES["common_height_parameter_cm"][0]
                        <= float(comsol_v32.ANCHOR_PARAMETERS["zzc"]) + height_offset
                        <= comsol_v32.TRAIN_RANGES["common_height_parameter_cm"][1]
                    ),
                    "within_train_height_central_50pct": bool(
                        comsol_v32.TRAIN_RANGES["common_height_parameter_central_50pct_cm"][0]
                        <= float(comsol_v32.ANCHOR_PARAMETERS["zzc"])
                        + height_offset
                        <= comsol_v32.TRAIN_RANGES["common_height_parameter_central_50pct_cm"][1]
                    ),
                    "sdf_case_l2_change_vs_anchor": 0.0 if case_index == 0 else float(np.linalg.norm(per_coil - coils_all[0])),
                    "vacuum_case_relative_l2_change_vs_anchor_pct": 0.0 if case_index == 0 else _relative_l2(vacuum_raw, vacuum_all[0]),
                }
            )

    if not all(
        bool(row["within_train_size_range"])
        and bool(row["within_train_height_range"])
        and bool(row["within_train_height_central_50pct"])
        for row in input_rows
    ):
        raise RuntimeError("a gradient geometry value is outside the required v29 training support")
    counts = np.full(len(CASES), len(active), dtype=np.int64)
    raw_condition = v25._condition_features(
        np.full(len(CASES), float(row["pp"])),
        np.full(len(CASES), float(row["pp0"])),
        counts,
    )
    condition = ((raw_condition - state["condition_mean"]) / state["condition_std"]).astype(np.float32)
    vacuum = np.arcsinh(
        np.asarray(vacuum_all, dtype=np.float32) / state["vacuum_scale"][None, :, None, None]
    ).astype(np.float32)
    return np.asarray(coils_all), counts, condition, vacuum, layouts, input_rows


@torch.no_grad()
def _predict(checkpoint: Path, device: torch.device) -> tuple[np.ndarray, list[list[dict[str, float]]], list[dict[str, Any]]]:
    model, payload = v29._restore(checkpoint, device)
    state = {key: np.asarray(value) for key, value in payload["normalization"].items()}
    coils, counts, condition, vacuum, layouts, rows = _raw_inputs(state)
    output = model(
        torch.from_numpy(coils).to(device),
        torch.from_numpy(counts).to(device),
        torch.from_numpy(condition).to(device),
        torch.from_numpy(vacuum).to(device),
    )
    _, _, flux = v25._decode_profile(output["profile"].cpu().numpy(), condition, state)
    return flux, layouts, rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = v29._device()
    per_seed: list[np.ndarray] = []
    layouts: list[list[dict[str, float]]] | None = None
    input_rows: list[dict[str, Any]] | None = None
    for seed in SEEDS:
        prediction, layouts, current_rows = _predict(v29.RUN_ROOT / f"seed_{seed}/best.pt", device)
        per_seed.append(prediction)
        if input_rows is None:
            input_rows = current_rows
        gc.collect()
        torch.cuda.empty_cache()
    local = np.mean(np.asarray(per_seed, dtype=np.float64), axis=0)
    with np.load(DIMENSION_SOURCE, allow_pickle=False) as pack:
        radius = np.asarray(pack["radial_centers"], dtype=np.float64)
        dimension = np.asarray(pack["dimension_wafer_profile"], dtype=np.float64)
    with np.load(v29.REPORT_ROOT / "comparison_arrays.npz", allow_pickle=False) as pack:
        prior_anchor = np.asarray(pack["local_field_v29"], dtype=np.float64)[1]
    anchor_reproduction = _relative_l2(local[0], prior_anchor)
    if anchor_reproduction > 1.0e-4:
        raise RuntimeError(f"v29 anchor reproduction failed: {anchor_reproduction}%")
    if not np.all(np.isfinite(local)):
        raise ValueError("non-finite v29 prediction")

    response_rows = [
        {
            "case": case,
            "local_field_sdf_v29_change_rel_anchor_pct": _relative_l2(local[index], local[0]),
            "dimension_uno_change_rel_anchor_pct": 0.0,
        }
        for index, case in enumerate(CASES[1:], start=1)
    ]
    profile_rows: list[dict[str, Any]] = []
    for case_index, case in enumerate(CASES):
        for bin_index, radius_cm in enumerate(radius):
            profile_rows.append(
                {
                    "case": case,
                    "radial_bin": bin_index + 1,
                    "radius_cm": float(radius_cm),
                    "dimension_flux_m2_s": float(dimension[bin_index]),
                    "local_field_sdf_v29_flux_m2_s": float(local[case_index, bin_index]),
                }
            )
    assert layouts is not None and input_rows is not None
    _write_csv(OUT_DIR / "surrogate_response.csv", response_rows)
    _write_csv(OUT_DIR / "surrogate_profile_bins.csv", profile_rows)
    _write_csv(OUT_DIR / "input_geometry_qa.csv", input_rows)
    np.savez_compressed(
        OUT_DIR / "surrogate_predictions.npz",
        radial_centers=radius,
        dimension=dimension,
        local_field_v29=local,
        per_seed=np.asarray(per_seed),
        case_names=np.asarray(CASES),
    )
    summary = {
        "schema": "icp_uno_height_gradient_levels_inference_v34",
        "inference_only": True,
        "comsol_truth_available": False,
        "cases": {
            "height_gradient_mild": {
                "side_lengths_cm": list(comsol_v32.EQUAL_SIZE_CM),
                "axial_offsets_cm": list(comsol_v32.MILD_HEIGHT_OFFSETS_CM),
            },
            "height_gradient": {
                "side_lengths_cm": list(comsol_v32.EQUAL_SIZE_CM),
                "axial_offsets_cm": list(comsol_v32.HEIGHT_OFFSETS_CM),
            },
        },
        "training_ranges": comsol_v32.TRAIN_RANGES,
        "v29_anchor_reproduction_relative_l2_pct": anchor_reproduction,
        "surrogate_response": response_rows,
    }
    (OUT_DIR / "surrogate_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
