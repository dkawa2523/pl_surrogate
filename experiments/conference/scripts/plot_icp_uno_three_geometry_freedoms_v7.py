"""Conference summary of three geometry freedoms hidden from Dimension-UNO.

The controlled interventions start from one training structure and change only
the middle coil: radial position, individual size, or individual axial
position.  All seven Dimension-UNO values remain fixed.  SDF inputs are
reconstructed from each physical mask and passed through the completed
SDF-UNO checkpoint.

This standalone script does not modify training code, checkpoints, or source
data.  The deformed layouts have no simulation truth, so the figure establishes
representation-dependent responsiveness rather than prediction accuracy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.conference.scripts import plot_icp_uno_hidden_geometry_response_v3 as v3


DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_expressiveness_three_freedoms_v7"

BLUE = v3.BLUE
ORANGE = v3.ORANGE
INK = v3.INK
MID = v3.MID
LIGHT = v3.LIGHT
GRID = v3.GRID
WHITE = v3.WHITE


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anchor-case", default="case_g023_op03")
    parser.add_argument("--radial-shift-cm", type=float, default=2.5)
    parser.add_argument("--middle-size-factor", type=float, default=1.6)
    parser.add_argument("--axial-shift-cm", type=float, default=1.5)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=20)
    return parser.parse_args()


def _shift_mask(mask: np.ndarray, *, row_shift: int = 0, column_shift: int = 0) -> np.ndarray:
    source = np.asarray(mask, dtype=np.float32)
    shifted = np.zeros_like(source)
    row_source_start = max(0, -row_shift)
    row_source_stop = min(source.shape[0], source.shape[0] - row_shift)
    column_source_start = max(0, -column_shift)
    column_source_stop = min(source.shape[1], source.shape[1] - column_shift)
    row_target_start = row_source_start + row_shift
    row_target_stop = row_source_stop + row_shift
    column_target_start = column_source_start + column_shift
    column_target_stop = column_source_stop + column_shift
    shifted[row_target_start:row_target_stop, column_target_start:column_target_stop] = source[
        row_source_start:row_source_stop, column_source_start:column_source_stop
    ]
    if int(np.count_nonzero(shifted)) != int(np.count_nonzero(source)):
        raise ValueError("translated coil was clipped")
    return shifted


def _resize_square(mask: np.ndarray, factor: float) -> np.ndarray:
    if factor <= 0.0:
        raise ValueError("size factor must be positive")
    rows, columns = np.where(np.asarray(mask) > 0.5)
    center_row = 0.5 * (float(rows.min()) + float(rows.max()))
    center_column = 0.5 * (float(columns.min()) + float(columns.max()))
    original = max(int(rows.max() - rows.min() + 1), int(columns.max() - columns.min() + 1))
    target = max(1, int(round(original * float(factor))))
    rr, cc = np.indices(mask.shape, dtype=np.float64)
    half = 0.5 * float(target - 1)
    result = ((np.abs(rr - center_row) <= half + 1.0e-9) & (np.abs(cc - center_column) <= half + 1.0e-9)).astype(np.float32)
    if not np.any(result):
        raise ValueError("resized coil is empty")
    return result


def _check_no_overlap(stack: np.ndarray, active: list[int], label: str) -> None:
    if np.any(np.sum(np.asarray(stack)[active] > 0.5, axis=0) > 1):
        raise ValueError(f"coil overlap in {label}")


def _load_anchor(anchor_case: str) -> tuple[dict[str, str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = v3._read_csv(v3.INDEX_CSV)
    case_ids = [row["case_id"] for row in rows]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("duplicate case IDs in dataset index")
    matches = [row for row in rows if row["case_id"] == anchor_case]
    if len(matches) != 1:
        raise ValueError(f"expected one anchor row, got {len(matches)}")
    row = matches[0]
    split = v3._read_json(v3.SPLIT_JSON)
    if anchor_case not in {str(value) for value in split["train"]}:
        raise ValueError("anchor must be a training case")
    with np.load(v3.DATASET_ROOT / row["structure_npz"], allow_pickle=False) as pack:
        stack = np.asarray(pack["part_mask_stack"], dtype=np.float32)
        r = np.asarray(pack["r_coords"], dtype=np.float64)
        z = np.asarray(pack["z_coords"], dtype=np.float64)
        plasma = np.asarray(pack["mask_plasma"], dtype=np.float32) > 0.5
    return row, stack, r, z, plasma


def _anchor_reconstruction_error(row: dict[str, str], base_maps: dict[str, np.ndarray]) -> dict[str, float]:
    with np.load(v3.CASE_PACK, allow_pickle=False) as pack:
        data = np.asarray(pack["data"], dtype=np.float32)
        channels = [str(value) for value in pack["channels"]]
        case_ids = [str(value) for value in pack["case_ids"]]
    lookup = {case_id: index for index, case_id in enumerate(case_ids)}
    case_index = lookup[row["case_id"]]
    result = {}
    for name in ("part_sdf_union", "part_source_mean"):
        result[name] = float(np.max(np.abs(np.asarray(base_maps[name]) - data[case_index, channels.index(name)])))
    if max(result.values()) > 1.0e-6:
        raise ValueError("reconstructed anchor features differ from saved model inputs")
    return result


def _prepare(args: argparse.Namespace) -> dict[str, Any]:
    row, base, r, z, plasma = _load_anchor(str(args.anchor_case))
    dr = float(np.median(np.diff(r)))
    dz = float(np.median(np.diff(z)))
    if not np.isclose(dr, dz, rtol=0.0, atol=1.0e-6):
        raise ValueError("expected an isotropic geometry grid")
    active = v3._active_part_indices(base)
    middle = active[1]

    spacing = base.copy()
    spacing[middle] = _shift_mask(
        base[middle], column_shift=int(round(float(args.radial_shift_cm) / dr))
    )
    size = base.copy()
    size[middle] = _resize_square(base[middle], float(args.middle_size_factor))
    height = base.copy()
    height[middle] = _shift_mask(
        base[middle], row_shift=int(round(float(args.axial_shift_cm) / dz))
    )
    stacks = [base, spacing, size, height]
    labels = ["anchor", "unequal_spacing", "individual_size", "individual_height"]
    for stack, label in zip(stacks, labels, strict=True):
        _check_no_overlap(stack, active, label)
    feature_maps = [v3.part_source_maps_from_stack(stack) for stack in stacks]
    reconstruction = _anchor_reconstruction_error(row, feature_maps[0])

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
    sdf_states = len(
        {
            np.asarray(maps["part_sdf_union"], dtype=np.float32).tobytes()
            + np.asarray(maps["part_source_mean"], dtype=np.float32).tobytes()
            for maps in feature_maps
        }
    )
    if sdf_states != 4:
        raise ValueError(f"expected four distinct SDF inputs, got {sdf_states}")
    profiles = np.asarray(inference["sdf_profiles"], dtype=np.float64)
    profile_changes = 100.0 * (profiles - profiles[0][None]) / np.maximum(np.abs(profiles[0][None]), 1.0e-30)
    if not np.all(np.isfinite(profile_changes)):
        raise ValueError("non-finite predicted wafer response")
    return {
        "row": row,
        "r": r,
        "z": z,
        "plasma": plasma,
        "dr": dr,
        "dz": dz,
        "active": active,
        "middle": middle,
        "stacks": stacks,
        "feature_maps": feature_maps,
        "labels": labels,
        "inference": inference,
        "profile_changes": profile_changes,
        "anchor_reconstruction": reconstruction,
        "sdf_states": sdf_states,
    }


def _crop(data: dict[str, Any], padding_cm: float = 1.2) -> tuple[slice, slice]:
    union = np.max(np.stack([np.max(stack, axis=0) for stack in data["stacks"]]), axis=0) > 0.5
    rows, columns = np.where(union)
    row_pad = int(np.ceil(padding_cm / float(data["dz"])))
    column_pad = int(np.ceil(padding_cm / float(data["dr"])))
    return (
        slice(max(int(rows.min()) - row_pad, 0), min(int(rows.max()) + row_pad + 1, union.shape[0])),
        slice(max(int(columns.min()) - column_pad, 0), min(int(columns.max()) + column_pad + 1, union.shape[1])),
    )


def _physical_panel(
    axis: plt.Axes,
    data: dict[str, Any],
    endpoint_index: int,
    row_slice: slice,
    column_slice: slice,
) -> None:
    stack = np.asarray(data["stacks"][endpoint_index])
    base = np.asarray(data["stacks"][0])
    middle = int(data["middle"])
    fixed = np.max(np.delete(stack, middle, axis=0), axis=0) > 0.5
    moving = stack[middle] > 0.5
    rgb = np.ones((*fixed.shape, 3), dtype=np.float64)
    rgb[fixed] = np.asarray([0.38, 0.42, 0.50])
    rgb[moving] = np.asarray(colors.to_rgb(ORANGE))
    r = np.asarray(data["r"])[column_slice]
    z = np.asarray(data["z"])[row_slice]
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    axis.imshow(rgb[row_slice, column_slice], origin="lower", extent=extent, interpolation="nearest", aspect="equal")
    original_middle = (base[middle] > 0.5)[row_slice, column_slice]
    axis.contour(r, z, original_middle.astype(float), levels=[0.5], colors=[BLUE], linestyles=["--"], linewidths=1.25)
    axis.set_xlabel("Radius r  (cm)")
    axis.set_ylabel("Axial position z  (cm)")
    axis.tick_params(labelsize=7.8)


def _sdf_delta_panel(
    axis: plt.Axes,
    data: dict[str, Any],
    endpoint_index: int,
    row_slice: slice,
    column_slice: slice,
    limit: float,
) -> Any:
    spacing = 0.5 * (float(data["dr"]) + float(data["dz"]))
    before = np.asarray(data["feature_maps"][0]["part_sdf_union"], dtype=np.float64) * spacing
    after = np.asarray(data["feature_maps"][endpoint_index]["part_sdf_union"], dtype=np.float64) * spacing
    delta = (after - before)[row_slice, column_slice]
    r = np.asarray(data["r"])[column_slice]
    z = np.asarray(data["z"])[row_slice]
    extent = [float(r.min()), float(r.max()), float(z.min()), float(z.max())]
    image = axis.imshow(
        delta,
        origin="lower",
        extent=extent,
        cmap="coolwarm",
        norm=colors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
        interpolation="nearest",
        aspect="equal",
    )
    endpoint_mask = np.max(np.asarray(data["stacks"][endpoint_index]), axis=0)[row_slice, column_slice]
    axis.contour(r, z, endpoint_mask, levels=[0.5], colors=[INK], linewidths=0.8)
    axis.text(
        0.03,
        0.95,
        "Dimension input: same 7 numbers",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=7.9,
        color=BLUE,
        fontweight="bold",
        bbox={"facecolor": WHITE, "edgecolor": BLUE, "boxstyle": "round,pad=0.22", "alpha": 0.92},
    )
    axis.set_xlabel("Radius r  (cm)")
    axis.set_ylabel("Axial position z  (cm)")
    axis.tick_params(labelsize=7.8)
    return image


def _output_panel(axis: plt.Axes, data: dict[str, Any], endpoint_index: int, y_limits: tuple[float, float]) -> None:
    radii = np.asarray(data["inference"]["radial_centers"], dtype=np.float64)
    change = np.asarray(data["profile_changes"][endpoint_index], dtype=np.float64)
    axis.axhline(0.0, color=BLUE, linewidth=2.0, linestyle="--", label="Dimension-UNO: 0%")
    axis.plot(radii, change, color=ORANGE, linewidth=2.6, marker="o", markersize=3.2, label="SDF-UNO")
    axis.set_xlim(float(radii.min()), float(radii.max()))
    axis.set_ylim(*y_limits)
    axis.set_xlabel("Wafer radius r  (cm)")
    axis.set_ylabel("Predicted Bohm-flux change  (%)")
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.tick_params(labelsize=8.3)
    maximum = float(np.max(np.abs(change)))
    axis.text(
        0.97,
        0.07,
        f"largest change {maximum:.1f}%",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=ORANGE,
        fontweight="bold",
    )
    axis.legend(frameon=False, loc="upper left", fontsize=7.9)


def _plot(out_dir: Path, data: dict[str, Any], args: argparse.Namespace) -> list[str]:
    row_slice, column_slice = _crop(data)
    spacing = 0.5 * (float(data["dr"]) + float(data["dz"]))
    base_sdf = np.asarray(data["feature_maps"][0]["part_sdf_union"], dtype=np.float64) * spacing
    deltas = []
    for index in (1, 2, 3):
        endpoint = np.asarray(data["feature_maps"][index]["part_sdf_union"], dtype=np.float64) * spacing
        deltas.append((endpoint - base_sdf)[row_slice, column_slice])
    sdf_limit = max(0.2, float(np.percentile(np.abs(np.stack(deltas)), 99.0)))
    output_values = np.asarray(data["profile_changes"][1:], dtype=np.float64)
    low = min(-1.0, float(np.min(output_values)))
    high = max(1.0, float(np.max(output_values)))
    padding = 0.10 * (high - low)
    y_limits = (low - padding, high + padding)

    column_titles = (
        ("UNEQUAL SPACING", f"middle coil: +{float(args.radial_shift_cm):.1f} cm in r"),
        ("INDIVIDUAL SIZE", f"middle coil: ×{float(args.middle_size_factor):.1f} side length"),
        ("INDIVIDUAL HEIGHT", f"middle coil: +{float(args.axial_shift_cm):.1f} cm in z"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(13.333, 8.3))
    fig.subplots_adjust(left=0.075, right=0.925, top=0.79, bottom=0.13, hspace=0.53, wspace=0.30)
    fig.text(0.055, 0.975, "Three coil freedoms: Dimension collapses them, SDF keeps them visible", fontsize=18.5, fontweight="bold", va="top", color=INK)
    fig.text(
        0.055,
        0.923,
        "Actual checkpoint test from one training structure. Only the middle coil changes; all seven Dimension inputs remain fixed.",
        fontsize=10.5,
        color=MID,
        va="top",
    )
    for column, (title, subtitle) in enumerate(column_titles):
        axes[0, column].text(0.5, 1.30, title, transform=axes[0, column].transAxes, ha="center", fontsize=11.2, color=INK, fontweight="bold")
        axes[0, column].text(0.5, 1.16, subtitle, transform=axes[0, column].transAxes, ha="center", fontsize=8.8, color=MID)
        _physical_panel(axes[0, column], data, column + 1, row_slice, column_slice)
        _sdf_delta_panel(axes[1, column], data, column + 1, row_slice, column_slice, sdf_limit)
        _output_panel(axes[2, column], data, column + 1, y_limits)
    axes[0, 0].text(-0.28, 0.5, "1  PHYSICAL\n   LAYOUT", transform=axes[0, 0].transAxes, rotation=90, ha="center", va="center", fontsize=9.6, color=MID, fontweight="bold")
    axes[1, 0].text(-0.28, 0.5, "2  MODEL\n   INPUT", transform=axes[1, 0].transAxes, rotation=90, ha="center", va="center", fontsize=9.6, color=MID, fontweight="bold")
    axes[2, 0].text(-0.28, 0.5, "3  CHECKPOINT\n   PREDICTION", transform=axes[2, 0].transAxes, rotation=90, ha="center", va="center", fontsize=9.6, color=MID, fontweight="bold")
    axes[0, 0].text(0.02, 0.04, "blue dashed = original middle coil\norange = changed middle coil", transform=axes[0, 0].transAxes, fontsize=7.7, color=MID, va="bottom")
    cbar = fig.colorbar(axes[1, 2].images[0], ax=list(axes[1, :]), fraction=0.023, pad=0.02)
    cbar.set_label("Change in SDF input  (cm)")
    fig.text(
        0.055,
        0.045,
        "Dimension has common size/height scalars, but no unequal spacing, per-coil size, or per-coil z position. Prediction changes are model inference, not accuracy evidence; no deformed-layout simulation truth exists.",
        fontsize=9.0,
        color=MID,
    )
    return v3._save(fig, out_dir, "uno_three_hidden_geometry_freedoms")


def _write_report(out_dir: Path, data: dict[str, Any], args: argparse.Namespace, generated: list[str]) -> None:
    metrics = {}
    for index, name in enumerate(data["labels"][1:], start=1):
        change = np.asarray(data["profile_changes"][index], dtype=np.float64)
        metrics[name] = {
            "largest_absolute_radial_bin_change_pct": float(np.max(np.abs(change))),
            "minimum_radial_bin_change_pct": float(np.min(change)),
            "maximum_radial_bin_change_pct": float(np.max(change)),
        }
    summary = {
        "anchor_case": data["row"]["case_id"],
        "controlled_changes": {
            "unequal_spacing_radial_shift_cm": float(args.radial_shift_cm),
            "individual_middle_coil_size_factor": float(args.middle_size_factor),
            "individual_middle_coil_axial_shift_cm": float(args.axial_shift_cm),
        },
        "dimension_distinct_inputs": 1,
        "sdf_distinct_inputs_including_anchor": int(data["sdf_states"]),
        "dimension_predicted_change_pct": 0.0,
        "sdf_predicted_wafer_response": metrics,
        "anchor_feature_reconstruction_max_abs_error": data["anchor_reconstruction"],
        "required_caveat": "No simulation truth exists for the three deformed layouts; the figure demonstrates responsiveness, not accuracy.",
        "generated_files": generated,
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    readme = """# UNO three hidden geometry freedoms v7

This expanded replacement for v6 covers the three geometry freedoms absent from the seven-scalar Dimension input:

- unequal coil spacing;
- individual coil size (the Dimension vector only has one common size);
- individual coil axial position / height (the Dimension vector only has one common height).

Each column shows the physical intervention, the actual SDF-input change, and the completed-checkpoint wafer response. Dimension-UNO remains unchanged because its seven-number input is held fixed.

The figure demonstrates representation-dependent responsiveness, not prediction accuracy. The deformed layouts have no simulation truth.

## Reproduce

```powershell
.\\.venv-torch\\Scripts\\python.exe experiments\\conference\\scripts\\plot_icp_uno_three_geometry_freedoms_v7.py
```
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    v3._style()
    data = _prepare(args)
    generated = _plot(out_dir, data, args)
    _write_report(out_dir, data, args, generated)
    print(json.dumps({"out_dir": str(out_dir), "generated": generated}, indent=2))


if __name__ == "__main__":
    main()
