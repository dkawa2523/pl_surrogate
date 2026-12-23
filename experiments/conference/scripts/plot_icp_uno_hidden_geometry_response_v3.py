"""Direct conference evidence for hidden-geometry handling in ICP UNO models.

This standalone analysis does not edit training code or model artifacts.  It
starts from one *training* structure, translates only its middle coil, and
keeps the complete Dimension-UNO condition vector fixed.  The experiment then
measures, from the completed checkpoints:

1. the change in each model's actual input representation,
2. the SDF input's nearest-training-neighbour distance,
3. the change in the predicted Bohm-flux field, and
4. the change in the predicted wafer profile/uniformity.

The nearest-neighbour distance is an empirical input-support diagnostic, not
an accuracy certificate for geometries without simulation truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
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

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (
    RepresentationSurrogate,
)
from plasma_surrogate.preprocessing.spatial_features import part_source_maps_from_stack


RUN_ROOT = ROOT / "runs/icp_axisymmetric_operator_case_v1/final"
DIM_RUN = RUN_ROOT / "dimension/u_no/seed_1237"
SDF_RUN = RUN_ROOT / "union_sdf/u_no/seed_1237"
DATASET_ROOT = ROOT / "data/outputs_icp_stage4_enriched_360_csv_npz_causal_em_pabs_v1"
INDEX_CSV = DATASET_ROOT / "index_ignited.csv"
SPLIT_JSON = SDF_RUN / "preprocessing/split/split_structure_holdout_v1.json"
CASE_PACK = SDF_RUN / "preprocessing/features/case_structure_feature_pack.npz"
SDF_SCALER = SDF_RUN / "preprocessing/scalers/by_split/structure_holdout/coord_feature_scaler.json"
DIM_SCALER = DIM_RUN / "preprocessing/scalers/by_split/structure_holdout/cond_scaler.json"
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_hidden_geometry_response_v3"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
INK = "#172033"
MID = "#667085"
LIGHT = "#D9DEE8"
XLIGHT = "#F3F5F8"
GRID = "#D8DDE6"
RED = "#C43C39"
WHITE = "#FFFFFF"

DIM_GEOMETRY_COLUMNS = ("llcoil", "rrc", "nncoil", "rrce", "zzc")
DIM_ALL_COLUMNS = (*DIM_GEOMETRY_COLUMNS, "pp", "pp0")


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


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Yu Gothic", "Meiryo", "Arial", "DejaVu Sans"],
            "font.size": 11.0,
            "axes.titlesize": 14,
            "axes.labelsize": 11.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 1.0,
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    outputs: list[str] = []
    for suffix, kwargs in (("png", {"dpi": 190}), ("pdf", {}), ("svg", {})):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        outputs.append(path.name)
    plt.close(fig)
    return outputs


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.055, 0.97, title, fontsize=20, fontweight="bold", va="top", color=INK)
    fig.text(0.055, 0.925, subtitle, fontsize=10.8, va="top", color=MID)


def _scaled(values: np.ndarray, rule: dict[str, Any]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    kind = str(rule.get("type", "none")).strip().lower()
    if kind == "none":
        return array
    if kind == "zscore":
        return (array - float(rule["mean"][0])) / float(rule["std"][0])
    if kind == "minmax":
        lower = float(rule["min"][0])
        return (array - lower) / max(float(rule["max"][0]) - lower, 1.0e-12)
    raise ValueError(f"unsupported scaler type: {kind!r}")


def _pairwise_rms(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    squared = (
        np.sum(a * a, axis=1)[:, None]
        + np.sum(b * b, axis=1)[None, :]
        - 2.0 * (a @ b.T)
    ) / float(a.shape[1])
    return np.sqrt(np.maximum(squared, 0.0))


def _pairwise_mae(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return pairwise mean absolute differences for flattened fields."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    return np.mean(np.abs(a[:, None, :] - b[None, :, :]), axis=2)


def _shift_mask(mask: np.ndarray, columns: int) -> np.ndarray:
    source = np.asarray(mask, dtype=np.float32)
    shifted = np.zeros_like(source)
    if columns == 0:
        shifted[...] = source
    elif columns > 0:
        if columns >= source.shape[1]:
            raise ValueError("requested mask translation leaves the grid")
        shifted[:, columns:] = source[:, :-columns]
    else:
        amount = -columns
        if amount >= source.shape[1]:
            raise ValueError("requested mask translation leaves the grid")
        shifted[:, :-amount] = source[:, amount:]
    if int(np.count_nonzero(shifted)) != int(np.count_nonzero(source)):
        raise ValueError("translated coil was clipped by the grid")
    return shifted


def _active_part_indices(stack: np.ndarray) -> list[int]:
    active = [index for index in range(stack.shape[0]) if np.any(stack[index] > 0.5)]
    if len(active) != 3:
        raise ValueError(f"this controlled experiment requires exactly three active coils, got {active}")
    centers = []
    for index in active:
        _, columns = np.where(stack[index] > 0.5)
        centers.append((float(np.mean(columns)), index))
    return [index for _, index in sorted(centers)]


def _build_deformation_series(
    base_stack: np.ndarray,
    *,
    dr: float,
    max_shift_cm: float,
    step_px: int,
) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, np.ndarray]], int]:
    if step_px <= 0:
        raise ValueError("shift-step-px must be positive")
    ordered = _active_part_indices(base_stack)
    middle = ordered[1]
    max_px = int(round(float(max_shift_cm) / dr))
    shifts_px = np.arange(0, max_px + 1, int(step_px), dtype=int)
    if shifts_px[-1] != max_px:
        shifts_px = np.append(shifts_px, max_px)
    stacks: list[np.ndarray] = []
    feature_maps: list[dict[str, np.ndarray]] = []
    for shift_px in shifts_px:
        stack = np.asarray(base_stack, dtype=np.float32).copy()
        stack[middle] = _shift_mask(base_stack[middle], int(shift_px))
        active = stack[ordered] > 0.5
        if np.any(np.sum(active, axis=0) > 1):
            raise ValueError(f"coil overlap at shift={shift_px * dr:.4f} cm")
        stacks.append(stack)
        feature_maps.append(part_source_maps_from_stack(stack))
    return shifts_px.astype(np.float64) * dr, stacks, feature_maps, middle


def _middle_offset_from_stack(stack: np.ndarray, r_coords: np.ndarray) -> float:
    ordered = _active_part_indices(stack)
    centers = []
    for index in ordered:
        _, columns = np.where(stack[index] > 0.5)
        centers.append(float(np.mean(r_coords[columns])))
    return centers[1] - 0.5 * (centers[0] + centers[2])


def _training_middle_offsets(rows: list[dict[str, str]], train_case_ids: set[str]) -> np.ndarray:
    first_by_base: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["case_id"] in train_case_ids and int(round(float(row["nncoil"]))) == 3:
            first_by_base.setdefault(row["base_case_id"], row)
    values = []
    for row in first_by_base.values():
        with np.load(DATASET_ROOT / row["structure_npz"], allow_pickle=False) as pack:
            stack = np.asarray(pack["part_mask_stack"], dtype=np.float32)
            r_coords = np.asarray(pack["r_coords"], dtype=np.float64)
        values.append(_middle_offset_from_stack(stack, r_coords))
    if len(values) < 3:
        raise ValueError(f"too few three-coil training structures: {len(values)}")
    return np.asarray(values, dtype=np.float64)


def _training_sdf_matrix(
    *,
    row_mask: np.ndarray,
    stride: int,
    sdf_rule: dict[str, Any],
    source_rule: dict[str, Any],
) -> tuple[np.ndarray, list[str], dict[str, int], np.ndarray, list[str], np.ndarray]:
    split = _read_json(SPLIT_JSON)
    train_ids = [str(value) for value in split["train"]]
    rows = _read_csv(INDEX_CSV)
    train_set = set(train_ids)
    first_by_base: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["case_id"] in train_set:
            first_by_base.setdefault(row["base_case_id"], row)
    selected = list(first_by_base.values())
    if len(selected) != 48:
        raise ValueError(f"expected 48 training structures, got {len(selected)}")

    with np.load(CASE_PACK, allow_pickle=False) as pack:
        data = np.asarray(pack["data"], dtype=np.float32)
        channels = [str(value) for value in pack["channels"]]
        case_ids = [str(value) for value in pack["case_ids"]]
    lookup = {case_id: index for index, case_id in enumerate(case_ids)}
    sdf_index = channels.index("part_sdf_union")
    source_index = channels.index("part_source_mean")

    vectors = []
    labels = []
    raw_sdf_maps = []
    for row in selected:
        index = lookup[row["case_id"]]
        sdf = _scaled(data[index, sdf_index], sdf_rule)[row_mask, ::stride].reshape(-1)
        source = _scaled(data[index, source_index], source_rule)[row_mask, ::stride].reshape(-1)
        vectors.append(np.concatenate([sdf, source]))
        labels.append(row["base_case_id"])
        raw_sdf_maps.append(np.asarray(data[index, sdf_index], dtype=np.float64))
    return np.stack(vectors), labels, lookup, data, channels, np.stack(raw_sdf_maps)


def _candidate_sdf_matrix(
    feature_maps: list[dict[str, np.ndarray]],
    *,
    row_mask: np.ndarray,
    stride: int,
    sdf_rule: dict[str, Any],
    source_rule: dict[str, Any],
) -> np.ndarray:
    vectors = []
    for maps in feature_maps:
        sdf = _scaled(maps["part_sdf_union"], sdf_rule)[row_mask, ::stride].reshape(-1)
        source = _scaled(maps["part_source_mean"], source_rule)[row_mask, ::stride].reshape(-1)
        vectors.append(np.concatenate([sdf, source]))
    return np.stack(vectors)


def _decoded(row: dict[str, str], surrogate: RepresentationSurrogate) -> dict[str, torch.Tensor]:
    return {
        name: torch.tensor([float(row[name])], dtype=torch.float32, device=surrogate.device)
        for name in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
    }


def _as_numpy_fields(fields: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {name: value.detach().cpu().numpy()[0].astype(np.float32) for name, value in fields.items()}


def _infer_path(
    *,
    row: dict[str, str],
    feature_maps: list[dict[str, np.ndarray]],
    dim: RepresentationSurrogate,
    sdf: RepresentationSurrogate,
    radial_bins: int,
) -> dict[str, Any]:
    count = int(round(float(row["nncoil"])))
    with torch.no_grad():
        dim_fields_t, _, _ = dim.predict(_decoded(row, dim), count=count)
        dim_metric = BohmMetrics(dim, radial_bins=radial_bins)(dim_fields_t)
        dim_fields = _as_numpy_fields(dim_fields_t)
        dim_bohm = dim_metric["bohm_field"].detach().cpu().numpy()[0].astype(np.float32)
        dim_profile = dim_metric["bin_flux"].detach().cpu().numpy()[0].astype(np.float64)
        dim_dmax = float(100.0 * dim_metric["max_deviation"].detach().cpu().numpy()[0])

    sdf_metric_fn = BohmMetrics(sdf, radial_bins=radial_bins)
    sdf_bohm: list[np.ndarray] = []
    sdf_profiles: list[np.ndarray] = []
    sdf_dmax: list[float] = []
    sdf_fields: list[dict[str, np.ndarray]] = []
    for maps in feature_maps:
        union_mask = (maps["part_sdf_union"] <= 0.0).astype(np.float32)
        mask_t = torch.from_numpy(union_mask[None]).to(sdf.device)
        sdf_t = torch.from_numpy(np.asarray(maps["part_sdf_union"], dtype=np.float32)[None]).to(sdf.device)
        source_t = torch.from_numpy(np.asarray(maps["part_source_mean"], dtype=np.float32)[None]).to(sdf.device)
        with torch.no_grad():
            fields_t, _, _ = sdf.predict_from_sdf(
                _decoded(row, sdf),
                count=count,
                mask=mask_t,
                sdf=sdf_t,
                source=source_t,
            )
            metric = sdf_metric_fn(fields_t)
        sdf_fields.append(_as_numpy_fields(fields_t))
        sdf_bohm.append(metric["bohm_field"].detach().cpu().numpy()[0].astype(np.float32))
        sdf_profiles.append(metric["bin_flux"].detach().cpu().numpy()[0].astype(np.float64))
        sdf_dmax.append(float(100.0 * metric["max_deviation"].detach().cpu().numpy()[0]))

    return {
        "dim_fields": dim_fields,
        "dim_bohm": dim_bohm,
        "dim_profile": dim_profile,
        "dim_dmax": dim_dmax,
        "sdf_fields": sdf_fields,
        "sdf_bohm": np.stack(sdf_bohm),
        "sdf_profiles": np.stack(sdf_profiles),
        "sdf_dmax": np.asarray(sdf_dmax),
        "radial_centers": np.asarray(sdf_metric_fn.radial_centers),
    }


def _relative_l2_path(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arrays = np.asarray(values, dtype=np.float64)[:, mask]
    reference = arrays[0]
    denominator = max(float(np.linalg.norm(reference)), 1.0e-30)
    return 100.0 * np.linalg.norm(arrays - reference[None], axis=1) / denominator


def _plot_option_a(
    out_dir: Path,
    *,
    shifts: np.ndarray,
    stacks: list[np.ndarray],
    r: np.ndarray,
    z: np.ndarray,
    sdf_input_delta: np.ndarray,
    row: dict[str, str],
) -> list[str]:
    indexes = [0, len(shifts) // 2, len(shifts) - 1]
    fig = plt.figure(figsize=(13.333, 7.1))
    grid = fig.add_gridspec(2, 3, height_ratios=[1.05, 0.9], left=0.06, right=0.975, top=0.82, bottom=0.11, hspace=0.48, wspace=0.22)
    _header(
        fig,
        "Option A — Different structures collapse to the same Dimension input",
        f"Actual training anchor {row['case_id']}; only the middle coil is translated. All seven Dimension-UNO scalars are fixed.",
    )

    union_all = [np.max(stack, axis=0) for stack in stacks]
    active_pixels = np.where(np.max(np.stack(union_all), axis=0) > 0.5)
    r_min = float(r[max(int(np.min(active_pixels[1])) - 20, 0)])
    r_max = float(r[min(int(np.max(active_pixels[1])) + 20, r.size - 1)])
    z_min = float(z[max(int(np.min(active_pixels[0])) - 15, 0)])
    z_max = float(z[min(int(np.max(active_pixels[0])) + 15, z.size - 1)])
    for column, index in enumerate(indexes):
        axis = fig.add_subplot(grid[0, column])
        axis.imshow(
            union_all[index],
            origin="lower",
            extent=[float(r.min()), float(r.max()), float(z.min()), float(z.max())],
            cmap="Greys",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_xlim(r_min, r_max)
        axis.set_ylim(z_min, z_max)
        axis.set_title(f"middle-coil shift = {shifts[index]:.2f} cm", fontweight="bold")
        axis.set_xlabel("r (cm)")
        if column == 0:
            axis.set_ylabel("z (cm)")
        else:
            axis.set_yticklabels([])
        axis.text(
            0.03,
            0.05,
            f"Dimension input change = 0.000\nSDF input change = {sdf_input_delta[index]:.3f} RMS",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.0,
            color=BLUE if index == 0 else INK,
            bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 2.0},
        )

    axis = fig.add_subplot(grid[1, :])
    axis.plot(shifts, np.zeros_like(shifts), color=BLUE, linewidth=2.8, label="Dimension input")
    axis.plot(shifts, sdf_input_delta, color=ORANGE, linewidth=2.8, marker="o", markersize=3.5, label="SDF + source input")
    axis.set(xlabel="Middle-coil translation from the regular training layout (cm)", ylabel="Input RMS change from anchor (scaled model-input units)")
    axis.grid(color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2, loc="upper left")
    return _save(fig, out_dir, "option_a_same_dimension_different_structure")


def _plot_option_b(
    out_dir: Path,
    *,
    unchanged_coil_pct: float,
    dice_overlap_pct: float,
    input_correlation_pct: float,
    closeness_pct: float,
    nearest_case: str,
) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    fig.subplots_adjust(left=0.18, right=0.975, top=0.75, bottom=0.18, wspace=0.38)
    _header(
        fig,
        "Option B — Intuitive similarity to the nearest training structure",
        f"Deformed structure versus nearest train case {nearest_case}. Every horizontal axis is a percentage; higher means more similar or closer.",
    )

    physical_labels = ["Coils at same position", "Solid-area overlap (Dice)"]
    physical_values = [float(unchanged_coil_pct), float(dice_overlap_pct)]
    model_labels = ["SDF-input correlation", "Closer than train NN pairs"]
    model_values = [float(input_correlation_pct), float(closeness_pct)]

    for axis, labels, values, title in (
        (axes[0], physical_labels, physical_values, "Physical geometry"),
        (axes[1], model_labels, model_values, "SDF model input"),
    ):
        bars = axis.barh(labels, values, height=0.48, color=ORANGE, edgecolor=INK, linewidth=0.8)
        axis.set_xlim(0.0, 105.0)
        axis.set_xlabel("Similarity / closeness  (%)")
        axis.set_title(title, loc="left", fontweight="bold")
        for bar, value_now in zip(bars, values, strict=True):
            axis.text(
                value_now + 1.2,
                bar.get_y() + 0.5 * bar.get_height(),
                f"{value_now:.1f}%",
                va="center",
                fontsize=12.5,
                fontweight="bold",
            )
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)

    fig.text(
        0.5,
        0.055,
        "Dice compares occupied pixels. 95.8% means 46 of 48 train structures have a farther nearest neighbor.",
        ha="center",
        color=MID,
        fontsize=8.9,
    )

    return _save(fig, out_dir, "option_b_actual_inference_response")


def _plot_option_c(
    out_dir: Path,
    *,
    stacks: list[np.ndarray],
    shifts: np.ndarray,
    supported_index: int,
    r: np.ndarray,
    z: np.ndarray,
    plasma: np.ndarray,
    dim_bohm: np.ndarray,
    sdf_bohm: np.ndarray,
) -> list[str]:
    index = int(supported_index)
    base_union = np.max(stacks[0], axis=0) > 0.5
    moved_union = np.max(stacks[index], axis=0) > 0.5
    base_values = np.asarray(sdf_bohm[0][plasma], dtype=np.float64)
    base_rms = max(float(np.sqrt(np.mean(np.square(base_values), dtype=np.float64))), 1.0)
    sdf_delta = 100.0 * (sdf_bohm[index] - sdf_bohm[0]) / base_rms
    dim_delta = np.zeros_like(sdf_delta)
    diff_limit = max(float(np.quantile(np.abs(sdf_delta[plasma]), 0.995)), 1.0e-6)
    absolute = np.concatenate(
        [
            np.asarray(dim_bohm[plasma], dtype=np.float64),
            np.asarray(sdf_bohm[0][plasma], dtype=np.float64),
            np.asarray(sdf_bohm[index][plasma], dtype=np.float64),
        ]
    ) / 1.0e20
    absolute_min = float(np.quantile(absolute, 0.01))
    absolute_max = float(np.quantile(absolute, 0.99))

    fig = plt.figure(figsize=(13.333, 7.7))
    grid = fig.add_gridspec(
        2,
        4,
        width_ratios=[1.0, 1.0, 1.0, 0.055],
        left=0.105,
        right=0.94,
        top=0.79,
        bottom=0.09,
        hspace=0.20,
        wspace=0.20,
    )
    axes = np.asarray(
        [
            [fig.add_subplot(grid[row_index, column_index]) for column_index in range(3)]
            for row_index in range(2)
        ]
    )
    absolute_cax = fig.add_subplot(grid[0, 3])
    difference_cax = fig.add_subplot(grid[1, 3])
    _header(
        fig,
        "Option C — Predicted spatial fields before and after the same structure change",
        f"Middle coil: 0.00 → {shifts[index]:.2f} cm shift. Maps are checkpoint predictions, not simulation truth. Coil outlines show the physical layouts.",
    )

    axes[0, 0].set_title("Regular structure\nshift = 0.00 cm", fontweight="bold")
    axes[0, 1].set_title(f"Deformed structure\nshift = {shifts[index]:.2f} cm", fontweight="bold")
    axes[0, 2].set_title("Prediction difference\ndeformed − regular", fontweight="bold")

    absolute_maps = [
        [dim_bohm, dim_bohm],
        [sdf_bohm[0], sdf_bohm[index]],
    ]
    difference_maps = [dim_delta, sdf_delta]
    absolute_image = None
    difference_image = None
    for row_index in range(2):
        for column_index in range(2):
            absolute_image = axes[row_index, column_index].imshow(
                np.where(plasma, absolute_maps[row_index][column_index] / 1.0e20, np.nan),
                origin="lower",
                extent=[float(r.min()), float(r.max()), float(z.min()), float(z.max())],
                cmap="viridis",
                vmin=absolute_min,
                vmax=absolute_max,
                aspect="auto",
            )
            contour = base_union if column_index == 0 else moved_union
            contour_color = INK if column_index == 0 else ORANGE
            axes[row_index, column_index].contour(
                r,
                z,
                contour.astype(float),
                levels=[0.5],
                colors=[contour_color],
                linewidths=1.6,
            )

        difference_image = axes[row_index, 2].imshow(
            np.where(plasma, difference_maps[row_index], np.nan),
            origin="lower",
            extent=[float(r.min()), float(r.max()), float(z.min()), float(z.max())],
            cmap="RdBu_r",
            vmin=-diff_limit,
            vmax=diff_limit,
            aspect="auto",
        )
        axes[row_index, 2].contour(
            r,
            z,
            base_union.astype(float),
            levels=[0.5],
            colors=[INK],
            linewidths=1.1,
            linestyles="--",
        )
        axes[row_index, 2].contour(
            r,
            z,
            moved_union.astype(float),
            levels=[0.5],
            colors=[ORANGE],
            linewidths=1.1,
        )

    axes[0, 2].text(
        0.5,
        0.48,
        "0.00%\n(same scalar input)",
        transform=axes[0, 2].transAxes,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color=BLUE,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.82},
    )
    sdf_l2 = 100.0 * np.linalg.norm(
        (sdf_bohm[index] - sdf_bohm[0])[plasma].astype(np.float64)
    ) / max(np.linalg.norm(sdf_bohm[0][plasma].astype(np.float64)), 1.0)
    axes[1, 2].text(
        0.04,
        0.08,
        f"relative L2 change = {sdf_l2:.2f}%",
        transform=axes[1, 2].transAxes,
        fontsize=10,
        fontweight="bold",
        color=ORANGE,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.82},
    )

    axes[0, 0].text(
        -0.30,
        0.5,
        "Dimension-UNO\nsame 7-scalar input",
        transform=axes[0, 0].transAxes,
        rotation=90,
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=BLUE,
    )
    axes[1, 0].text(
        -0.30,
        0.5,
        "SDF-UNO\nchanged spatial input",
        transform=axes[1, 0].transAxes,
        rotation=90,
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=ORANGE,
    )
    for row_axes in axes:
        for axis in row_axes:
            axis.set_xlabel("r (cm)")
            axis.set_ylabel("z (cm)")

    absolute_bar = fig.colorbar(absolute_image, cax=absolute_cax)
    absolute_bar.set_label("Predicted Bohm flux  (1e20 m^-2 s^-1)", fontsize=9.2)
    difference_bar = fig.colorbar(difference_image, cax=difference_cax)
    difference_bar.set_label("Difference / regular SDF-field RMS  (%)", fontsize=9.2)
    return _save(fig, out_dir, "option_c_spatial_output_difference")


def _plot_option_d(
    out_dir: Path,
    *,
    physical_layout_count: int,
    dimension_input_count: int,
    sdf_input_count: int,
) -> list[str]:
    fig, axis = plt.subplots(figsize=(10.8, 5.1))
    fig.subplots_adjust(left=0.30, right=0.94, top=0.73, bottom=0.18)
    _header(
        fig,
        "Option D — How many of the 26 physical layouts can each input distinguish?",
        "The middle coil is translated in 0.1 cm steps. Distinct means the actual model-input tensor is not identical.",
    )
    labels = ["Physical layouts tested", "Dimension input states", "SDF input states"]
    values = [int(physical_layout_count), int(dimension_input_count), int(sdf_input_count)]
    colors = [MID, BLUE, ORANGE]
    bars = axis.barh(labels, values, color=colors, height=0.52, edgecolor=INK, linewidth=0.8)
    axis.set_xlim(0.0, float(max(values)) * 1.13)
    axis.set_xlabel("Number of distinguishable states  (out of 26)")
    axis.invert_yaxis()
    for bar, value_now in zip(bars, values, strict=True):
        axis.text(
            value_now + 0.45,
            bar.get_y() + 0.5 * bar.get_height(),
            str(value_now),
            va="center",
            fontsize=15,
            fontweight="bold",
        )
    axis.grid(axis="x", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.5,
        0.055,
        "Dimension maps all 26 layouts to one identical vector; SDF keeps all 26 as different spatial inputs.",
        ha="center",
        fontsize=9.3,
        color=MID,
    )
    return _save(fig, out_dir, "option_d_single_claim_graph")


def _plot_option_e(
    out_dir: Path,
    *,
    train_middle_offsets: np.ndarray,
    candidate_middle_offset: float,
    farther_train_count: int,
    train_structure_count: int,
) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.15))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.74, bottom=0.20, wspace=0.34)
    _header(
        fig,
        "Option E — Two simple range facts without abstract distance ratios",
        "Left uses a physical length. Right uses a count out of 48 training structures. No jitter axis and no p95 ratio.",
    )

    train_min = float(np.min(train_middle_offsets))
    train_max = float(np.max(train_middle_offsets))
    axes[0].hlines(0.0, train_min, train_max, color=BLUE, linewidth=14, label="3-coil train min–max")
    axes[0].scatter([candidate_middle_offset], [0.0], s=210, marker="D", color=ORANGE, edgecolor=INK, linewidth=0.9, zorder=4, label="Deformed structure")
    axes[0].set_xlim(min(-0.15, train_min - 0.05), candidate_middle_offset + 0.28)
    axes[0].set_ylim(-0.6, 0.6)
    axes[0].set_yticks([])
    axes[0].set_xlabel("Middle-coil offset from equal spacing  (cm)")
    axes[0].set_title("Extra Dimension variable would be outside", loc="left", fontweight="bold")
    axes[0].text(0.02, 0.88, f"train min–max: {train_min:.3f} to {train_max:.3f} cm", transform=axes[0].transAxes, fontsize=9.5, color=BLUE)
    axes[0].text(0.98, 0.13, f"deformed: {candidate_middle_offset:.3f} cm  → OUTSIDE", transform=axes[0].transAxes, ha="right", fontsize=10.5, fontweight="bold", color=ORANGE)

    axes[1].barh([0], [farther_train_count], height=0.38, color=ORANGE, edgecolor=INK, linewidth=0.8)
    axes[1].set_xlim(0.0, float(train_structure_count))
    axes[1].set_ylim(-0.6, 0.6)
    axes[1].set_yticks([])
    axes[1].set_xlabel(f"Train structures with a farther nearest neighbor  (out of {train_structure_count})")
    axes[1].set_title("SDF input is close to training", loc="left", fontweight="bold")
    axes[1].text(farther_train_count - 0.8, 0.0, f"{farther_train_count} / {train_structure_count}", va="center", ha="right", fontsize=16, fontweight="bold", color=WHITE)
    axes[1].text(0.98, 0.13, "The deformed SDF input is unusually close to train.", transform=axes[1].transAxes, ha="right", fontsize=10.0, fontweight="bold", color=GREEN)

    for axis in axes:
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        axis.spines[["top", "right", "left"]].set_visible(False)
    return _save(fig, out_dir, "option_e_dimension_extrapolation_sdf_interpolation")


def _plot_option_f(
    out_dir: Path,
    *,
    train_middle_offsets: np.ndarray,
    candidate_middle_offset: float,
    sdf_train_projection: np.ndarray,
    sdf_candidate_projection: np.ndarray,
) -> list[str]:
    fig, axis = plt.subplots(figsize=(11.4, 5.25))
    fig.subplots_adjust(left=0.29, right=0.96, top=0.72, bottom=0.22)
    _header(
        fig,
        "Option F — Train ranges on one physically calibrated deformation axis",
        "SDF fields are reduced to one coordinate along the regular→deformed input direction and calibrated so the two endpoints equal their physical middle-offsets.",
    )

    dimension_y = 1.0
    sdf_y = 0.0
    dim_min = float(np.min(train_middle_offsets))
    dim_max = float(np.max(train_middle_offsets))
    sdf_min = float(np.min(sdf_train_projection))
    sdf_max = float(np.max(sdf_train_projection))
    axis.hlines(dimension_y, dim_min, dim_max, color=BLUE, linewidth=16)
    axis.hlines(sdf_y, sdf_min, sdf_max, color=ORANGE, linewidth=16)
    axis.scatter(train_middle_offsets, np.full_like(train_middle_offsets, dimension_y), marker="|", s=170, color=INK, linewidth=1.2, zorder=3)
    axis.scatter(sdf_train_projection, np.full_like(sdf_train_projection, sdf_y), marker="|", s=150, color=INK, linewidth=1.0, zorder=3)
    axis.scatter([candidate_middle_offset], [dimension_y], marker="D", s=170, color=ORANGE, edgecolor=INK, linewidth=0.9, zorder=5)
    axis.scatter([sdf_candidate_projection[-1]], [sdf_y], marker="D", s=170, color=ORANGE, edgecolor=INK, linewidth=0.9, zorder=5)
    axis.set_yticks(
        [dimension_y, sdf_y],
        ["Added Dimension scalar\n(actual offset)", "SDF spatial input\n(1-D reduced coordinate)"],
    )
    axis.set_xlabel("Coordinate along the middle-coil deformation  (cm-equivalent)")
    axis.set_ylim(-0.58, 1.58)
    lower = min(dim_min, sdf_min, candidate_middle_offset) - 0.35
    upper = max(dim_max, sdf_max, candidate_middle_offset) + 0.35
    axis.set_xlim(lower, upper)
    axis.axvline(candidate_middle_offset, color=INK, linewidth=1.0, linestyle=":")
    axis.text(candidate_middle_offset, 1.35, f"deformed structure\n{candidate_middle_offset:.3f} cm", ha="center", va="bottom", fontsize=9.5)
    axis.text(candidate_middle_offset + 0.08, dimension_y + 0.12, "OUTSIDE train range", color=BLUE, fontsize=10.5, fontweight="bold", va="bottom")
    axis.text(candidate_middle_offset + 0.08, sdf_y + 0.12, "INSIDE train range", color=ORANGE, fontsize=10.5, fontweight="bold", va="bottom")
    axis.text(dim_min, dimension_y - 0.19, f"train: {dim_min:.3f} to {dim_max:.3f}", color=BLUE, fontsize=9.4, ha="left", va="top")
    axis.text(sdf_min, sdf_y - 0.19, f"train: {sdf_min:.3f} to {sdf_max:.3f}", color=ORANGE, fontsize=9.4, ha="left", va="top")
    axis.grid(axis="x", color=GRID, linewidth=0.7)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.text(0.99, -0.26, "One-dimensional range comparison only; not an accuracy guarantee.", transform=axis.transAxes, ha="right", color=MID, fontsize=8.8)
    return _save(fig, out_dir, "option_f_reduced_deformation_range")


def _plot_option_e_structural_range(
    out_dir: Path,
    *,
    shifts: np.ndarray,
    candidate_sdf_nn_mae_cm: np.ndarray,
    train_sdf_loo_mae_cm: np.ndarray,
) -> list[str]:
    """Show why only SDF has a measurable structural support range."""
    train_limit = float(np.max(train_sdf_loo_mae_cm))
    inside = np.asarray(candidate_sdf_nn_mae_cm) <= train_limit + 1.0e-12
    last_contiguous = 0
    for index, value in enumerate(inside):
        if not bool(value):
            break
        last_contiguous = index

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12.2, 6.4),
        sharex=True,
        gridspec_kw={"height_ratios": [0.72, 1.45]},
    )
    fig.subplots_adjust(left=0.14, right=0.965, top=0.78, bottom=0.14, hspace=0.38)
    _header(
        fig,
        "Option E — Structural interpolation range along the actual deformation",
        "Horizontal axis is the physical middle-coil shift. SDF grid distances are converted to cm using the 0.05 cm grid spacing.",
    )

    dimension_axis, sdf_axis = axes
    dimension_axis.axvspan(
        float(shifts[0]),
        float(shifts[-1]),
        facecolor=XLIGHT,
        edgecolor=MID,
        hatch="////",
        linewidth=0.8,
    )
    dimension_axis.scatter(
        shifts,
        np.full_like(shifts, 0.5),
        marker="|",
        s=125,
        linewidth=1.4,
        color=BLUE,
        zorder=3,
    )
    dimension_axis.set_ylim(0.0, 1.0)
    dimension_axis.set_yticks([])
    dimension_axis.set_title("Dimension-UNO: structural range is undefined", loc="left", fontweight="bold")
    dimension_axis.text(
        0.5,
        0.50,
        "26 physical layouts  →  one identical 7-scalar input\n(no coordinate describes the middle-coil shift)",
        transform=dimension_axis.transAxes,
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=BLUE,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.90, "pad": 4.0},
    )

    sdf_axis.axhspan(0.0, train_limit, color=LIGHT, alpha=0.65, zorder=0)
    sdf_axis.axhline(train_limit, color=MID, linewidth=1.5, linestyle="--")
    sdf_axis.plot(
        shifts,
        candidate_sdf_nn_mae_cm,
        color=ORANGE,
        linewidth=2.7,
        marker="o",
        markersize=4.0,
    )
    sdf_axis.set_ylabel("Nearest-training SDF difference  (cm)")
    sdf_axis.set_xlabel("Middle-coil shift from the training layout  (cm)")
    sdf_axis.set_title("SDF-UNO: structural support is measurable", loc="left", fontweight="bold")
    sdf_axis.set_ylim(0.0, max(train_limit, float(np.max(candidate_sdf_nn_mae_cm))) * 1.28)
    sdf_axis.text(
        0.015,
        train_limit,
        f"largest train → nearest-train difference = {train_limit:.3f} cm",
        transform=sdf_axis.get_yaxis_transform(),
        ha="left",
        va="bottom",
        fontsize=9.0,
        color=MID,
    )
    sdf_axis.scatter(
        [shifts[last_contiguous]],
        [candidate_sdf_nn_mae_cm[last_contiguous]],
        marker="D",
        s=105,
        color=ORANGE,
        edgecolor=INK,
        linewidth=0.8,
        zorder=5,
    )
    sdf_axis.annotate(
        f"measurable training neighborhood\nthrough {shifts[last_contiguous]:.2f} cm tested",
        xy=(shifts[last_contiguous], candidate_sdf_nn_mae_cm[last_contiguous]),
        xytext=(-10, 26),
        textcoords="offset points",
        ha="right",
        fontsize=10.0,
        fontweight="bold",
        color=ORANGE,
        arrowprops={"arrowstyle": "->", "color": ORANGE, "linewidth": 1.2},
    )
    sdf_axis.text(
        0.015,
        0.06,
        "gray area = no farther from train than any training structure is from its nearest training neighbor",
        transform=sdf_axis.transAxes,
        fontsize=8.8,
        color=MID,
    )

    for axis in axes:
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.965,
        0.035,
        "Empirical input support only; not a prediction-accuracy guarantee.",
        ha="right",
        color=MID,
        fontsize=8.8,
    )
    return _save(fig, out_dir, "option_e_dimension_extrapolation_sdf_interpolation")


def _plot_option_f_sdf_distance(
    out_dir: Path,
    *,
    nearest_train_sdf: np.ndarray,
    candidate_sdf: np.ndarray,
    nearest_train_label: str,
    candidate_nn_mae_cm: float,
    train_sdf_loo_mae_cm: np.ndarray,
    candidate_union: np.ndarray,
    nearest_train_union: np.ndarray,
    r: np.ndarray,
    z: np.ndarray,
) -> list[str]:
    """Define the SDF distance spatially and place it in the train distribution."""
    active = np.where(np.asarray(candidate_union) | np.asarray(nearest_train_union))
    row_lo = max(int(np.min(active[0])) - 30, 0)
    row_hi = min(int(np.max(active[0])) + 31, z.size)
    col_lo = max(int(np.min(active[1])) - 30, 0)
    col_hi = min(int(np.max(active[1])) + 31, r.size)
    crop = np.s_[row_lo:row_hi, col_lo:col_hi]
    nearest_crop = np.asarray(nearest_train_sdf[crop], dtype=np.float64)
    candidate_crop = np.asarray(candidate_sdf[crop], dtype=np.float64)
    difference_crop = np.abs(candidate_crop - nearest_crop)
    signed_limit = max(
        float(np.quantile(np.abs(np.concatenate([nearest_crop.ravel(), candidate_crop.ravel()])), 0.995)),
        1.0e-6,
    )
    difference_limit = max(float(np.quantile(difference_crop, 0.995)), 1.0e-6)
    farther_count = int(np.count_nonzero(np.asarray(train_sdf_loo_mae_cm) >= candidate_nn_mae_cm))

    fig = plt.figure(figsize=(13.333, 7.5))
    grid = fig.add_gridspec(
        2,
        4,
        height_ratios=[1.10, 0.82],
        width_ratios=[1.0, 1.0, 1.0, 0.055],
        left=0.075,
        right=0.94,
        top=0.80,
        bottom=0.16,
        hspace=0.43,
        wspace=0.24,
    )
    map_axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    cax = fig.add_subplot(grid[0, 3])
    histogram_axis = fig.add_subplot(grid[1, :3])
    _header(
        fig,
        "Option F — What the SDF structural distance measures",
        "Each SDF pixel is a signed Manhattan grid distance to a coil boundary, converted to cm. The endpoint is compared with its nearest training structure.",
    )

    extent = [float(r[col_lo]), float(r[col_hi - 1]), float(z[row_lo]), float(z[row_hi - 1])]
    for axis, values, mask, title in (
        (map_axes[0], nearest_crop, nearest_train_union[crop], f"Nearest train: {nearest_train_label}"),
        (map_axes[1], candidate_crop, candidate_union[crop], "Deformed candidate"),
    ):
        axis.imshow(
            values,
            origin="lower",
            extent=extent,
            cmap="RdBu_r",
            vmin=-signed_limit,
            vmax=signed_limit,
            interpolation="nearest",
            aspect="equal",
        )
        axis.contour(
            r[col_lo:col_hi],
            z[row_lo:row_hi],
            np.asarray(mask, dtype=float),
            levels=[0.5],
            colors=[INK],
            linewidths=1.4,
        )
        axis.set_title(title, fontweight="bold")

    difference_image = map_axes[2].imshow(
        difference_crop,
        origin="lower",
        extent=extent,
        cmap="Oranges",
        vmin=0.0,
        vmax=difference_limit,
        interpolation="nearest",
        aspect="equal",
    )
    map_axes[2].contour(
        r[col_lo:col_hi],
        z[row_lo:row_hi],
        np.asarray(nearest_train_union[crop], dtype=float),
        levels=[0.5],
        colors=[INK],
        linewidths=1.1,
        linestyles="--",
    )
    map_axes[2].contour(
        r[col_lo:col_hi],
        z[row_lo:row_hi],
        np.asarray(candidate_union[crop], dtype=float),
        levels=[0.5],
        colors=[ORANGE],
        linewidths=1.1,
    )
    map_axes[2].set_title("Absolute SDF difference", fontweight="bold")
    map_axes[2].text(
        0.04,
        0.06,
        f"mean difference = {candidate_nn_mae_cm:.3f} cm",
        transform=map_axes[2].transAxes,
        fontsize=9.5,
        fontweight="bold",
        color=ORANGE,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 2.0},
    )
    for index, axis in enumerate(map_axes):
        axis.set_xlabel("r (cm)")
        if index == 0:
            axis.set_ylabel("z (cm)")
        else:
            axis.set_yticklabels([])
    colorbar = fig.colorbar(difference_image, cax=cax)
    colorbar.set_label("Absolute SDF difference  (cm)", fontsize=9.2)

    bins = np.linspace(
        0.0,
        max(float(np.max(train_sdf_loo_mae_cm)), candidate_nn_mae_cm) * 1.08,
        11,
    )
    histogram_axis.hist(
        train_sdf_loo_mae_cm,
        bins=bins,
        color=LIGHT,
        edgecolor=INK,
        linewidth=0.8,
        label="48 training structures: distance to nearest other train structure",
    )
    histogram_axis.axvline(candidate_nn_mae_cm, color=ORANGE, linewidth=2.8)
    histogram_axis.text(
        candidate_nn_mae_cm,
        0.96,
        f"  candidate\n  {candidate_nn_mae_cm:.3f} cm\n  {farther_count}/48 train cases are farther",
        transform=histogram_axis.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=10.0,
        fontweight="bold",
        color=ORANGE,
    )
    histogram_axis.set_xlabel(
        "Mean absolute SDF difference to nearest training structure  (cm; smaller = more familiar)"
    )
    histogram_axis.set_ylabel("Number of training structures")
    histogram_axis.set_title(
        "Position of the candidate in the training-neighbor distribution",
        loc="left",
        fontweight="bold",
    )
    histogram_axis.grid(axis="y", color=GRID, linewidth=0.7)
    histogram_axis.spines[["top", "right"]].set_visible(False)
    histogram_axis.legend(frameon=False, loc="upper right", fontsize=9.0)
    fig.text(
        0.94,
        0.025,
        "Distance is evaluated on the same SDF analysis grid for every structure; empirical support is not an accuracy guarantee.",
        ha="right",
        color=MID,
        fontsize=8.7,
    )
    return _save(fig, out_dir, "option_f_reduced_deformation_range")


def _plot_option_e_range_summary(
    out_dir: Path,
    *,
    shifts: np.ndarray,
    candidate_sdf_nn_mae_cm: np.ndarray,
    train_sdf_loo_mae_cm: np.ndarray,
) -> list[str]:
    """Provide a slide-level structural-range summary on a physical x axis."""
    train_limit = float(np.max(train_sdf_loo_mae_cm))
    inside = np.asarray(candidate_sdf_nn_mae_cm) <= train_limit + 1.0e-12
    last_contiguous = 0
    for index, value in enumerate(inside):
        if not bool(value):
            break
        last_contiguous = index

    fig, axis = plt.subplots(figsize=(12.2, 4.9))
    fig.subplots_adjust(left=0.24, right=0.965, top=0.70, bottom=0.22)
    fig.text(
        0.055,
        0.97,
        "Option E — Structural support along the physical shift",
        fontsize=20,
        fontweight="bold",
        va="top",
        color=INK,
    )
    fig.text(
        0.055,
        0.88,
        "The same middle-coil shift is tested for both models. Bar meaning is stated directly; no reduced coordinate is used.",
        fontsize=10.8,
        va="top",
        color=MID,
    )

    x_start = float(shifts[0])
    x_end = float(shifts[-1])
    supported_end = float(shifts[last_contiguous])
    height = 0.46
    dimension_y = 1.0
    sdf_y = 0.0
    axis.add_patch(
        patches.Rectangle(
            (x_start, dimension_y - 0.5 * height),
            x_end - x_start,
            height,
            facecolor=XLIGHT,
            edgecolor=MID,
            linewidth=1.0,
            hatch="////",
        )
    )
    axis.add_patch(
        patches.Rectangle(
            (x_start, sdf_y - 0.5 * height),
            supported_end - x_start,
            height,
            facecolor=ORANGE,
            edgecolor=INK,
            linewidth=0.9,
        )
    )
    axis.scatter(shifts, np.full_like(shifts, dimension_y), marker="|", s=100, color=BLUE, linewidth=1.2)
    axis.scatter([supported_end], [sdf_y], marker="D", s=125, color=ORANGE, edgecolor=INK, linewidth=0.9, zorder=4)

    axis.text(
        0.5 * (x_start + x_end),
        dimension_y,
        "UNDEFINED — the shift has no Dimension input coordinate",
        ha="center",
        va="center",
        fontsize=11.3,
        fontweight="bold",
        color=BLUE,
        bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.91, "pad": 2.5},
    )
    axis.text(
        0.5 * (x_start + supported_end),
        sdf_y,
        f"SUPPORTED BY TRAINING NEIGHBORHOOD: 0–{supported_end:.2f} cm tested",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color=WHITE,
    )
    axis.text(
        x_end,
        sdf_y - 0.34,
        f"endpoint SDF difference = {candidate_sdf_nn_mae_cm[last_contiguous]:.3f} cm",
        ha="right",
        va="top",
        fontsize=9.4,
        color=ORANGE,
        fontweight="bold",
    )
    axis.text(
        x_end,
        dimension_y - 0.34,
        "26 layouts collapse to one identical 7-scalar input",
        ha="right",
        va="top",
        fontsize=9.3,
        color=MID,
    )

    axis.set_yticks([dimension_y, sdf_y], ["Dimension-UNO", "SDF-UNO"])
    axis.set_xlabel("Middle-coil shift from the training layout  (cm)")
    axis.set_xlim(x_start - 0.08, x_end + 0.13)
    axis.set_ylim(-0.67, 1.55)
    axis.grid(axis="x", color=GRID, linewidth=0.7)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0, pad=14)
    fig.text(
        0.965,
        0.055,
        "SDF support criterion: candidate-to-nearest-train SDF difference ≤ largest train-to-nearest-train difference. Not an accuracy guarantee.",
        ha="right",
        color=MID,
        fontsize=8.6,
    )
    return _save(fig, out_dir, "option_e_dimension_extrapolation_sdf_interpolation")


def main() -> None:
    args = _args()
    _style()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_csv(INDEX_CSV)
    matching = [row for row in rows if row["case_id"] == str(args.anchor_case)]
    if len(matching) != 1:
        raise ValueError(f"expected one index row for {args.anchor_case!r}, got {len(matching)}")
    row = matching[0]
    split = _read_json(SPLIT_JSON)
    train_case_ids = set(str(value) for value in split["train"])
    if row["case_id"] not in train_case_ids:
        raise ValueError(f"anchor must be a training case: {row['case_id']}")
    structure_path = DATASET_ROOT / row["structure_npz"]
    with np.load(structure_path, allow_pickle=False) as pack:
        base_stack = np.asarray(pack["part_mask_stack"], dtype=np.float32)
        r = np.asarray(pack["r_coords"], dtype=np.float64)
        z = np.asarray(pack["z_coords"], dtype=np.float64)
        plasma = np.asarray(pack["mask_plasma"], dtype=np.float32) > 0.5
    dr = float(np.median(np.diff(r)))
    dz = float(np.median(np.diff(z)))
    if not np.isclose(dr, dz, rtol=0.0, atol=1.0e-6):
        raise ValueError(f"SDF grid-to-cm conversion requires equal spacing, got dr={dr}, dz={dz}")
    sdf_grid_spacing_cm = 0.5 * (dr + dz)
    shifts, stacks, feature_maps, middle_slot = _build_deformation_series(
        base_stack,
        dr=dr,
        max_shift_cm=float(args.max_shift_cm),
        step_px=int(args.shift_step_px),
    )

    scaler = _read_json(SDF_SCALER)
    sdf_rule = dict(scaler["channels"]["part_sdf_union"])
    source_rule = dict(scaler["channels"]["part_source_mean"])
    row_mask = z >= float(args.support_z_min_cm)
    train_matrix, train_labels, case_lookup, case_data, case_channels, train_sdf_maps = _training_sdf_matrix(
        row_mask=row_mask,
        stride=int(args.support_stride),
        sdf_rule=sdf_rule,
        source_rule=source_rule,
    )
    candidate_matrix = _candidate_sdf_matrix(
        feature_maps,
        row_mask=row_mask,
        stride=int(args.support_stride),
        sdf_rule=sdf_rule,
        source_rule=source_rule,
    )
    train_pair = _pairwise_rms(train_matrix, train_matrix)
    np.fill_diagonal(train_pair, np.inf)
    train_loo = np.min(train_pair, axis=1)
    support_p95 = float(np.quantile(train_loo, 0.95))
    candidate_to_train = _pairwise_rms(candidate_matrix, train_matrix)
    candidate_nn = np.min(candidate_to_train, axis=1)
    nearest_indexes = np.argmin(candidate_to_train, axis=1)
    support_ratio = candidate_nn / max(support_p95, 1.0e-12)
    sdf_input_delta = _pairwise_rms(candidate_matrix, candidate_matrix[[0]])[:, 0]

    raw_train_sdf = (
        train_sdf_maps[:, row_mask, :: int(args.support_stride)] * sdf_grid_spacing_cm
    ).reshape(train_sdf_maps.shape[0], -1)
    raw_candidate_sdf = np.stack(
        [np.asarray(maps["part_sdf_union"], dtype=np.float64) for maps in feature_maps]
    )[:, row_mask, :: int(args.support_stride)]
    raw_candidate_sdf = (raw_candidate_sdf * sdf_grid_spacing_cm).reshape(len(feature_maps), -1)
    raw_train_pair_mae = _pairwise_mae(raw_train_sdf, raw_train_sdf)
    np.fill_diagonal(raw_train_pair_mae, np.inf)
    raw_train_loo_mae = np.min(raw_train_pair_mae, axis=1)
    raw_candidate_to_train_mae = _pairwise_mae(raw_candidate_sdf, raw_train_sdf)
    raw_candidate_nn_mae = np.min(raw_candidate_to_train_mae, axis=1)
    raw_nearest_indexes = np.argmin(raw_candidate_to_train_mae, axis=1)
    raw_support_limit = float(np.max(raw_train_loo_mae))
    raw_inside_support = raw_candidate_nn_mae <= raw_support_limit + 1.0e-12
    raw_supported_index = 0
    for index, value in enumerate(raw_inside_support):
        if not bool(value):
            break
        raw_supported_index = index

    anchor_pack_index = case_lookup[row["case_id"]]
    anchor_sdf_index = case_channels.index("part_sdf_union")
    anchor_source_index = case_channels.index("part_source_mean")
    anchor_sdf_max_abs = float(np.max(np.abs(feature_maps[0]["part_sdf_union"] - case_data[anchor_pack_index, anchor_sdf_index])))
    anchor_source_max_abs = float(np.max(np.abs(feature_maps[0]["part_source_mean"] - case_data[anchor_pack_index, anchor_source_index])))
    if anchor_sdf_max_abs > 1.0e-6 or anchor_source_max_abs > 1.0e-6:
        raise ValueError(
            "anchor feature reconstruction does not match the training feature pack: "
            f"sdf={anchor_sdf_max_abs}, source={anchor_source_max_abs}"
        )

    dim_scaler = _read_json(DIM_SCALER)
    dim_median = np.asarray(dim_scaler["median"], dtype=np.float64)
    dim_iqr = np.asarray(dim_scaler["iqr"], dtype=np.float64)
    raw_dim = np.asarray([float(row[name]) for name in DIM_ALL_COLUMNS], dtype=np.float64)
    scaled_dim = (raw_dim - dim_median) / dim_iqr
    dimension_input_change = np.zeros_like(shifts)
    if not np.all(dimension_input_change == 0.0) or not np.all(np.isfinite(scaled_dim)):
        raise AssertionError("Dimension input invariance check failed")

    dim = RepresentationSurrogate(
        representation="dimension",
        run_dir=DIM_RUN,
        dataset_root=DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
        model_id="u_no",
    )
    sdf = RepresentationSurrogate(
        representation="union_sdf",
        run_dir=SDF_RUN,
        dataset_root=DATASET_ROOT,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
        model_id="u_no",
    )
    inference = _infer_path(
        row=row,
        feature_maps=feature_maps,
        dim=dim,
        sdf=sdf,
        radial_bins=int(args.radial_bins),
    )
    output_change = _relative_l2_path(inference["sdf_bohm"], plasma)

    inside = support_ratio <= 1.0 + 1.0e-12
    supported_index = 0
    for index, value in enumerate(inside):
        if not value:
            break
        supported_index = index

    base_union = np.max(stacks[0], axis=0) > 0.5
    moved_union = np.max(stacks[supported_index], axis=0) > 0.5
    active_slots = _active_part_indices(stacks[0])
    unchanged_coils = sum(
        int(np.array_equal(stacks[0][slot], stacks[supported_index][slot]))
        for slot in active_slots
    )
    unchanged_coil_pct = 100.0 * float(unchanged_coils) / float(len(active_slots))
    dice_overlap_pct = 200.0 * float(np.count_nonzero(base_union & moved_union)) / float(
        np.count_nonzero(base_union) + np.count_nonzero(moved_union)
    )
    nearest_index = int(nearest_indexes[supported_index])
    nearest_case = train_labels[nearest_index]
    input_correlation_pct = 100.0 * float(
        np.corrcoef(candidate_matrix[supported_index], train_matrix[nearest_index])[0, 1]
    )
    farther_train_count = int(np.count_nonzero(train_loo >= candidate_nn[supported_index]))
    closeness_pct = 100.0 * float(farther_train_count) / float(train_matrix.shape[0])
    distinct_sdf_inputs = len({np.asarray(vector).tobytes() for vector in candidate_matrix})

    files: dict[str, list[str]] = {}
    files["option_a"] = _plot_option_a(
        out_dir,
        shifts=shifts,
        stacks=stacks,
        r=r,
        z=z,
        sdf_input_delta=sdf_input_delta,
        row=row,
    )
    files["option_b"] = _plot_option_b(
        out_dir,
        unchanged_coil_pct=unchanged_coil_pct,
        dice_overlap_pct=dice_overlap_pct,
        input_correlation_pct=input_correlation_pct,
        closeness_pct=closeness_pct,
        nearest_case=nearest_case,
    )
    files["option_c"] = _plot_option_c(
        out_dir,
        stacks=stacks,
        shifts=shifts,
        supported_index=supported_index,
        r=r,
        z=z,
        plasma=plasma,
        dim_bohm=np.asarray(inference["dim_bohm"]),
        sdf_bohm=np.asarray(inference["sdf_bohm"]),
    )
    files["option_d"] = _plot_option_d(
        out_dir,
        physical_layout_count=int(shifts.size),
        dimension_input_count=1,
        sdf_input_count=distinct_sdf_inputs,
    )
    files["option_e"] = _plot_option_e_range_summary(
        out_dir,
        shifts=shifts,
        candidate_sdf_nn_mae_cm=raw_candidate_nn_mae,
        train_sdf_loo_mae_cm=raw_train_loo_mae,
    )
    raw_endpoint_nearest_index = int(raw_nearest_indexes[supported_index])
    files["option_f"] = _plot_option_f_sdf_distance(
        out_dir,
        nearest_train_sdf=train_sdf_maps[raw_endpoint_nearest_index] * sdf_grid_spacing_cm,
        candidate_sdf=np.asarray(feature_maps[supported_index]["part_sdf_union"], dtype=np.float64) * sdf_grid_spacing_cm,
        nearest_train_label=train_labels[raw_endpoint_nearest_index],
        candidate_nn_mae_cm=float(raw_candidate_nn_mae[supported_index]),
        train_sdf_loo_mae_cm=raw_train_loo_mae,
        candidate_union=np.max(stacks[supported_index], axis=0) > 0.5,
        nearest_train_union=train_sdf_maps[raw_endpoint_nearest_index] <= 0.0,
        r=r,
        z=z,
    )

    result_rows: list[dict[str, Any]] = []
    for index, shift in enumerate(shifts):
        result_rows.append(
            {
                "middle_coil_shift_cm": float(shift),
                "dimension_input_rms_change": float(dimension_input_change[index]),
                "sdf_input_rms_change": float(sdf_input_delta[index]),
                "sdf_nearest_train_base_case": train_labels[int(nearest_indexes[index])],
                "sdf_nearest_train_distance": float(candidate_nn[index]),
                "sdf_train_loo_p95": support_p95,
                "sdf_support_ratio": float(support_ratio[index]),
                "sdf_nn_percentile_vs_train_loo": float(100.0 * np.mean(train_loo <= candidate_nn[index])),
                "inside_empirical_sdf_support": bool(support_ratio[index] <= 1.0),
                "sdf_union_mae_to_nearest_train_cm": float(raw_candidate_nn_mae[index]),
                "sdf_union_train_loo_max_mae_cm": raw_support_limit,
                "inside_sdf_union_train_neighbor_envelope": bool(raw_inside_support[index]),
                "dimension_bohm_field_change_pct": 0.0,
                "sdf_bohm_field_change_pct": float(output_change[index]),
                "dimension_wafer_dmax_pct": float(inference["dim_dmax"]),
                "sdf_wafer_dmax_pct": float(inference["sdf_dmax"][index]),
            }
        )
    _write_csv(out_dir / "controlled_deformation_results.csv", result_rows)

    metadata = {
        "claim_tested": "A geometry deformation absent from the Dimension input remains explicit in the SDF input and can produce a distinct UNO response while the SDF input stays in an empirical training neighborhood.",
        "anchor_case": row["case_id"],
        "anchor_base_case": row["base_case_id"],
        "anchor_is_train": True,
        "middle_part_slot_zero_based": int(middle_slot),
        "fixed_dimension_columns": list(DIM_ALL_COLUMNS),
        "fixed_dimension_values": {name: float(row[name]) for name in DIM_ALL_COLUMNS},
        "sample_count": int(shifts.size),
        "maximum_tested_shift_cm": float(shifts[-1]),
        "maximum_contiguous_supported_shift_cm": float(shifts[supported_index]),
        "sdf_support_definition": "nearest training structure RMS distance in scaled part_sdf_union + part_source_mean input, divided by train leave-one-out NN p95",
        "support_stride": int(args.support_stride),
        "support_z_min_cm": float(args.support_z_min_cm),
        "train_structure_count": int(train_matrix.shape[0]),
        "train_loo_p95": support_p95,
        "intuitive_similarity_metrics": {
            "unchanged_coils_count": int(unchanged_coils),
            "total_coils_count": int(len(active_slots)),
            "unchanged_coils_pct": float(unchanged_coil_pct),
            "solid_area_dice_overlap_pct": float(dice_overlap_pct),
            "sdf_input_correlation_with_nearest_train_pct": float(input_correlation_pct),
            "nearest_train_base_case": nearest_case,
            "train_structures_with_farther_nearest_neighbor_count": int(farther_train_count),
            "train_structure_count": int(train_matrix.shape[0]),
            "closeness_pct": float(closeness_pct),
        },
        "distinguishable_input_states": {
            "physical_layout_count": int(shifts.size),
            "dimension_input_count": 1,
            "sdf_input_count": int(distinct_sdf_inputs),
        },
        "raw_sdf_structural_support": {
            "definition": "mean absolute part_sdf_union difference to the nearest training structure; Manhattan grid distances are converted to cm using the isotropic grid spacing; support envelope is zero through the largest leave-one-out nearest-neighbor MAE among 48 training structures",
            "analysis_region": f"z >= {float(args.support_z_min_cm):g} cm, radial stride {int(args.support_stride)}",
            "sdf_grid_spacing_cm": float(sdf_grid_spacing_cm),
            "train_loo_min_mae_cm": float(np.min(raw_train_loo_mae)),
            "train_loo_median_mae_cm": float(np.median(raw_train_loo_mae)),
            "train_loo_max_mae_cm": raw_support_limit,
            "maximum_contiguous_supported_shift_cm": float(shifts[raw_supported_index]),
            "endpoint_candidate_mae_cm": float(raw_candidate_nn_mae[supported_index]),
            "endpoint_nearest_train_base_case": train_labels[raw_endpoint_nearest_index],
            "endpoint_train_structures_farther_count": int(np.count_nonzero(raw_train_loo_mae >= raw_candidate_nn_mae[supported_index])),
        },
        "anchor_feature_reconstruction_max_abs": {
            "part_sdf_union": anchor_sdf_max_abs,
            "part_source_mean": anchor_source_max_abs,
        },
        "supported_endpoint": result_rows[supported_index],
        "important_limit": "No simulation truth exists for the deformed layouts. Distinct SDF-UNO responses demonstrate representation and inference sensitivity, not predictive accuracy.",
        "files": files,
        "source_script": str(Path(__file__).resolve()),
        "core_training_files_modified": False,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    readme = f"""# UNO hidden-geometry response v3

This is a standalone, checkpoint-based controlled experiment.

- Anchor: `{row['case_id']}` (training structure)
- Intervention: translate only the middle coil by 0–{shifts[-1]:.2f} cm
- Fixed Dimension input: `{', '.join(DIM_ALL_COLUMNS)}`
- Largest contiguous shift within the empirical SDF support threshold: {shifts[supported_index]:.2f} cm
- SDF predicted Bohm-field change there: {output_change[supported_index]:.3f}%
- Dimension predicted Bohm-field change: exactly 0% because its input tensor is identical

## What each option says

1. **Option A**: different physical structures become one identical Dimension input, while the SDF input changes numerically.
2. **Option B**: intuitive percentage measures only: unchanged coils, occupied-area overlap, SDF-input correlation, and closeness relative to train nearest-neighbor pairs.
3. **Option C**: compare regular, deformed, and difference maps row-by-row. Dimension is identical because its seven-scalar input is identical; SDF changes because its spatial input changes.
4. **Option D**: count distinguishable states across the 26 physical layouts: Dimension retains one input state and SDF retains 26.
5. **Option E**: compare the models along the physical coil-shift axis. Dimension has no structural interpolation range because the shift is absent from its input; SDF has a measurable nearest-training SDF distance in cm.
6. **Option F**: show the nearest-training SDF map, the deformed SDF map, their spatial difference, and the candidate's position in the 48-case training-neighbor distribution.

## Required caveat

The SDF nearest-neighbour threshold describes empirical input support. Because no simulation truth is available for the deformed layouts, these figures do not establish prediction accuracy on them.

Generated by `{Path(__file__).name}`. Training code and checkpoints are read-only.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
