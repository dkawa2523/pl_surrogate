#!/usr/bin/env python
"""Render fixed-layout 2D and combined 1D+2D conference animations.

The optimization itself is not rerun.  This script reconstructs the spatial
Bohm-flux fields only for the synchronized best-so-far states selected from
the validated v49 search histories.  All figures remain surrogate-only.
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
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics  # noqa: E402
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import Bounds  # noqa: E402
from optimize_e1_dimension_conference_v49 import (  # noqa: E402
    COLORS,
    DATASET,
    E1LayoutSurrogate,
    GRID,
    INK,
    LABELS,
    MARKERS,
    MID,
    RUNS,
    STYLES,
    _decode_layout,
    _dimension_surrogate,
)


SOURCE = ROOT / "reports/icp_conference_materials/icp_uno_e1_dimension_conference_v49/optimization_seed1237"
DEFAULT_OUT = SOURCE
REPRESENTATIONS = ("dimension", "e1")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--animation-frames", type=int, default=90)
    parser.add_argument("--animation-fps", type=float, default=12.0)
    parser.add_argument("--final-hold-seconds", type=float, default=1.5)
    parser.add_argument("--wafer-layers", type=int, default=10)
    parser.add_argument("--radial-bins", type=int, default=200)
    parser.add_argument("--max-height-offset-cm", type=float, default=0.50)
    parser.add_argument("--min-edge-gap-size-fraction", type=float, default=0.50)
    return parser.parse_args()


def _as_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _read_history(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        raw = list(csv.DictReader(handle))
    rows: list[dict[str, Any]] = []
    for source in raw:
        row: dict[str, Any] = dict(source)
        row["density_feasible"] = _as_bool(source["density_feasible"])
        row["geometry_feasible"] = _as_bool(source["geometry_feasible"])
        for key in (
            "rank",
            "bohm_max_deviation",
            "mean_bohm_flux",
            "mean_density",
            "llcoil",
            "rrc",
            "rrce",
            "zzc",
            "pp",
            "pp0",
        ):
            row[key] = float(source[key])
        row["nncoil"] = int(source["nncoil"])
        rows.append(row)
    return rows


def _running_best_indices(rows: list[dict[str, Any]]) -> np.ndarray:
    best = np.empty(len(rows), dtype=np.int64)
    current = -1
    current_rank = np.inf
    for index, row in enumerate(rows):
        feasible = bool(row["density_feasible"] and row["geometry_feasible"])
        rank = float(row["rank"])
        if feasible and rank < current_rank:
            current = index
            current_rank = rank
        if current < 0 and rank < current_rank:
            current = index
            current_rank = rank
        best[index] = max(current, 0)
    return best


def _frame_plan(histories: dict[str, list[dict[str, Any]]], frames: int, fps: float, hold_seconds: float) -> dict[str, Any]:
    frame_count = max(12, int(frames))
    progress = np.linspace(0.0, 1.0, frame_count)
    hold = max(1, int(round(float(hold_seconds) * float(fps))))
    progress = np.concatenate((progress, np.ones(hold)))
    running = {name: _running_best_indices(rows) for name, rows in histories.items()}
    selected: dict[str, np.ndarray] = {}
    for name, rows in histories.items():
        positions = np.asarray(
            [min(len(rows) - 1, int(round(float(fraction) * (len(rows) - 1)))) for fraction in progress],
            dtype=np.int64,
        )
        selected[name] = running[name][positions]
    return {"progress": progress, "hold": hold, "running": running, "selected": selected}


def _load_payload(source: Path, representation: str, expected_rows: int) -> dict[str, np.ndarray]:
    path = source / f"{representation}_candidate_payload.npz"
    with np.load(path, allow_pickle=False) as pack:
        payload = {name: np.asarray(pack[name]) for name in pack.files}
    if payload["vectors"].shape[0] != expected_rows or payload["profiles"].shape[0] != expected_rows:
        raise ValueError(f"{representation} payload/history row mismatch")
    return payload


def _infer_unique_spatial_fields(
    representation: str,
    history: list[dict[str, Any]],
    payload: dict[str, np.ndarray],
    indices: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[int, np.ndarray], dict[str, Any], dict[str, np.ndarray]]:
    if representation == "dimension":
        surrogate = _dimension_surrogate(RUNS["dimension"], wafer_layers=int(args.wafer_layers))
    else:
        surrogate = E1LayoutSurrogate(RUNS["e1"], wafer_layers=int(args.wafer_layers))
    metric = BohmMetrics(
        surrogate,
        int(args.radial_bins),
        radial_min=0.0,
        radial_max=20.0,
        radial_binning="uniform_radius",
    )
    bounds = Bounds(min_gap_fraction=float(args.min_edge_gap_size_fraction))
    unique = sorted({int(index) for index in indices.tolist()})
    fields_by_index: dict[int, np.ndarray] = {}
    maximum_dmax_delta = 0.0
    maximum_mean_delta = 0.0
    for sequence, index in enumerate(unique, start=1):
        count = int(payload["counts"][index])
        length = int(payload["vector_lengths"][index])
        native_batch = 8 if representation == "dimension" else 2
        vector = torch.from_numpy(payload["vectors"][index, :length].astype(np.float32))[None].to(surrogate.device)
        # Match the optimization-time batch shape.  FFT/CUDA kernels can differ
        # slightly by batch shape even under inference mode.
        vector = vector.expand(native_batch, -1).clone()
        with torch.inference_mode():
            decoded, centers, heights, sizes, _ = _decode_layout(
                vector,
                representation=representation,
                count=count,
                bounds=bounds,
                max_height_offset=float(args.max_height_offset_cm),
                gap_fraction=float(args.min_edge_gap_size_fraction),
            )
            if representation == "dimension":
                predicted, _, _ = surrogate.predict(decoded, count=count)
            else:
                if not isinstance(surrogate, E1LayoutSurrogate):
                    raise TypeError("E1 reconstruction requires E1LayoutSurrogate")
                predicted, _, _ = surrogate.predict_layout(decoded, centers, heights, sizes)
            values = metric(predicted)
        mean_flux = float(values["mean_flux"][0].cpu())
        normalized = values["bohm_field"][0].cpu().numpy().astype(np.float32) / max(mean_flux, 1.0)
        normalized[~surrogate.plasma_np] = np.nan
        fields_by_index[index] = normalized
        maximum_dmax_delta = max(
            maximum_dmax_delta,
            abs(float(values["max_deviation"][0].cpu()) - float(payload["deviations"][index])),
        )
        maximum_mean_delta = max(
            maximum_mean_delta,
            abs(mean_flux - float(history[index]["mean_bohm_flux"])) / max(float(history[index]["mean_bohm_flux"]), 1.0),
        )
        print(f"{LABELS[representation]} spatial state {sequence}/{len(unique)}: history index {index}", flush=True)
    grid = {
        "r": surrogate.r_np[0].astype(np.float32),
        "z": surrogate.z_np[:, 0].astype(np.float32),
        "plasma": surrogate.plasma_np.astype(np.uint8),
        "selector": surrogate.selector_np.astype(np.uint8),
        "radial": np.asarray(metric.radial_centers, dtype=np.float32),
    }
    qa = {
        "unique_states": len(unique),
        "max_recomputed_dmax_abs_delta": maximum_dmax_delta,
        "max_recomputed_mean_flux_relative_delta": maximum_mean_delta,
    }
    del surrogate, metric
    gc.collect()
    torch.cuda.empty_cache()
    return fields_by_index, qa, grid


def _display_limits(fields: dict[str, dict[int, np.ndarray]]) -> tuple[float, float, dict[str, float]]:
    finite = np.concatenate(
        [value[np.isfinite(value)].astype(np.float64, copy=False) for group in fields.values() for value in group.values()]
    )
    lower = max(0.0, float(np.quantile(finite, 0.01)))
    upper = float(np.quantile(finite, 0.99))
    if not upper > lower:
        lower, upper = float(np.min(finite)), float(np.max(finite))
    return lower, upper, {
        "finite_value_count": int(finite.size),
        "raw_min": float(np.min(finite)),
        "raw_max": float(np.max(finite)),
        "display_quantile_low": 0.01,
        "display_quantile_high": 0.99,
        "display_min": lower,
        "display_max": upper,
    }


def _layout_patches(axis: plt.Axes, representation: str) -> list[Rectangle]:
    patches: list[Rectangle] = []
    for _ in range(6):
        patch = Rectangle(
            (0.0, 0.0),
            0.0,
            0.0,
            facecolor=COLORS[representation],
            edgecolor=INK,
            linewidth=1.0,
            alpha=0.78,
            visible=False,
        )
        axis.add_patch(patch)
        patches.append(patch)
    axis.set(xlim=(0.0, 30.0), ylim=(14.0, 22.0), xlabel="r (cm)", ylabel="z (cm)")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    return patches


def _update_layout(patches: list[Rectangle], row: dict[str, Any]) -> None:
    count = int(row["nncoil"])
    for slot, patch in enumerate(patches):
        if slot >= count:
            patch.set_visible(False)
            continue
        size = float(row[f"coil_size_{slot + 1:02d}"])
        r = float(row[f"r_center_{slot + 1:02d}"])
        z = float(row[f"z_center_{slot + 1:02d}"])
        patch.set_xy((r - 0.5 * size, z - 0.5 * size))
        patch.set_width(size)
        patch.set_height(size)
        patch.set_visible(True)


def _decorate_spatial_axis(axis: plt.Axes, grid: dict[str, np.ndarray], title: str) -> None:
    r, z = grid["r"], grid["z"]
    axis.contour(r, z, grid["plasma"], levels=[0.5], colors=["#344054"], linewidths=0.8)
    axis.contour(r, z, grid["selector"], levels=[0.5], colors=["white"], linewidths=1.0, linestyles="--")
    axis.set(xlim=(float(r.min()), float(r.max())), ylim=(float(z.min()), float(z.max())), xlabel="r (cm)", ylabel="z (cm)", title=title)
    axis.set_aspect("equal", adjustable="box")
    axis.spines[["top", "right"]].set_visible(False)


def _animation_metadata(path: Path, render_steps: int, fps: float, hold: int) -> dict[str, Any]:
    encoded = Image.open(path)
    durations: list[int] = []
    for frame in range(int(getattr(encoded, "n_frames", 1))):
        encoded.seek(frame)
        durations.append(int(encoded.info.get("duration", 0)))
    frame_count = int(getattr(encoded, "n_frames", 1))
    size = list(encoded.size)
    encoded.close()
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "render_steps": int(render_steps),
        "encoded_frame_count": frame_count,
        "fps": float(fps),
        "final_hold_render_steps": int(hold),
        "encoded_duration_seconds": float(sum(durations) / 1000.0),
        "final_frame_duration_seconds": float(durations[-1] / 1000.0),
        "pixel_size": size,
    }


def _render_two_dimensional(
    histories: dict[str, list[dict[str, Any]]],
    payloads: dict[str, dict[str, np.ndarray]],
    fields: dict[str, dict[int, np.ndarray]],
    grids: dict[str, dict[str, np.ndarray]],
    plan: dict[str, Any],
    limits: tuple[float, float],
    out_dir: Path,
    fps: float,
) -> dict[str, Any]:
    fig = plt.figure(figsize=(11.8, 10.0))
    spec = fig.add_gridspec(3, 2, height_ratios=(0.68, 2.15, 0.92), hspace=0.42, wspace=0.25)
    fig.subplots_adjust(left=0.075, right=0.895, top=0.885, bottom=0.09)
    fig.suptitle("ICP surrogate optimization: 2D Bohm-flux evolution", fontsize=17, weight="bold", color=INK)
    subtitle = fig.text(0.485, 0.925, "", ha="center", fontsize=9.5, color=MID)
    layout_axes = [fig.add_subplot(spec[0, column]) for column in range(2)]
    spatial_axes = [fig.add_subplot(spec[1, column]) for column in range(2)]
    convergence_axes = [fig.add_subplot(spec[2, column]) for column in range(2)]
    patches: dict[str, list[Rectangle]] = {}
    images: dict[str, Any] = {}
    convergence_lines: dict[str, Any] = {}
    convergence_points: dict[str, Any] = {}
    info_text: dict[str, Any] = {}
    objective_ylim = 1.10 * max(
        max(
            100.0 * float(histories[name][int(index)]["bohm_max_deviation"])
            for index in np.unique(plan["running"][name])
        )
        for name in REPRESENTATIONS
    )
    extent = (
        float(grids["dimension"]["r"].min()),
        float(grids["dimension"]["r"].max()),
        float(grids["dimension"]["z"].min()),
        float(grids["dimension"]["z"].max()),
    )
    norm = Normalize(vmin=limits[0], vmax=limits[1], clip=True)
    for column, name in enumerate(REPRESENTATIONS):
        patches[name] = _layout_patches(layout_axes[column], name)
        layout_axes[column].set_title(f"{LABELS[name]}: best-so-far geometry", fontsize=11.2, weight="bold")
        first_index = int(plan["selected"][name][0])
        images[name] = spatial_axes[column].imshow(
            fields[name][first_index], origin="lower", extent=extent, cmap="Blues", norm=norm, interpolation="nearest"
        )
        _decorate_spatial_axis(spatial_axes[column], grids[name], "Normalized local Bohm flux")
        info_text[name] = spatial_axes[column].text(
            0.02,
            0.98,
            "",
            transform=spatial_axes[column].transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color=INK,
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 2.0},
        )
        line = convergence_axes[column].plot([], [], color=COLORS[name], linestyle=STYLES[name], linewidth=2.2)[0]
        point = convergence_axes[column].scatter([], [], color=COLORS[name], marker=MARKERS[name], s=34, zorder=3)
        convergence_lines[name] = line
        convergence_points[name] = point
        convergence_axes[column].set(
            xlim=(1, len(histories[name])),
            ylim=(0.0, objective_ylim),
            xlabel="Objective evaluation",
            ylabel="Best Dmax (%)",
            title="Running best",
        )
        convergence_axes[column].grid(color=GRID, linewidth=0.7)
        convergence_axes[column].spines[["top", "right"]].set_visible(False)
    colorbar_axis = fig.add_axes([0.915, 0.38, 0.018, 0.28])
    colorbar = fig.colorbar(images["dimension"], cax=colorbar_axis)
    colorbar.set_label(r"$\Gamma_B(r,z)/\langle\Gamma_B\rangle_{wafer}$")
    fig.text(0.485, 0.012, "White dashed contour: ten-layer wafer evaluation band. Color is clipped to the shared 1st–99th percentile range. Surrogate-only.", ha="center", fontsize=8.8, color=MID)

    def update(frame: int):
        progress = float(plan["progress"][frame])
        subtitle.set_text(f"Synchronized search progress: {100.0 * progress:5.1f}% — axes and color scale fixed")
        artists: list[Any] = [subtitle]
        for name in REPRESENTATIONS:
            index = int(plan["selected"][name][frame])
            row = histories[name][index]
            _update_layout(patches[name], row)
            images[name].set_data(fields[name][index])
            info_text[name].set_text(f"N={int(row['nncoil'])}   Dmax={100.0 * float(row['bohm_max_deviation']):5.2f}%")
            position = min(len(histories[name]) - 1, int(round(progress * (len(histories[name]) - 1))))
            running_indices = plan["running"][name][: position + 1]
            running_values = np.asarray(
                [100.0 * float(histories[name][int(candidate)]["bohm_max_deviation"]) for candidate in running_indices]
            )
            x = np.arange(1, position + 2)
            convergence_lines[name].set_data(x, running_values)
            convergence_points[name].set_offsets(np.asarray([[x[-1], running_values[-1]]]))
            artists.extend([*patches[name], images[name], info_text[name], convergence_lines[name], convergence_points[name]])
        return artists

    render_steps = len(plan["progress"])
    animation = FuncAnimation(fig, update, frames=render_steps, interval=1000.0 / fps, blit=False)
    gif = out_dir / "14_e1_dimension_optimization_animation_2d.gif"
    animation.save(gif, writer=PillowWriter(fps=fps), dpi=82, savefig_kwargs={"facecolor": "white"})
    update(render_steps - 1)
    final_png = out_dir / "14_e1_dimension_optimization_animation_2d_final.png"
    fig.savefig(final_png, dpi=170, facecolor="white")
    plt.close(fig)
    metadata = _animation_metadata(gif, render_steps, fps, int(plan["hold"]))
    metadata["final_png"] = final_png.relative_to(ROOT).as_posix()
    return metadata


def _render_combined(
    histories: dict[str, list[dict[str, Any]]],
    payloads: dict[str, dict[str, np.ndarray]],
    fields: dict[str, dict[int, np.ndarray]],
    grids: dict[str, dict[str, np.ndarray]],
    plan: dict[str, Any],
    limits: tuple[float, float],
    out_dir: Path,
    fps: float,
) -> dict[str, Any]:
    fig = plt.figure(figsize=(11.8, 11.0))
    spec = fig.add_gridspec(4, 2, height_ratios=(0.58, 1.28, 0.72, 0.72), hspace=0.50, wspace=0.25)
    fig.subplots_adjust(left=0.075, right=0.895, top=0.89, bottom=0.08)
    fig.suptitle("ICP surrogate optimization: geometry, 2D field and wafer profile", fontsize=16.5, weight="bold", color=INK)
    subtitle = fig.text(0.485, 0.926, "", ha="center", fontsize=9.4, color=MID)
    layout_axes = [fig.add_subplot(spec[0, column]) for column in range(2)]
    spatial_axes = [fig.add_subplot(spec[1, column]) for column in range(2)]
    profile_axes = [fig.add_subplot(spec[2, column]) for column in range(2)]
    convergence_axes = [fig.add_subplot(spec[3, column]) for column in range(2)]
    patches: dict[str, list[Rectangle]] = {}
    images: dict[str, Any] = {}
    profile_lines: dict[str, Any] = {}
    convergence_lines: dict[str, Any] = {}
    convergence_points: dict[str, Any] = {}
    info_text: dict[str, Any] = {}
    extent = (
        float(grids["dimension"]["r"].min()),
        float(grids["dimension"]["r"].max()),
        float(grids["dimension"]["z"].min()),
        float(grids["dimension"]["z"].max()),
    )
    norm = Normalize(vmin=limits[0], vmax=limits[1], clip=True)
    normalized_profiles = {
        name: payloads[name]["profiles"] / np.maximum(np.asarray([row["mean_bohm_flux"] for row in histories[name]])[:, None], 1.0)
        for name in REPRESENTATIONS
    }
    selected_profiles = np.concatenate(
        [normalized_profiles[name][np.unique(plan["selected"][name])] for name in REPRESENTATIONS], axis=None
    )
    profile_pad = 0.08 * float(np.ptp(selected_profiles))
    profile_ylim = (float(np.min(selected_profiles) - profile_pad), float(np.max(selected_profiles) + profile_pad))
    objective_ylim = 1.10 * max(
        max(
            100.0 * float(histories[name][int(index)]["bohm_max_deviation"])
            for index in np.unique(plan["running"][name])
        )
        for name in REPRESENTATIONS
    )
    for column, name in enumerate(REPRESENTATIONS):
        patches[name] = _layout_patches(layout_axes[column], name)
        layout_axes[column].set_title(f"{LABELS[name]}: best-so-far geometry", fontsize=10.8, weight="bold")
        first_index = int(plan["selected"][name][0])
        images[name] = spatial_axes[column].imshow(
            fields[name][first_index], origin="lower", extent=extent, cmap="Blues", norm=norm, interpolation="nearest"
        )
        _decorate_spatial_axis(spatial_axes[column], grids[name], "2D normalized Bohm flux")
        info_text[name] = spatial_axes[column].text(
            0.02,
            0.98,
            "",
            transform=spatial_axes[column].transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            color=INK,
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.8},
        )
        profile_lines[name] = profile_axes[column].plot(
            payloads[name]["radial_centers"],
            normalized_profiles[name][first_index],
            color=COLORS[name],
            linestyle=STYLES[name],
            marker=MARKERS[name],
            markevery=12,
            markersize=3.2,
            linewidth=2.1,
        )[0]
        profile_axes[column].axhline(1.0, color=INK, linestyle=":", linewidth=1.1)
        profile_axes[column].set(
            xlim=(0.0, 20.0),
            ylim=profile_ylim,
            xlabel="Wafer radius r (cm)",
            ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$",
            title="1D wafer-near profile",
        )
        profile_axes[column].grid(axis="y", color=GRID, linewidth=0.7)
        profile_axes[column].spines[["top", "right"]].set_visible(False)
        convergence_lines[name] = convergence_axes[column].plot([], [], color=COLORS[name], linestyle=STYLES[name], linewidth=2.1)[0]
        convergence_points[name] = convergence_axes[column].scatter([], [], color=COLORS[name], marker=MARKERS[name], s=32, zorder=3)
        convergence_axes[column].set(
            xlim=(1, len(histories[name])),
            ylim=(0.0, objective_ylim),
            xlabel="Objective evaluation",
            ylabel="Best Dmax (%)",
            title="Running best",
        )
        convergence_axes[column].grid(color=GRID, linewidth=0.7)
        convergence_axes[column].spines[["top", "right"]].set_visible(False)
    colorbar_axis = fig.add_axes([0.915, 0.505, 0.018, 0.19])
    colorbar = fig.colorbar(images["dimension"], cax=colorbar_axis)
    colorbar.set_label(r"$\Gamma_B(r,z)/\langle\Gamma_B\rangle_{wafer}$", fontsize=9)
    colorbar.ax.tick_params(labelsize=8)
    fig.text(0.485, 0.010, "Common axes and color scale fixed for every frame; 2D colors clipped to shared 1st–99th percentiles. Surrogate-only.", ha="center", fontsize=8.6, color=MID)

    def update(frame: int):
        progress = float(plan["progress"][frame])
        subtitle.set_text(f"Synchronized search progress: {100.0 * progress:5.1f}% — 200 radial bins, ten-layer wafer band")
        artists: list[Any] = [subtitle]
        for name in REPRESENTATIONS:
            index = int(plan["selected"][name][frame])
            row = histories[name][index]
            _update_layout(patches[name], row)
            images[name].set_data(fields[name][index])
            info_text[name].set_text(f"N={int(row['nncoil'])}   Dmax={100.0 * float(row['bohm_max_deviation']):5.2f}%")
            profile_lines[name].set_ydata(normalized_profiles[name][index])
            position = min(len(histories[name]) - 1, int(round(progress * (len(histories[name]) - 1))))
            running_indices = plan["running"][name][: position + 1]
            running_values = np.asarray(
                [100.0 * float(histories[name][int(candidate)]["bohm_max_deviation"]) for candidate in running_indices]
            )
            x = np.arange(1, position + 2)
            convergence_lines[name].set_data(x, running_values)
            convergence_points[name].set_offsets(np.asarray([[x[-1], running_values[-1]]]))
            artists.extend(
                [*patches[name], images[name], info_text[name], profile_lines[name], convergence_lines[name], convergence_points[name]]
            )
        return artists

    render_steps = len(plan["progress"])
    animation = FuncAnimation(fig, update, frames=render_steps, interval=1000.0 / fps, blit=False)
    gif = out_dir / "15_e1_dimension_optimization_animation_1d_2d.gif"
    animation.save(gif, writer=PillowWriter(fps=fps), dpi=82, savefig_kwargs={"facecolor": "white"})
    update(render_steps - 1)
    final_png = out_dir / "15_e1_dimension_optimization_animation_1d_2d_final.png"
    fig.savefig(final_png, dpi=170, facecolor="white")
    plt.close(fig)
    metadata = _animation_metadata(gif, render_steps, fps, int(plan["hold"]))
    metadata["final_png"] = final_png.relative_to(ROOT).as_posix()
    metadata["profile_ylim"] = list(profile_ylim)
    return metadata


def main() -> int:
    args = _args()
    source = args.source.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reconstruct spatial surrogate predictions")
    histories = {
        name: _read_history(source / f"{name}_optimization_history.csv") for name in REPRESENTATIONS
    }
    payloads = {
        name: _load_payload(source, name, len(histories[name])) for name in REPRESENTATIONS
    }
    if any(len(histories[name]) != 7040 for name in REPRESENTATIONS):
        raise ValueError("expected the validated 7,040-candidate v49 histories")
    plan = _frame_plan(
        histories,
        int(args.animation_frames),
        float(args.animation_fps),
        float(args.final_hold_seconds),
    )
    fields: dict[str, dict[int, np.ndarray]] = {}
    inference_qa: dict[str, Any] = {}
    grids: dict[str, dict[str, np.ndarray]] = {}
    for name in REPRESENTATIONS:
        fields[name], inference_qa[name], grids[name] = _infer_unique_spatial_fields(
            name,
            histories[name],
            payloads[name],
            plan["selected"][name],
            args,
        )
    if not np.array_equal(grids["dimension"]["plasma"], grids["e1"]["plasma"]):
        raise ValueError("model plasma masks differ")
    if not np.allclose(grids["dimension"]["r"], grids["e1"]["r"]) or not np.allclose(
        grids["dimension"]["z"], grids["e1"]["z"]
    ):
        raise ValueError("model spatial grids differ")
    lower, upper, display_qa = _display_limits(fields)
    two_d = _render_two_dimensional(
        histories,
        payloads,
        fields,
        grids,
        plan,
        (lower, upper),
        out_dir,
        float(args.animation_fps),
    )
    combined = _render_combined(
        histories,
        payloads,
        fields,
        grids,
        plan,
        (lower, upper),
        out_dir,
        float(args.animation_fps),
    )
    cache_path = out_dir / "animation_spatial_cache_v50.npz"
    cache_payload: dict[str, np.ndarray] = {
        "r": grids["dimension"]["r"],
        "z": grids["dimension"]["z"],
        "plasma": grids["dimension"]["plasma"],
        "selector": grids["dimension"]["selector"],
    }
    for name in REPRESENTATIONS:
        keys = sorted(fields[name])
        cache_payload[f"{name}_history_indices"] = np.asarray(keys, dtype=np.int64)
        cache_payload[f"{name}_normalized_bohm"] = np.stack([fields[name][key] for key in keys])
    np.savez_compressed(cache_path, **cache_payload)
    summary = {
        "schema": "icp-uno-e1-dimension-animation-revision-v50",
        "source": source.relative_to(ROOT).as_posix(),
        "dataset": DATASET.relative_to(ROOT).as_posix(),
        "history_rows": {name: len(histories[name]) for name in REPRESENTATIONS},
        "inference_qa": inference_qa,
        "display": display_qa,
        "layout": {
            "fixed_between_frames": True,
            "two_dimensional_canvas_inches": [11.8, 10.0],
            "combined_canvas_inches": [11.8, 11.0],
            "two_dimensional_rows": ["geometry", "2D normalized Bohm flux", "running best"],
            "combined_rows": ["geometry", "2D normalized Bohm flux", "1D wafer profile", "running best"],
        },
        "two_dimensional_animation": two_d,
        "combined_animation": combined,
        "cache": cache_path.relative_to(ROOT).as_posix(),
        "surrogate_only_pending_COMSOL_validation": True,
        "reconstruction_tolerances": {
            "dmax_absolute": 5.0e-4,
            "mean_flux_relative": 1.0e-3,
        },
        "validation_passed": bool(
            all(inference_qa[name]["max_recomputed_dmax_abs_delta"] < 5.0e-4 for name in REPRESENTATIONS)
            and all(inference_qa[name]["max_recomputed_mean_flux_relative_delta"] < 1.0e-3 for name in REPRESENTATIONS)
            and upper > lower >= 0.0
        ),
    }
    summary_path = out_dir / "animation_revision_v50_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if summary["validation_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
