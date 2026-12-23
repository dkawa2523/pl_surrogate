"""Build conference assets for the axisymmetric dimension--SDF Bohm case."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_500trials_v4 import (
    _sdf_variable_height,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (
    RepresentationSurrogate,
)


MODEL_CASE = "ICP Axisymmetric Dimension-SDF Bohm Optimization Model Case v1"
REPRESENTATIONS = ("dimension", "union_sdf")
COLORS = {"dimension": "#0072B2", "union_sdf": "#D55E00"}
LABELS = {"dimension": "Dimension model", "union_sdf": "SDF model"}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=Path(
            "runs/icp_stage4_axisymmetric_representation_v4_bohm_optimization_v1"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "reports/icp_conference_materials/"
            "axisymmetric_dimension_sdf_bohm_optimization_model_case_v1/"
            "optimization_animation_v1"
        ),
    )
    parser.add_argument(
        "--dimension-run",
        type=Path,
        default=None,
        help="Optional optimization root supplying the dimension subdirectory.",
    )
    parser.add_argument(
        "--sdf-run",
        type=Path,
        default=None,
        help="Optional optimization root supplying the union_sdf subdirectory.",
    )
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--dpi", type=int, default=105)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--profile-deviation-limit-percent",
        type=float,
        default=30.0,
        help="Fixed symmetric y-axis limit for the mean-zero Bohm-profile panel.",
    )
    parser.add_argument("--model-label", default="", help="Optional model label for figure legends.")
    parser.add_argument(
        "--min-coils",
        type=int,
        default=2,
        help="Exclude optimization-history candidates below this active coil count.",
    )
    parser.add_argument(
        "--fixed-coils",
        type=int,
        default=None,
        help="Use the best candidate and optimization history for exactly this coil count.",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _tensor(rows: list[dict[str, Any]], key: str, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(
        [float(row[key]) for row in rows], dtype=torch.float32, device=device
    )


def _surrogate(
    representation: str, summary: dict[str, Any]
) -> RepresentationSurrogate:
    run_dir = Path(summary["run_dir"]).resolve()
    resolved = yaml.safe_load(
        (run_dir / "resolved_config.yaml").read_text(encoding="utf-8")
    )
    dataset_root = Path(resolved["dataset"]["root"]).resolve()
    return RepresentationSurrogate(
        representation=representation,
        run_dir=run_dir,
        dataset_root=dataset_root,
        protocol="structure_holdout",
        wafer_layers=int(summary["wafer_layers"]),
    )


def _select_candidates(
    rows: list[dict[str, str]], summary: dict[str, Any], frames: int
) -> tuple[list[dict[str, Any]], np.ndarray]:
    count = max(2, int(frames))
    sample_count = min(len(rows), count - 1)
    indices = np.unique(np.linspace(0, len(rows) - 1, sample_count, dtype=int))
    selected: list[dict[str, Any]] = [dict(rows[int(index)]) for index in indices]
    best = dict(summary["best"])
    best.update(
        {
            "stage": "lbfgs_best",
            "restart": "",
            "generation": "",
            "evaluation": len(rows),
            "rank": best["bohm_max_deviation"],
            "loss": best["loss"],
            "density_feasible": True,
        }
    )
    selected.append(best)
    display_x = np.concatenate([indices + 1, np.asarray([len(rows) + 1], dtype=int)])
    return selected, display_x


def _predict_selected(
    representation: str,
    surrogate: RepresentationSurrogate,
    metric: BohmMetrics,
    rows: list[dict[str, Any]],
    *,
    batch_size: int,
) -> dict[str, np.ndarray]:
    profiles = np.empty((len(rows), metric.radial_bins), dtype=np.float64)
    deviations = np.empty(len(rows), dtype=np.float64)
    densities = np.empty(len(rows), dtype=np.float64)
    means = np.empty(len(rows), dtype=np.float64)
    for count in range(2, 7):
        indices = [index for index, row in enumerate(rows) if int(row["nncoil"]) == count]
        for start in range(0, len(indices), int(batch_size)):
            batch_indices = indices[start : start + int(batch_size)]
            batch_rows = [rows[index] for index in batch_indices]
            decoded = {
                key: _tensor(batch_rows, key, surrogate.device)
                for key in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
            }
            with torch.no_grad():
                if representation == "dimension":
                    fields, _, _ = surrogate.predict(decoded, count=count)
                else:
                    centers = torch.stack(
                        [
                            _tensor(
                                batch_rows,
                                f"r_center_{slot + 1:02d}",
                                surrogate.device,
                            )
                            for slot in range(count)
                        ],
                        dim=1,
                    )
                    heights = torch.stack(
                        [
                            _tensor(
                                batch_rows,
                                f"z_center_{slot + 1:02d}",
                                surrogate.device,
                            )
                            for slot in range(count)
                        ],
                        dim=1,
                    )
                    sizes = torch.stack(
                        [
                            _tensor(
                                batch_rows,
                                f"coil_size_{slot + 1:02d}",
                                surrogate.device,
                            )
                            for slot in range(count)
                        ],
                        dim=1,
                    )
                    mask, sdf = _sdf_variable_height(
                        surrogate, decoded, centers, heights, sizes=sizes
                    )
                    source = None
                    if surrogate.source_index is not None:
                        source = surrogate.source_from_centers(
                            decoded, centers=centers, heights=heights, sizes=sizes
                        )
                    fields, _, _ = surrogate.predict_from_sdf(
                        decoded,
                        count=count,
                        mask=mask,
                        sdf=sdf,
                        source=source,
                    )
                values = metric(fields)
            profiles[batch_indices] = values["bin_flux"].cpu().numpy()
            deviations[batch_indices] = values["max_deviation"].cpu().numpy()
            densities[batch_indices] = values["mean_density"].cpu().numpy()
            means[batch_indices] = values["mean_flux"].cpu().numpy()
    return {
        "radius": np.asarray(metric.radial_centers, dtype=np.float64),
        "profiles": profiles,
        "deviations": deviations,
        "densities": densities,
        "means": means,
    }


def _running_feasible_objective(rows: list[dict[str, str]]) -> np.ndarray:
    running = np.empty(len(rows), dtype=np.float64)
    best = np.inf
    for index, row in enumerate(rows):
        feasible = str(row["density_feasible"]).strip().lower() == "true"
        if feasible:
            best = min(best, float(row["bohm_max_deviation"]))
        running[index] = best
    return running


def _background(ax: plt.Axes, surrogate: RepresentationSurrogate) -> None:
    r_min, r_max = float(surrogate.r_np.min()), float(surrogate.r_np.max())
    z_min, z_max = float(surrogate.z_np.min()), float(surrogate.z_np.max())
    extent = [r_min, r_max, z_min, z_max]
    plasma = np.asarray(surrogate.plasma_np, dtype=float)
    wafer_band = np.asarray(surrogate.selector_np, dtype=float)
    wafer_columns = np.any(wafer_band > 0.5, axis=0)
    wafer_r_max = float(np.max(surrogate.r_np[0, wafer_columns]))
    wafer_surface_z = float(np.min(surrogate.z_np[wafer_band > 0.5]))
    ax.imshow(
        np.ma.masked_where(plasma <= 0.5, plasma),
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="Blues",
        vmin=0.0,
        vmax=1.6,
        alpha=0.38,
        interpolation="nearest",
    )
    ax.add_patch(
        Rectangle(
            (r_min, z_min),
            wafer_r_max - r_min,
            wafer_surface_z - z_min,
            facecolor="#737373",
            edgecolor="black",
            linewidth=0.8,
            alpha=0.65,
            zorder=2,
        )
    )
    ax.contour(
        surrogate.r_np,
        surrogate.z_np,
        plasma,
        levels=[0.5],
        colors="#4D4D4D",
        linewidths=1.1,
    )
    ax.imshow(
        np.ma.masked_where(wafer_band <= 0.5, wafer_band),
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap="autumn",
        vmin=0.0,
        vmax=1.2,
        alpha=0.85,
        interpolation="nearest",
    )
    ax.set(
        xlim=(r_min, r_max),
        ylim=(z_min, z_max),
        xlabel="r [dataset coordinate]",
        ylabel="z [dataset coordinate]",
    )


def _animation(
    *,
    representation: str,
    surrogate: RepresentationSurrogate,
    summary: dict[str, Any],
    all_rows: list[dict[str, str]],
    rows: list[dict[str, Any]],
    display_x: np.ndarray,
    prediction: dict[str, np.ndarray],
    out_dir: Path,
    profile_deviation_limit_percent: float,
    fps: float,
    dpi: int,
) -> dict[str, Any]:
    label = LABELS[representation]
    color = COLORS[representation]
    rep_dir = out_dir / representation
    rep_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = rep_dir / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    full_running = _running_feasible_objective(all_rows)
    selected_losses = np.asarray(
        [float(row["bohm_max_deviation"]) for row in rows], dtype=float
    )
    selected_feasible = np.asarray(
        [str(row["density_feasible"]).strip().lower() == "true" for row in rows],
        dtype=bool,
    )
    feasible_losses = selected_losses[selected_feasible]
    loss_floor = max(0.65 * float(np.min(feasible_losses)), 1.0e-4)
    loss_upper = 1.35 * float(np.max(selected_losses))

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2), constrained_layout=True)
    ax_profile, ax_loss, ax_geometry = axes
    profile_line, = ax_profile.plot(
        prediction["radius"],
        100.0
        * (
            prediction["profiles"][0] / prediction["means"][0]
            - 1.0
        ),
        color=color,
        linewidth=2.3,
    )
    mean_line = ax_profile.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label="area-weighted mean = 0%",
    )
    profile_text = ax_profile.text(
        0.03,
        0.96,
        "",
        transform=ax_profile.transAxes,
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.86},
    )
    ax_profile.set(
        xlim=(0.0, 20.0),
        ylim=(
            -float(profile_deviation_limit_percent),
            float(profile_deviation_limit_percent),
        ),
        xlabel="Wafer radius r",
        ylabel="Deviation from area-weighted mean [%]",
        title="Mean-zero wafer-near Bohm-flux deviation",
    )
    ax_profile.grid(alpha=0.22)
    ax_profile.legend(frameon=False, fontsize=8, loc="lower left")

    infeasible_scatter = ax_loss.scatter([], [], s=11, alpha=0.28, color="#999999", label="infeasible")
    feasible_scatter = ax_loss.scatter([], [], s=12, alpha=0.45, color="#0072B2", label="feasible")
    current_scatter = ax_loss.scatter(
        [], [], marker="X", s=70, color="#CC79A7", edgecolor="black", zorder=6
    )
    best_line, = ax_loss.plot([], [], color="#D55E00", linewidth=2.0, label="best feasible")
    loss_text = ax_loss.text(
        0.98,
        0.96,
        "",
        transform=ax_loss.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.86},
    )
    ax_loss.set_yscale("log")
    ax_loss.set(
        xlim=(1, len(all_rows) + 1),
        ylim=(loss_floor, loss_upper),
        xlabel="Global candidate evaluation (+ final L-BFGS result)",
        ylabel="Feasible maximum-deviation objective (log)",
        title="Joint search: 2-6 coils",
    )
    ax_loss.grid(which="both", alpha=0.22)
    ax_loss.axvline(
        len(all_rows),
        color="#555555",
        linestyle=":",
        linewidth=1.0,
        label="L-BFGS final",
    )
    ax_loss.legend(frameon=False, fontsize=7.5, loc="lower left")

    _background(ax_geometry, surrogate)
    ax_geometry.set_title("Chamber, wafer and coil layout")
    ax_geometry.legend(
        handles=[
            Patch(facecolor="#9ECAE1", edgecolor="#4D4D4D", label="plasma / chamber"),
            Patch(facecolor="#737373", edgecolor="black", label="wafer"),
            Patch(facecolor="#FFB000", edgecolor="none", label="wafer-near band"),
            Patch(facecolor="#D62728", edgecolor="black", label="coils"),
        ],
        frameon=False,
        fontsize=7.3,
        loc="lower right",
    )
    geometry_text = ax_geometry.text(
        0.03,
        0.97,
        "",
        transform=ax_geometry.transAxes,
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "none", "alpha": 0.86},
    )
    title = fig.suptitle("", fontsize=12.3)
    coil_patches: list[Rectangle] = []

    def update(index: int) -> None:
        row = rows[index]
        mean = prediction["means"][index]
        deviation_percent = 100.0 * (
            prediction["profiles"][index] / mean - 1.0
        )
        profile_line.set_ydata(deviation_percent)
        mean_line.set_ydata([0.0, 0.0])
        profile_text.set_text(
            f"max deviation: {100.0 * prediction['deviations'][index]:.2f}%\n"
            f"mean density: {prediction['densities'][index] / 1.0e17:.2f} x 1e17 m^-3"
        )
        upto = index + 1
        x = display_x[:upto]
        loss = selected_losses[:upto]
        feasible = selected_feasible[:upto]
        feasible_scatter.set_offsets(np.column_stack([x[feasible], loss[feasible]]))
        infeasible_scatter.set_offsets(np.column_stack([x[~feasible], loss[~feasible]]))
        current_scatter.set_offsets([[display_x[index], selected_losses[index]]])
        running = np.asarray(
            [
                full_running[min(int(position) - 1, len(full_running) - 1)]
                for position in display_x[:upto]
            ]
        )
        if index == len(rows) - 1:
            running[-1] = min(
                running[-1], float(summary["best"]["bohm_max_deviation"])
            )
        finite = np.isfinite(running)
        best_line.set_data(x[finite], running[finite])
        loss_text.set_text(
            f"current: {selected_losses[index]:.4f}\n"
            f"best feasible: {np.nanmin(running[finite]) if np.any(finite) else np.nan:.4f}"
        )
        for patch in coil_patches:
            patch.remove()
        coil_patches.clear()
        count = int(row["nncoil"])
        for slot in range(count):
            size_key = f"coil_size_{slot + 1:02d}"
            size = float(row.get(size_key, row["llcoil"]))
            center_r = float(row[f"r_center_{slot + 1:02d}"])
            center_z = float(row[f"z_center_{slot + 1:02d}"])
            patch = Rectangle(
                (center_r - 0.5 * size, center_z - 0.5 * size),
                size,
                size,
                facecolor="#D62728",
                edgecolor="black",
                linewidth=0.8,
                zorder=5,
            )
            ax_geometry.add_patch(patch)
            coil_patches.append(patch)
        geometry_text.set_text(
            f"N={count}, slope={float(row['coil_line_slope']):+.3f}\n"
            f"PP={float(row['pp']):.0f}, PP0={float(row['pp0']):.4f}"
        )
        suffix = "L-BFGS best" if index == len(rows) - 1 else "sampled CMA-ES candidate"
        title.set_text(
            f"{MODEL_CASE} - {label} - {index + 1}/{len(rows)} ({suffix})"
        )

    frame_paths: list[Path] = []
    for index in range(len(rows)):
        update(index)
        frame_path = frames_dir / f"frame_{index + 1:04d}.png"
        fig.savefig(frame_path, dpi=int(dpi), bbox_inches="tight", facecolor="white")
        frame_paths.append(frame_path)
        if index == 0 or (index + 1) % 50 == 0:
            print(f"{representation}: rendered {index + 1}/{len(rows)}", flush=True)

    update(len(rows) - 1)
    stem = rep_dir / f"{representation}_conference_layout"
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    gif_path = rep_dir / f"{representation}_optimization_animation.gif"
    duration_ms = max(20, int(round(1000.0 / float(fps))))
    with Image.open(frame_paths[0]) as raw:
        first = raw.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)

    converted: list[Image.Image] = []
    for path in frame_paths[1:]:
        with Image.open(path) as raw:
            converted.append(raw.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))
    durations = [duration_ms] * (len(frame_paths) - 1) + [1800]
    first.save(
        gif_path,
        save_all=True,
        append_images=converted,
        duration=durations,
        optimize=False,
        disposal=2,
    )
    shutil.rmtree(frames_dir)
    metadata = {
        "model_case": MODEL_CASE,
        "representation": representation,
        "source_run": str(summary["run_dir"]),
        "optimization_run": str(out_dir),
        "total_cma_candidates": len(all_rows),
        "sampled_cma_frames": len(rows) - 1,
        "final_frame": "L-BFGS best candidate",
        "frame_count": len(rows),
        "fps": float(fps),
        "profile_definition": "100 * (Bohm_flux / area_weighted_mean - 1)",
        "fixed_shared_profile_deviation_ylim_percent": [
            -float(profile_deviation_limit_percent),
            float(profile_deviation_limit_percent),
        ],
        "radial_range": list(summary["objective_radial_range"]),
        "radial_bins": int(summary["radial_bins"]),
        "wafer_layers": int(summary["wafer_layers"]),
        "density_threshold": float(summary["density_threshold"]),
        "interpretation_limit": (
            "variable-height SDF candidates are outside the common-height training manifold"
            if representation == "union_sdf"
            else "boundary-active candidates require ICP validation"
        ),
    }
    (rep_dir / "animation_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return metadata


def _save_figure(fig: plt.Figure, stem: Path) -> None:
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=210, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _predict_best_fields(
    representation: str,
    surrogate: RepresentationSurrogate,
    best: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Predict all physical fields for one optimized design."""

    count = int(best["nncoil"])
    decoded = {
        key: torch.as_tensor(
            [float(best[key])], dtype=torch.float32, device=surrogate.device
        )
        for key in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
    }
    with torch.no_grad():
        if representation == "dimension":
            fields, _, _ = surrogate.predict(decoded, count=count)
        else:
            centers = torch.stack(
                [
                    torch.as_tensor(
                        [float(best[f"r_center_{slot + 1:02d}"])],
                        dtype=torch.float32,
                        device=surrogate.device,
                    )
                    for slot in range(count)
                ],
                dim=1,
            )
            heights = torch.stack(
                [
                    torch.as_tensor(
                        [float(best[f"z_center_{slot + 1:02d}"])],
                        dtype=torch.float32,
                        device=surrogate.device,
                    )
                    for slot in range(count)
                ],
                dim=1,
            )
            sizes = torch.stack(
                [
                    torch.as_tensor(
                        [float(best[f"coil_size_{slot + 1:02d}"])],
                        dtype=torch.float32,
                        device=surrogate.device,
                    )
                    for slot in range(count)
                ],
                dim=1,
            )
            mask, sdf = _sdf_variable_height(
                surrogate, decoded, centers, heights, sizes=sizes
            )
            source = None
            if surrogate.source_index is not None:
                source = surrogate.source_from_centers(
                    decoded, centers=centers, heights=heights, sizes=sizes
                )
            fields, _, _ = surrogate.predict_from_sdf(
                decoded,
                count=count,
                mask=mask,
                sdf=sdf,
                source=source,
            )
    return fields


def _best_wafer_field_profiles(
    representation: str,
    surrogate: RepresentationSurrogate,
    best: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Predict the best design and average fields over the wafer-near layer band."""

    fields = _predict_best_fields(representation, surrogate, best)
    profiles: dict[str, np.ndarray] = {
        "radius": np.asarray(surrogate.radial_np, dtype=np.float64)
    }
    selector = surrogate.selector[:, surrogate.profile_columns]
    counts = surrogate.profile_counts.clamp_min(1.0)
    for name in ("ne", "Te"):
        values = fields[name][0, :, surrogate.profile_columns]
        profile = (values * selector).sum(dim=0) / counts
        profiles[name] = profile.detach().cpu().numpy().astype(np.float64)
    return profiles


def _comparison_assets(
    source_dirs: dict[str, Path],
    out_dir: Path,
    summaries: dict[str, dict[str, Any]],
    surrogates: dict[str, RepresentationSurrogate],
    min_coils: int = 2,
    max_coils: int = 6,
) -> None:
    profiles = {
        representation: _read_csv(
            source_dirs[representation] / "best_wafer_bohm_profile.csv"
        )
        for representation in REPRESENTATIONS
    }
    radius = np.asarray([float(row["radius"]) for row in profiles["dimension"]])
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    ax.plot(
        radius,
        [
            100.0 * (float(row["normalized_bohm_flux"]) - 1.0)
            for row in profiles["dimension"]
        ],
        linewidth=2.6,
        color=COLORS["dimension"],
        label=LABELS["dimension"],
    )
    ax.plot(
        radius,
        [
            100.0 * (float(row["normalized_bohm_flux"]) - 1.0)
            for row in profiles["union_sdf"]
        ],
        linewidth=2.6,
        color=COLORS["union_sdf"],
        label=LABELS["union_sdf"],
    )
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.1, label="area-weighted mean")
    ax.set(
        xlim=(0.0, 20.0),
        ylim=(-30.0, 30.0),
        yticks=np.arange(-30.0, 30.1, 5.0),
        xlabel="Wafer radius r",
        ylabel="Deviation from area-weighted mean [%]",
        title="Best predicted wafer-near Bohm-flux profiles",
    )
    ax.grid(alpha=0.24)
    ax.legend(frameon=False)
    _save_figure(fig, out_dir / "best_bohm_profile_dimension_vs_sdf")

    field_profiles = {
        representation: _best_wafer_field_profiles(
            representation,
            surrogates[representation],
            summaries[representation]["best"],
        )
        for representation in REPRESENTATIONS
    }
    field_rows = []
    for index, radius_value in enumerate(field_profiles["dimension"]["radius"]):
        field_rows.append(
            {
                "radius": float(radius_value),
                "dimension_ne_m-3": float(field_profiles["dimension"]["ne"][index]),
                "sdf_ne_m-3": float(field_profiles["union_sdf"]["ne"][index]),
                "dimension_Te_eV": float(field_profiles["dimension"]["Te"][index]),
                "sdf_Te_eV": float(field_profiles["union_sdf"]["Te"][index]),
            }
        )
    _write_csv(out_dir / "best_wafer_ne_Te_profiles.csv", field_rows)

    for field_name, scale, ylabel, title, stem in (
        (
            "ne",
            1.0e-17,
            r"Electron density $n_e$ [$10^{17}$ m$^{-3}$]",
            "Best predicted wafer-near electron-density profiles",
            "best_electron_density_profile_dimension_vs_sdf",
        ),
        (
            "Te",
            1.0,
            r"Electron temperature $T_e$ [eV]",
            "Best predicted wafer-near electron-temperature profiles",
            "best_electron_temperature_profile_dimension_vs_sdf",
        ),
    ):
        fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
        for representation in REPRESENTATIONS:
            profile = field_profiles[representation]
            ax.plot(
                profile["radius"],
                scale * profile[field_name],
                linewidth=2.6,
                color=COLORS[representation],
                label=LABELS[representation],
            )
        ax.set(
            xlim=(0.0, 20.0),
            xlabel="Wafer radius r",
            ylabel=ylabel,
            title=title,
        )
        ax.grid(alpha=0.24)
        ax.legend(frameon=False)
        _save_figure(fig, out_dir / stem)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3), constrained_layout=True)
    for representation in REPRESENTATIONS:
        rows = [
            row
            for row in _read_csv(
                source_dirs[representation] / "best_by_coil_count.csv"
            )
            if min_coils <= int(row["nncoil"]) <= max_coils
        ]
        counts = [int(row["nncoil"]) for row in rows]
        axes[0].plot(
            counts,
            [100.0 * float(row["bohm_max_deviation"]) for row in rows],
            "o-",
            linewidth=2.1,
            color=COLORS[representation],
            label=LABELS[representation],
        )
        axes[1].plot(
            counts,
            [float(row["mean_density"]) / 1.0e17 for row in rows],
            "o-",
            linewidth=2.1,
            color=COLORS[representation],
            label=LABELS[representation],
        )
    axes[0].set(
        xlabel="Active coil count",
        ylabel="Maximum local deviation [%]",
        title="Best surrogate uniformity by coil count",
        xticks=range(min_coils, max_coils + 1),
    )
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="density threshold")
    axes[1].set(
        xlabel="Active coil count",
        ylabel=r"Mean density [$10^{17}$ m$^{-3}$]",
        title="Density feasibility",
        xticks=range(min_coils, max_coils + 1),
    )
    for ax in axes:
        ax.grid(alpha=0.24)
        ax.legend(frameon=False, fontsize=8)
    _save_figure(fig, out_dir / "coil_count_optimization_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), constrained_layout=True)
    for ax, representation in zip(axes, REPRESENTATIONS, strict=True):
        surrogate = surrogates[representation]
        _background(ax, surrogate)
        best = summaries[representation]["best"]
        count = int(best["nncoil"])
        for slot in range(count):
            size_key = f"coil_size_{slot + 1:02d}"
            size = float(best.get(size_key, best["llcoil"]))
            center_r = float(best[f"r_center_{slot + 1:02d}"])
            center_z = float(best[f"z_center_{slot + 1:02d}"])
            ax.add_patch(
                Rectangle(
                    (center_r - 0.5 * size, center_z - 0.5 * size),
                    size,
                    size,
                    facecolor="#D62728",
                    edgecolor="black",
                    linewidth=0.9,
                    zorder=5,
                )
            )
        ax.set_title(
            f"{LABELS[representation]} best: N={count}, "
            f"Dmax={100.0 * float(best['bohm_max_deviation']):.2f}%"
        )
    _save_figure(fig, out_dir / "best_coil_layout_dimension_vs_sdf")

    fig, ax = plt.subplots(figsize=(8.8, 5.0), constrained_layout=True)
    convergence_series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    global_trial_counts: dict[str, int] = {}
    for representation in REPRESENTATIONS:
        trials = [
            row
            for row in _read_csv(source_dirs[representation] / "cma_trials.csv")
            if min_coils <= int(row["nncoil"]) <= max_coils
        ]
        rank = np.asarray([float(row["rank"]) for row in trials])
        running = np.minimum.accumulate(rank)
        running[running >= 1000.0] = np.nan
        sample = np.unique(np.linspace(0, len(running) - 1, 1000, dtype=int))
        local = [
            row
            for row in _read_csv(source_dirs[representation] / "lbfgs_history.csv")
            if min_coils <= int(row["nncoil"]) <= max_coils
        ]
        local_feasible = np.asarray(
            [
                str(row["density_feasible"]).strip().lower() == "true"
                for row in local
            ],
            dtype=bool,
        )
        local_values = np.asarray(
            [float(row["bohm_max_deviation"]) for row in local], dtype=float
        )
        local_values[~local_feasible] = np.inf
        global_best = float(np.nanmin(running))
        local_running = np.minimum.accumulate(
            np.concatenate([[global_best], local_values])
        )[1:]
        local_sample = np.unique(
            np.linspace(0, len(local_running) - 1, min(500, len(local_running)), dtype=int)
        )
        x = np.concatenate(
            [
                sample + 1,
                len(running) + local_sample + 1,
            ]
        )
        y = np.concatenate(
            [
                100.0 * running[sample],
                100.0 * local_running[local_sample],
            ]
        )
        convergence_series[representation] = (x, y)
        global_trial_counts[representation] = len(running)

    comparison_end = max(float(x[-1]) for x, _ in convergence_series.values())
    for representation in REPRESENTATIONS:
        x, y = convergence_series[representation]
        if float(x[-1]) < comparison_end:
            x = np.concatenate([x, [comparison_end]])
            y = np.concatenate([y, [y[-1]]])
        ax.plot(
            x,
            y,
            linewidth=2.2,
            color=COLORS[representation],
            label=LABELS[representation],
        )
        selected = summaries[representation]["best"]
        ax.scatter(
            [comparison_end],
            [100.0 * float(selected["bohm_max_deviation"])],
            marker="X",
            s=90,
            color=COLORS[representation],
            edgecolor="white",
            linewidth=0.8,
            zorder=5,
            label=(
                f"{LABELS[representation]} selected "
                f"N={int(selected['nncoil'])}"
            ),
        )
    for representation in REPRESENTATIONS:
        global_trial_count = global_trial_counts[representation]
        ax.axvline(
            global_trial_count,
            color=COLORS[representation],
            linestyle="--",
            linewidth=1.0,
            alpha=0.65,
            label=f"{LABELS[representation]} global search ends",
        )
    ax.set(
        xlabel="Objective evaluation (global search, then L-BFGS closures)",
        ylabel="Best feasible maximum deviation [%]",
        title="Optimization convergence and final L-BFGS polish",
    )
    ax.grid(alpha=0.24)
    ax.legend(frameon=False)
    _save_figure(fig, out_dir / "optimization_convergence_dimension_vs_sdf")


def _report(
    out_dir: Path,
    run: Path,
    summaries: dict[str, dict[str, Any]],
    animation_metadata: dict[str, dict[str, Any]],
) -> None:
    dim = summaries["dimension"]["best"]
    sdf = summaries["union_sdf"]["best"]
    manifest = {
        "model_case": MODEL_CASE,
        "source_optimization_run": str(run),
        "assets": {
            "dimension_animation": "dimension/dimension_optimization_animation.gif",
            "sdf_animation": "union_sdf/union_sdf_optimization_animation.gif",
            "best_profile": "best_bohm_profile_dimension_vs_sdf.png",
            "coil_count": "coil_count_optimization_comparison.png",
            "layouts": "best_coil_layout_dimension_vs_sdf.png",
            "convergence": "optimization_convergence_dimension_vs_sdf.png",
        },
        "best": {"dimension": dim, "union_sdf": sdf},
        "animation": animation_metadata,
        "validation_status": "surrogate_only_pending_high_fidelity_icp",
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    improvement = 100.0 * (
        float(dim["bohm_max_deviation"]) - float(sdf["bohm_max_deviation"])
    ) / float(dim["bohm_max_deviation"])
    report = f"""# {MODEL_CASE}

ICP学会本番用の静止画・アニメーション一式。最新の寸法v4とSDF v4を、同じ密度閾値付きBohm最大局所偏差で比較する。

## アニメーション

| 表現 | GIF | 最終静止画 | 内容 |
|---|---|---|---|
| 寸法 | [GIF](dimension/dimension_optimization_animation.gif) | [PNG](dimension/dimension_conference_layout.png) / [PDF](dimension/dimension_conference_layout.pdf) / [SVG](dimension/dimension_conference_layout.svg) | 左: Bohm 1D、中央: Loss、右: 寸法配置 |
| SDF | [GIF](union_sdf/union_sdf_optimization_animation.gif) | [PNG](union_sdf/union_sdf_conference_layout.png) / [PDF](union_sdf/union_sdf_conference_layout.pdf) / [SVG](union_sdf/union_sdf_conference_layout.svg) | 左: Bohm 1D、中央: Loss、右: SDF生成配置 |

両動画とも全33,600 CMA-ES候補から探索全域を代表する299候補を抽出し、最終フレームはL-BFGS後のベスト候補を1.8秒保持する。Bohm縦軸は両モデルで共通固定である。

## 本番用比較図

- [ベストBohm 1D分布](best_bohm_profile_dimension_vs_sdf.png) / [PDF](best_bohm_profile_dimension_vs_sdf.pdf) / [SVG](best_bohm_profile_dimension_vs_sdf.svg)
- [コイル数別最適化結果](coil_count_optimization_comparison.png) / [PDF](coil_count_optimization_comparison.pdf) / [SVG](coil_count_optimization_comparison.svg)
- [ベストコイル配置](best_coil_layout_dimension_vs_sdf.png) / [PDF](best_coil_layout_dimension_vs_sdf.pdf) / [SVG](best_coil_layout_dimension_vs_sdf.svg)
- [最適化収束](optimization_convergence_dimension_vs_sdf.png) / [PDF](optimization_convergence_dimension_vs_sdf.pdf) / [SVG](optimization_convergence_dimension_vs_sdf.svg)
- [問題設定図](../../bohm_representation_comparison/icp_bohm_optimization_problem_setup.png)
- [Bohm目的関数](../../bohm_representation_comparison/icp_bohm_objective_definition.png)

## サロゲート段階の結果

| 表現 | ベストコイル数 | 最大局所偏差 | 平均密度 [m^-3] |
|---|---:|---:|---:|
| 寸法 | {int(dim['nncoil'])} | {100.0 * float(dim['bohm_max_deviation']):.2f}% | {float(dim['mean_density']):.4e} |
| SDF | {int(sdf['nncoil'])} | {100.0 * float(sdf['bohm_max_deviation']):.2f}% | {float(sdf['mean_density']):.4e} |

SDFの予測最大局所偏差は寸法版より{improvement:.1f}%低い。ただしSDFベストは可変高さを探索上限付近まで使用しており、共通高さ中心の教師分布外である。これはSDFが候補を表現できることを示すが、物理的優位性の確証ではない。ICP再解析前はサロゲート候補として提示する。

## 設定

- checkpoint: `icp_stage4_axisymmetric_dimension_v4` / `icp_stage4_axisymmetric_neumann_v4`
- coil count: 2--6
- optimizer: CMA-ES 4 restart x 35 generation x population 48 + L-BFGS
- wafer band: 10 layers
- radial objective: r=0--20、uniform-radius 200 bins
- density threshold: 1e17 m^-3
- [機械可読manifest](manifest.json)
- [元run](../../../../runs/icp_stage4_axisymmetric_representation_v4_bohm_optimization_v1/index.md)
"""
    (out_dir / "index.md").write_text(report, encoding="utf-8")


def main() -> int:
    args = _args()
    if args.model_label:
        LABELS["dimension"] = f"{args.model_label} dimension"
        LABELS["union_sdf"] = f"{args.model_label} SDF"
    run = args.run.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_count = 10 if args.smoke else int(args.frames)
    source_roots = {
        "dimension": (
            args.dimension_run.resolve() if args.dimension_run is not None else run
        ),
        "union_sdf": args.sdf_run.resolve() if args.sdf_run is not None else run,
    }
    source_dirs = {
        representation: source_roots[representation] / representation
        for representation in REPRESENTATIONS
    }
    summaries = {
        representation: json.loads(
            (source_dirs[representation] / "summary.json").read_text(encoding="utf-8")
        )
        for representation in REPRESENTATIONS
    }
    if args.fixed_coils is not None:
        for representation in REPRESENTATIONS:
            candidates = [
                row
                for row in _read_csv(
                    source_dirs[representation] / "best_by_coil_count.csv"
                )
                if int(row["nncoil"]) == int(args.fixed_coils)
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"expected one best row for {representation}, "
                    f"N={args.fixed_coils}; got {len(candidates)}"
                )
            summaries[representation]["best"] = dict(candidates[0])
    surrogates = {
        representation: _surrogate(representation, summaries[representation])
        for representation in REPRESENTATIONS
    }
    all_rows = {
        representation: [
            row
            for row in _read_csv(source_dirs[representation] / "cma_trials.csv")
            if int(row["nncoil"]) >= int(args.min_coils)
        ]
        for representation in REPRESENTATIONS
    }
    selected: dict[str, list[dict[str, Any]]] = {}
    display_x: dict[str, np.ndarray] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}
    for representation in REPRESENTATIONS:
        selected[representation], display_x[representation] = _select_candidates(
            all_rows[representation], summaries[representation], frame_count
        )
        metric = BohmMetrics(
            surrogates[representation],
            int(summaries[representation]["radial_bins"]),
            radial_min=float(summaries[representation]["objective_radial_range"][0]),
            radial_max=float(summaries[representation]["objective_radial_range"][1]),
            radial_binning=str(summaries[representation]["radial_binning"]),
        )
        predictions[representation] = _predict_selected(
            representation,
            surrogates[representation],
            metric,
            selected[representation],
            batch_size=int(args.batch_size),
        )
        np.savez_compressed(
            out_dir / f"{representation}_animation_profiles.npz",
            display_x=display_x[representation],
            **predictions[representation],
        )
        _write_csv(
            out_dir / f"{representation}_animation_candidates.csv",
            selected[representation],
        )
    if float(args.profile_deviation_limit_percent) <= 0.0:
        raise ValueError("--profile-deviation-limit-percent must be positive")
    metadata = {
        representation: _animation(
            representation=representation,
            surrogate=surrogates[representation],
            summary=summaries[representation],
            all_rows=all_rows[representation],
            rows=selected[representation],
            display_x=display_x[representation],
            prediction=predictions[representation],
            out_dir=out_dir,
            profile_deviation_limit_percent=float(
                args.profile_deviation_limit_percent
            ),
            fps=float(args.fps),
            dpi=int(args.dpi),
        )
        for representation in REPRESENTATIONS
    }
    _comparison_assets(
        source_dirs,
        out_dir,
        summaries,
        surrogates,
        min_coils=int(args.min_coils),
        max_coils=6,
    )
    _report(out_dir, run, summaries, metadata)
    print(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
