"""Re-infer and plot full-grid wafer Bohm profiles for the best dimension/SDF designs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import (  # noqa: E402
    ARGON_ION_MASS,
    BohmMetrics,
    E_CHARGE,
)
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_hierarchical_layout_v1 import (  # noqa: E402
    _predict as _predict_sdf,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import (  # noqa: E402
    DEFAULT_RUNS,
    RepresentationSurrogate,
)
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import (  # noqa: E402
    Bounds,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dimension-result",
        type=Path,
        default=Path("runs/icp_stage4_bohm_flux_dimension_r0_15_n2_6_v2/dimension"),
    )
    parser.add_argument(
        "--sdf-run",
        type=Path,
        default=Path("runs/icp_stage4_nested_sdf_source_v2"),
    )
    parser.add_argument(
        "--sdf-result",
        type=Path,
        default=Path("runs/icp_stage4_nested_sdf_source_v2/nested_bohm_opt_r0_15_v1"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/icp_stage4_nested_sdf_source_v2/dimension_vs_sdf_best_1d_profile_highres"),
    )
    parser.add_argument("--radial-min", type=float, default=0.0)
    parser.add_argument("--radial-max", type=float, default=30.0)
    parser.add_argument("--wafer-layers", type=int, default=10)
    return parser.parse_args()


def _decoded(best: dict[str, object], device: torch.device) -> dict[str, torch.Tensor]:
    names = ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
    return {
        name: torch.tensor([float(best[name])], dtype=torch.float32, device=device)
        for name in names
    }


def _full_grid_profile(
    surrogate: RepresentationSurrogate,
    fields: dict[str, torch.Tensor],
    *,
    radial_min: float,
    radial_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ni = torch.clamp(fields["ni"], min=1.0e8)
    te = torch.clamp(fields["Te"], min=0.05)
    bohm = ni * torch.sqrt(te * (E_CHARGE / ARGON_ION_MASS))
    selector = surrogate.selector[None]
    columns = torch.sum(torch.where(selector, bohm, torch.zeros_like(bohm)), dim=1)
    columns = columns[:, surrogate.profile_columns] / surrogate.profile_counts[None]
    radius = surrogate.radial_np.astype(np.float64)
    selected = (radius >= float(radial_min)) & (radius <= float(radial_max))
    flux = columns[0].detach().cpu().numpy().astype(np.float64)[selected]
    weights = surrogate.radial_weights.detach().cpu().numpy().astype(np.float64)[selected]
    mean_flux = float(np.sum(weights * flux) / np.sum(weights))
    selected_radius = radius[selected]
    # The finite-volume grid is cell-centred (first centre: r=0.025). At the
    # axisymmetric boundary, d(field)/dr=0, so expose r=0 using the first-cell
    # value instead of visually omitting the axis.
    if selected_radius.size and float(radial_min) <= 0.0 and selected_radius[0] > 0.0:
        selected_radius = np.concatenate(([0.0], selected_radius))
        flux = np.concatenate(([flux[0]], flux))
    return selected_radius, flux, flux / mean_flux


def _write_csv(path: Path, profiles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("representation", "radius", "bohm_flux", "normalized_bohm_flux"),
        )
        writer.writeheader()
        for representation, (radius, flux, normalized) in profiles.items():
            for r_value, flux_value, normalized_value in zip(radius, flux, normalized):
                writer.writerow(
                    {
                        "representation": representation,
                        "radius": float(r_value),
                        "bohm_flux": float(flux_value),
                        "normalized_bohm_flux": float(normalized_value),
                    }
                )


def _area_binned_profile(
    surrogate: RepresentationSurrogate,
    fields: dict[str, torch.Tensor],
    *,
    radial_min: float,
    radial_max: float,
    bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    metric = BohmMetrics(surrogate, bins, radial_min=radial_min, radial_max=radial_max)
    values = metric(fields)
    flux = values["bin_flux"][0].detach().cpu().numpy().astype(np.float64)
    mean_flux = float(values["mean_flux"][0].detach().cpu())
    return metric.radial_centers.astype(np.float64), flux, flux / mean_flux


def _plot(
    out_dir: Path,
    profiles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    radial_min: float,
    radial_max: float,
    valid_radial_max: float | None = None,
) -> None:
    colors = {"dimension": "#0072B2", "union_sdf_source": "#D55E00"}
    labels = {"dimension": "Dimension model", "union_sdf_source": "SDF model"}
    specs = (
        (1, r"$\Gamma_B$ [m$^{-2}$ s$^{-1}$]", "best_1d_bohm_profile_overlay_physical_highres"),
        (2, r"$\Gamma_B/\langle\Gamma_B\rangle$", "best_1d_bohm_profile_overlay_normalized_highres"),
    )
    for value_index, ylabel, stem in specs:
        fig, axis = plt.subplots(figsize=(9.2, 5.5), constrained_layout=True)
        for name, values in profiles.items():
            axis.plot(values[0], values[value_index], lw=2.2, color=colors[name], label=labels[name])
        if value_index == 2:
            axis.axhline(1.0, color="black", ls="--", lw=1.2, label="perfectly uniform")
        if valid_radial_max is not None and valid_radial_max < radial_max:
            axis.axvspan(
                valid_radial_max,
                radial_max,
                color="#B0B0B0",
                alpha=0.22,
                label="outside wafer/plasma evaluation",
            )
        axis.set(xlim=(radial_min, radial_max), xlabel="radius r", ylabel=ylabel)
        axis.set_xticks(np.linspace(radial_min, radial_max, 6))
        axis.grid(alpha=0.25)
        axis.legend()
        fig.savefig(out_dir / f"{stem}.png", dpi=320)
        fig.savefig(out_dir / f"{stem}.svg")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.3), constrained_layout=True)
    for name, values in profiles.items():
        axes[0].plot(values[0], values[1], lw=2.1, color=colors[name], label=labels[name])
        axes[1].plot(values[0], values[2], lw=2.1, color=colors[name], label=labels[name])
    axes[1].axhline(1.0, color="black", ls="--", lw=1.2, label="perfectly uniform")
    if valid_radial_max is not None and valid_radial_max < radial_max:
        for axis in axes:
            axis.axvspan(
                valid_radial_max,
                radial_max,
                color="#B0B0B0",
                alpha=0.22,
                label="outside wafer/plasma evaluation",
            )
    axes[0].set(ylabel=r"$\Gamma_B$ [m$^{-2}$ s$^{-1}$]")
    axes[1].set(ylabel=r"$\Gamma_B/\langle\Gamma_B\rangle$")
    for axis in axes:
        axis.set(xlim=(radial_min, radial_max), xlabel="radius r")
        axis.set_xticks(np.linspace(radial_min, radial_max, 6))
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(out_dir / "best_1d_bohm_profile_comparison_highres.png", dpi=320)
    fig.savefig(out_dir / "best_1d_bohm_profile_comparison_highres.svg")
    plt.close(fig)


def _plot_percent_error(
    out_dir: Path,
    profiles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    radial_max: float,
) -> None:
    """Plot native-grid deviation with the requested fixed presentation axes."""

    colors = {"dimension": "#0072B2", "union_sdf_source": "#D55E00"}
    labels = {"dimension": "Dimension model", "union_sdf_source": "SDF model"}
    rows: list[dict[str, float | str]] = []
    fig, axis = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
    ranges = []
    limit = 20.0
    for name, (radius, _, normalized) in profiles.items():
        deviation = 100.0 * (normalized - 1.0)
        axis.plot(radius, deviation, lw=2.2, color=colors[name], label=labels[name])
        outside = np.abs(deviation) > limit
        if np.any(outside):
            axis.scatter(
                radius[outside],
                np.clip(deviation[outside], -limit, limit),
                marker="^",
                s=22,
                color=colors[name],
                edgecolor="white",
                linewidth=0.35,
                zorder=4,
            )
        ranges.append(f"{labels[name]}: {deviation.min():+.1f}% to {deviation.max():+.1f}%")
        rows.extend(
            {
                "representation": name,
                "radius": float(r_value),
                "deviation_from_mean_percent": float(error_value),
            }
            for r_value, error_value in zip(radius, deviation)
        )
    axis.axhline(0.0, color="black", ls="--", lw=1.2, label="area-weighted mean")
    axis.set(
        xlim=(0.0, radial_max),
        ylim=(-limit, limit),
        xlabel="radius r",
        ylabel="deviation from mean [%]",
    )
    axis.set_xticks(np.arange(0.0, radial_max + 0.01, 5.0))
    axis.set_yticks(np.arange(-20.0, 20.1, 10.0))
    axis.grid(alpha=0.25)
    axis.legend(loc="lower right")
    axis.text(
        0.012,
        0.975,
        "Values outside +/-20% are clipped at the frame\n" + " | ".join(ranges),
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#BBBBBB"},
    )
    fig.savefig(out_dir / "best_1d_bohm_profile_deviation_percent_r0_20.png", dpi=360)
    fig.savefig(out_dir / "best_1d_bohm_profile_deviation_percent_r0_20.svg")
    plt.close(fig)

    with (out_dir / "best_1d_bohm_profile_deviation_percent_r0_20.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("representation", "radius", "deviation_from_mean_percent"),
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_percent_error_full_range(
    out_dir: Path,
    profiles: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    radial_max: float,
) -> None:
    """Plot all radial deviations without clipping the axis-near response."""

    colors = {"dimension": "#0072B2", "union_sdf_source": "#D55E00"}
    labels = {"dimension": "Dimension model", "union_sdf_source": "SDF model"}
    deviations = {
        name: 100.0 * (values[2] - 1.0) for name, values in profiles.items()
    }
    data_min = min(float(values.min()) for values in deviations.values())
    data_max = max(float(values.max()) for values in deviations.values())
    tick_step = 50.0
    y_min = tick_step * np.floor((data_min - 5.0) / tick_step)
    y_max = tick_step * np.ceil((data_max + 5.0) / tick_step)

    fig, axis = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
    for name, (radius, _, _) in profiles.items():
        axis.plot(
            radius,
            deviations[name],
            lw=2.2,
            color=colors[name],
            label=labels[name],
        )
    axis.axhline(0.0, color="black", ls="--", lw=1.2, label="area-weighted mean")
    axis.set(
        xlim=(0.0, radial_max),
        ylim=(y_min, y_max),
        xlabel="radius r",
        ylabel="deviation from mean [%]",
    )
    axis.set_xticks(np.arange(0.0, radial_max + 0.01, 5.0))
    axis.set_yticks(np.arange(y_min, y_max + 0.1, tick_step))
    axis.grid(alpha=0.25)
    axis.legend(loc="upper right")
    fig.savefig(out_dir / "best_1d_bohm_profile_deviation_percent_r0_20_fullrange.png", dpi=360)
    fig.savefig(out_dir / "best_1d_bohm_profile_deviation_percent_r0_20_fullrange.svg")
    plt.close(fig)


def main() -> int:
    args = _args()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sdf_config = yaml.safe_load((args.sdf_run / "resolved_config.yaml").read_text(encoding="utf-8"))
    dataset_root = Path(sdf_config["dataset"]["root"]).resolve()

    dimension_summary = json.loads((args.dimension_result / "summary.json").read_text(encoding="utf-8"))
    dimension_best = dict(dimension_summary["best"])
    dimension_count = int(dimension_best["nncoil"])
    dimension_surrogate = RepresentationSurrogate(
        representation="dimension",
        run_dir=DEFAULT_RUNS["dimension"].resolve(),
        dataset_root=dataset_root,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
    )
    with torch.no_grad():
        dimension_fields, _, _ = dimension_surrogate.predict(
            _decoded(dimension_best, dimension_surrogate.device), count=dimension_count
        )

    best_rows = []
    with (args.sdf_result / "best_by_coil_count.csv").open(encoding="utf-8", newline="") as handle:
        best_rows = list(csv.DictReader(handle))
    sdf_best = min(best_rows, key=lambda row: float(row["bohm_max_deviation"]))
    sdf_count = int(float(sdf_best["nncoil"]))
    sdf_seed = int(float(sdf_best["seed"]))
    sdf_vector = np.load(args.sdf_result / f"coil_{sdf_count}" / f"seed_{sdf_seed}" / "best_vector.npy")
    sdf_surrogate = RepresentationSurrogate(
        representation="union_sdf",
        run_dir=args.sdf_run.resolve(),
        dataset_root=dataset_root,
        protocol="structure_holdout",
        wafer_layers=int(args.wafer_layers),
    )
    sdf_summary_path = args.sdf_result / "summary.json"
    sdf_summary = json.loads(sdf_summary_path.read_text(encoding="utf-8")) if sdf_summary_path.exists() else {}
    predict_args = argparse.Namespace(
        trust_fraction=0.25,
        max_height_offset=0.0,
        center_parameterization=sdf_summary.get("center_parameterization", "spacing_modes"),
    )
    with torch.no_grad():
        sdf_fields, _, _, _, _ = _predict_sdf(
            sdf_surrogate,
            torch.as_tensor(sdf_vector, dtype=torch.float32, device=sdf_surrogate.device).reshape(1, -1),
            count=sdf_count,
            args=predict_args,
            bounds=Bounds(),
        )

    profiles = {
        "dimension": _full_grid_profile(
            dimension_surrogate,
            dimension_fields,
            radial_min=args.radial_min,
            radial_max=args.radial_max,
        ),
        "union_sdf_source": _full_grid_profile(
            sdf_surrogate,
            sdf_fields,
            radial_min=args.radial_min,
            radial_max=args.radial_max,
        ),
    }
    _write_csv(out_dir / "best_1d_bohm_profiles_full_grid.csv", profiles)
    valid_radial_max = min(
        float(dimension_surrogate.radial_np.max()),
        float(sdf_surrogate.radial_np.max()),
    )
    grid_edge_max = min(
        float(dimension_surrogate.r.max() + 0.5 * dimension_surrogate.dr),
        float(sdf_surrogate.r.max() + 0.5 * sdf_surrogate.dr),
    )
    display_radial_max = min(float(args.radial_max), grid_edge_max)
    _plot(
        out_dir,
        profiles,
        radial_min=args.radial_min,
        radial_max=display_radial_max,
        valid_radial_max=valid_radial_max,
    )
    _plot_percent_error(out_dir, profiles, radial_max=20.0)
    _plot_percent_error_full_range(out_dir, profiles, radial_max=20.0)
    area_dir = out_dir / "area128"
    area_dir.mkdir(parents=True, exist_ok=True)
    area_profiles = {
        "dimension": _area_binned_profile(
            dimension_surrogate,
            dimension_fields,
            radial_min=args.radial_min,
            radial_max=valid_radial_max,
            bins=128,
        ),
        "union_sdf_source": _area_binned_profile(
            sdf_surrogate,
            sdf_fields,
            radial_min=args.radial_min,
            radial_max=valid_radial_max,
            bins=128,
        ),
    }
    _write_csv(area_dir / "best_1d_bohm_profiles_area128.csv", area_profiles)
    _plot(area_dir, area_profiles, radial_min=args.radial_min, radial_max=valid_radial_max)
    metadata = {
        "display_radial_range": [float(args.radial_min), display_radial_max],
        "valid_wafer_profile_range": [float(args.radial_min), valid_radial_max],
        "full_grid_radial_centres": [
            float(sdf_surrogate.r.min()),
            float(sdf_surrogate.r.max()),
        ],
        "axis_value_at_r0": "reconstructed from first cell centre using axisymmetric zero-gradient boundary",
        "dimension_active_coils": dimension_count,
        "sdf_active_coils": sdf_count,
        "dimension_points": int(len(profiles["dimension"][0])),
        "sdf_points": int(len(profiles["union_sdf_source"][0])),
        "area_binned_points": 128,
        "dimension_full_grid_max_deviation": float(np.max(np.abs(profiles["dimension"][2] - 1.0))),
        "sdf_full_grid_max_deviation": float(np.max(np.abs(profiles["union_sdf_source"][2] - 1.0))),
        "dimension_area128_max_deviation": float(np.max(np.abs(area_profiles["dimension"][2] - 1.0))),
        "sdf_area128_max_deviation": float(np.max(np.abs(area_profiles["union_sdf_source"][2] - 1.0))),
        "source": "full surrogate-grid wafer-band profile; no interpolation",
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
