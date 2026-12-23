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


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import BohmMetrics
from experiments.icp_stage4.scripts.optimize_bohm_flux_sdf_hierarchical_layout_v1 import (
    _predict as _predict_sdf,
)
from experiments.icp_stage4.scripts.optimize_regular_layout_representation_v1 import RepresentationSurrogate
from experiments.icp_stage4.scripts.optimize_response_inventory_sdf_density import Bounds
from plasma_surrogate.core.config import read_config

Profile = tuple[np.ndarray, np.ndarray, np.ndarray]
LABELS = {"dimension": "Dimension model", "union_sdf_source": "SDF model"}
COLORS = {"dimension": "#0072B2", "union_sdf_source": "#D55E00"}
CHECKPOINT = ("run_dir", "model_id", "effective_seed", "weights_sha256")
OBJECTIVE = ("objective_radial_range", "radial_bins", "radial_binning", "wafer_layers", "density_threshold")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension-result", type=Path, required=True)
    parser.add_argument("--sdf-result", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def select_feasible(rows: list[dict], density_threshold: float) -> dict:
    """Only compare feasible designs, preserving the optimizer's order on ties."""
    if not np.isfinite(density_threshold) or density_threshold <= 0:
        raise ValueError("density_threshold must be positive and finite")
    feasible = []
    for row in rows:
        density = float(row["mean_density"])
        deviation = float(row["bohm_max_deviation"])
        if not np.isfinite([density, deviation]).all() or deviation < 0:
            raise ValueError("Invalid mean_density or bohm_max_deviation in optimization summary")
        if row["density_feasible"] is not bool(density >= density_threshold):
            raise ValueError("density_feasible disagrees with mean_density and density_threshold")
        if row["density_feasible"]:
            feasible.append(row)
    if not feasible:
        raise ValueError("No feasible design satisfies density_threshold")
    return min(feasible, key=lambda row: float(row["bohm_max_deviation"]))


def _restore(summary: dict, representation: str) -> RepresentationSurrogate:
    run = Path(summary["run_dir"]).resolve()
    cfg = read_config(run / "resolved_config.yaml")
    surrogate = RepresentationSurrogate(
        representation=representation, model_id=summary["model_id"], run_dir=run,
        dataset_root=Path(cfg["dataset"]["root"]), protocol="structure_holdout",
        wafer_layers=summary["wafer_layers"],
    )
    for key in ("model_id", "effective_seed", "weights_sha256"):
        if summary[key] != surrogate.checkpoint[key]:
            raise ValueError(f"{representation} checkpoint {key} differs from the optimization summary in {run}")
    return surrogate


def _dimension_fields(surrogate: RepresentationSurrogate, best: dict) -> dict[str, torch.Tensor]:
    decoded = {
        name: torch.tensor([best[name]], dtype=torch.float32, device=surrogate.device)
        for name in ("llcoil", "rrc", "rrce", "zzc", "pp", "pp0")
    }
    return surrogate.predict(decoded, count=best["nncoil"])[0]


def _sdf_fields(surrogate: RepresentationSurrogate, summary: dict, best: dict, result: Path):
    count = best["nncoil"]
    path = result / f"coil_{count}" / f"seed_{best['seed']}" / "best_vector.npy"
    vector = np.load(path, allow_pickle=False)
    if vector.shape != (count + 5,) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid {count}-coil design vector in {path}")
    settings = argparse.Namespace(
        center_parameterization=summary["center_parameterization"],
        trust_fraction=summary["trust_fraction"], max_height_offset=summary["max_height_offset"],
    )
    if settings.center_parameterization not in ("spacing_modes", "direct_ordered"):
        raise ValueError(f"Unsupported center_parameterization: {settings.center_parameterization}")
    if (not 0 <= settings.trust_fraction <= 1
            or not np.isfinite(settings.max_height_offset) or settings.max_height_offset < 0):
        raise ValueError("Invalid trust_fraction or max_height_offset")
    design = torch.as_tensor(vector, dtype=torch.float32, device=surrogate.device)[None]
    return _predict_sdf(surrogate, design, count=count, args=settings, bounds=Bounds())[0]


def _profiles(
    surrogate: RepresentationSurrogate, fields: dict[str, torch.Tensor], summary: dict, best: dict,
) -> tuple[Profile, Profile]:
    lower, upper = summary["objective_radial_range"]
    objective = BohmMetrics(surrogate, summary["radial_bins"], lower, upper, summary["radial_binning"])
    values = objective(fields)
    density = float(values["mean_density"][0])
    if not np.isfinite(density) or density < summary["density_threshold"]:
        raise ValueError(f"Replayed {surrogate.representation} design fails density_threshold")
    # The optimizer stores float32 measurements. Compare at the same precision.
    for key, saved in (("mean_density", "mean_density"), ("max_deviation", "bohm_max_deviation")):
        actual = values[key][0]
        reference = actual.new_tensor(best[saved])
        torch.testing.assert_close(actual, reference, msg=f"Replayed {saved}={float(actual)} differs from {best[saved]}")

    # Keep the native cell-centre samples and normalize by their annular weights.
    selected = objective.selected_mask
    radius = surrogate.radial_np[selected.cpu().numpy()].astype(np.float64)
    flux = values["local_flux"][0].cpu().numpy().astype(np.float64)
    weights = surrogate.radial_weights[selected].cpu().numpy().astype(np.float64)
    mean = np.average(flux, weights=weights)
    if lower == 0.0 and radius[0] > 0.0:
        # The symmetry sample does not contribute a second time to the area integral.
        radius = np.r_[0.0, radius]
        flux = np.r_[flux[0], flux]

    # Equal-area bins span the profile through the last valid cell centre.
    area = BohmMetrics(surrogate, 128, lower, radius[-1], "equal_area")
    binned = area(fields)
    area_flux = binned["bin_flux"][0].cpu().numpy().astype(np.float64)
    normalized = area_flux / float(binned["mean_flux"][0])
    if not np.isfinite(normalized).all():
        raise ValueError("Cannot normalize a nonfinite equal-area profile")
    return (radius, flux, flux / mean), (area.radial_centers, area_flux, normalized)


def _write_csv(path: Path, profiles: dict[str, Profile]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("representation", "radius", "bohm_flux", "normalized_bohm_flux"))
        for name, profile in profiles.items():
            writer.writerows((name, *row) for row in zip(*profile, strict=True))


def _save(fig, folder: Path, stem: str, dpi: int = 320) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=dpi)
    fig.savefig(folder / f"{stem}.svg")
    plt.close(fig)


def _plot(
    folder: Path, profiles: dict[str, Profile], lower: float, upper: float, valid_max: float | None = None,
) -> None:
    comparison, axes = plt.subplots(1, 2, figsize=(15.5, 5.3), constrained_layout=True)
    specs = (
        (1, r"$\Gamma_B$ [m$^{-2}$ s$^{-1}$]", "physical"),
        (2, r"$\Gamma_B/\langle\Gamma_B\rangle$", "normalized"),
    )
    for index, ylabel, suffix in specs:
        fig, single = plt.subplots(figsize=(9.2, 5.5), constrained_layout=True)
        for axis in (single, axes[index - 1]):
            for name, profile in profiles.items():
                axis.plot(profile[0], profile[index], lw=2.2, color=COLORS[name], label=LABELS[name])
            if index == 2:
                axis.axhline(1.0, color="black", ls="--", lw=1.2, label="perfectly uniform")
            if valid_max is not None and valid_max < upper:
                axis.axvspan(valid_max, upper, color="#B0B0B0", alpha=0.22, label="outside wafer/plasma evaluation")
            axis.set(xlim=(lower, upper), xlabel="radius r [cm]", ylabel=ylabel)
            axis.set_xticks(np.linspace(lower, upper, 6))
            axis.grid(alpha=0.25)
            axis.legend()
        _save(fig, folder, f"best_1d_bohm_profile_overlay_{suffix}_highres")
    _save(comparison, folder, "best_1d_bohm_profile_comparison_highres")


def _plot_percent_error(folder: Path, profiles: dict[str, Profile], lower: float, upper: float) -> None:
    """Show native-grid deviations on both the fixed ±20% frame and the full range."""
    stem = f"best_1d_bohm_profile_deviation_percent_r{lower:g}_{upper:g}"
    deviations = {name: 100.0 * (profile[2] - 1.0) for name, profile in profiles.items()}
    with (folder / f"{stem}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("representation", "radius", "deviation_from_mean_percent"))
        for name, values in deviations.items():
            writer.writerows((name, r, value) for r, value in zip(profiles[name][0], values, strict=True))

    all_values = np.concatenate(list(deviations.values()))
    full_min = 50.0 * np.floor((all_values.min() - 5.0) / 50.0)
    full_max = 50.0 * np.ceil((all_values.max() + 5.0) / 50.0)
    for suffix, bottom, top, step in (("", -20, 20, 10), ("_fullrange", full_min, full_max, 50)):
        fig, axis = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
        ranges = []
        for name, values in deviations.items():
            radius = profiles[name][0]
            axis.plot(radius, values, lw=2.2, color=COLORS[name], label=LABELS[name])
            outside = (values < bottom) | (values > top)
            if np.any(outside):
                axis.scatter(radius[outside], np.clip(values[outside], bottom, top),
                             marker="^", s=22, color=COLORS[name], edgecolor="white", linewidth=0.35, zorder=4)
            ranges.append(f"{LABELS[name]} {values.min():+.1f}% to {values.max():+.1f}%")
        axis.axhline(0.0, color="black", ls="--", lw=1.2, label="area-weighted mean")
        axis.set(xlim=(lower, upper), ylim=(bottom, top), xlabel="radius r [cm]", ylabel="deviation from mean [%]")
        axis.set_xticks(np.arange(lower, upper + 0.01, 5.0))
        axis.set_yticks(np.arange(bottom, top + 0.1, step))
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right" if suffix else "lower right")
        if not suffix:
            axis.text(0.012, 0.975, "Values outside +/-20% are clipped at the frame\n" + " | ".join(ranges),
                      transform=axis.transAxes, va="top", ha="left", fontsize=9,
                      bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#BBBBBB"})
        _save(fig, folder, stem + suffix, dpi=360)


def main() -> int:
    args = _args()
    out = args.out_dir.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a new profile output directory: {out}")
    dimension = json.loads((args.dimension_result / "summary.json").read_text(encoding="utf-8"))
    sdf = json.loads((args.sdf_result / "summary.json").read_text(encoding="utf-8"))
    if dimension["representation"] != "dimension":
        raise ValueError("--dimension-result must point to a dimension optimization")
    for key in OBJECTIVE:
        if dimension[key] != sdf[key]:
            raise ValueError(f"Cannot compare different {key} settings")
    lower, upper = dimension["objective_radial_range"]
    if not np.isfinite([lower, upper]).all() or not 0 <= lower < upper:
        raise ValueError("Invalid objective_radial_range in cm")
    for key in ("wafer_layers", "radial_bins"):
        if type(dimension[key]) is not int or dimension[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    dim_best = select_feasible([dimension["best"]], dimension["density_threshold"])
    sdf_best = select_feasible(sdf["best"], sdf["density_threshold"])
    dim_model = _restore(dimension, "dimension")
    sdf_model = _restore(sdf, "union_sdf")
    if not (np.array_equal(dim_model.r_np, sdf_model.r_np)
            and np.array_equal(dim_model.z_np, sdf_model.z_np)
            and np.array_equal(dim_model.selector_np, sdf_model.selector_np)):
        raise ValueError("Dimension and SDF wafer bands or coordinates differ")

    profiles, area_profiles = {}, {}
    with torch.no_grad():
        profiles["dimension"], area_profiles["dimension"] = _profiles(
            dim_model, _dimension_fields(dim_model, dim_best), dimension, dim_best,
        )
        profiles["union_sdf_source"], area_profiles["union_sdf_source"] = _profiles(
            sdf_model, _sdf_fields(sdf_model, sdf, sdf_best, args.sdf_result), sdf, sdf_best,
        )

    valid_max = float(profiles["dimension"][0][-1])
    area_dir = out / "area128"
    out.mkdir(parents=True)
    area_dir.mkdir()
    _write_csv(out / "best_1d_bohm_profiles_full_grid.csv", profiles)
    _write_csv(area_dir / "best_1d_bohm_profiles_area128.csv", area_profiles)
    _plot(out, profiles, lower, upper, valid_max)
    _plot(area_dir, area_profiles, lower, valid_max)
    _plot_percent_error(out, profiles, lower, upper)
    metadata = {
        **{key: dimension[key] for key in OBJECTIVE},
        "radius_unit": "cm",
        "dimension": {
            **{key: dimension[key] for key in (*CHECKPOINT, "optimizer_seed")},
            "result": str(args.dimension_result.resolve()),
        },
        "sdf": {
            **{key: sdf[key] for key in (*CHECKPOINT, "center_parameterization", "max_height_offset", "trust_fraction")},
            "result": str(args.sdf_result.resolve()),
            "optimizer_seed": sdf_best["seed"],
        },
        "display_radial_range": [lower, upper],
        "valid_wafer_profile_range": [lower, valid_max],
        "full_grid_radial_centres": [float(dim_model.r_np.min()), float(dim_model.r_np.max())],
        "axis_value_at_r0": "reconstructed from first cell centre using axisymmetric zero-gradient boundary" if lower == 0 else None,
        "dimension_active_coils": dim_best["nncoil"],
        "sdf_active_coils": sdf_best["nncoil"],
        "area_binned_points": 128,
        "source": "full surrogate-grid wafer-band profile with no interpolation",
    }
    for key, name in (("dimension", "dimension"), ("sdf", "union_sdf_source")):
        metadata[f"{key}_points"] = len(profiles[name][0])
        metadata[f"{key}_full_grid_max_deviation"] = float(np.max(np.abs(profiles[name][2] - 1.0)))
        metadata[f"{key}_area128_max_deviation"] = float(np.max(np.abs(area_profiles[name][2] - 1.0)))
    payload = json.dumps(metadata, indent=2, allow_nan=False)
    (out / "metadata.json").write_text(payload, encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
