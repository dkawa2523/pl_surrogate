"""Compare a dimension optimum with a flexible-geometry SDF optimum."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension-dir", type=Path, required=True)
    parser.add_argument("--sdf-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    inputs = {
        "dimension": args.dimension_dir,
        "flexible_sdf": args.sdf_dir,
    }
    summaries = {
        name: json.loads((path / "summary.json").read_text(encoding="utf-8"))
        for name, path in inputs.items()
    }
    radial_contracts = {
        (
            tuple(float(value) for value in summary["objective_radial_range"]),
            int(summary["radial_bins"]),
            str(summary["radial_binning"]),
        )
        for summary in summaries.values()
    }
    if len(radial_contracts) != 1:
        raise ValueError("dimension and SDF runs do not share one radial objective contract")
    profiles = {
        name: _rows(path / "best_wafer_bohm_profile.csv")
        for name, path in inputs.items()
    }
    if len(profiles["dimension"]) != len(profiles["flexible_sdf"]):
        raise ValueError("profile lengths do not match")

    profile_rows: list[dict[str, object]] = []
    for dimension, sdf in zip(profiles["dimension"], profiles["flexible_sdf"]):
        radius = float(dimension["radius"])
        if abs(radius - float(sdf["radius"])) > 1.0e-8:
            raise ValueError("radial grids do not match")
        dimension_normalized = float(dimension["normalized_bohm_flux"])
        sdf_normalized = float(sdf["normalized_bohm_flux"])
        profile_rows.append(
            {
                "radius": radius,
                "dimension_bohm_flux": float(dimension["bohm_flux"]),
                "dimension_normalized": dimension_normalized,
                "dimension_deviation_percent": 100.0 * (dimension_normalized - 1.0),
                "flexible_sdf_bohm_flux": float(sdf["bohm_flux"]),
                "flexible_sdf_normalized": sdf_normalized,
                "flexible_sdf_deviation_percent": 100.0 * (sdf_normalized - 1.0),
            }
        )
    _write(args.out_dir / "best_1d_bohm_profile_comparison.csv", profile_rows)

    colors = {"dimension": "#0072B2", "flexible_sdf": "#D55E00"}
    labels = {
        "dimension": "Dimension model",
        "flexible_sdf": "Flexible SDF model",
    }
    figure, axis = plt.subplots(figsize=(8.8, 5.3), constrained_layout=True)
    for name in inputs:
        axis.plot(
            [float(row["radius"]) for row in profile_rows],
            [float(row[f"{name}_deviation_percent"]) for row in profile_rows],
            linewidth=2.6,
            color=colors[name],
            label=labels[name],
        )
    axis.axhline(
        0.0,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="area-weighted mean",
    )
    axis.set(
        title="Best-candidate wafer Bohm-flux uniformity",
        xlabel="radius r [cm]",
        ylabel="Deviation from area-weighted mean [%]",
        xlim=tuple(next(iter(radial_contracts))[0]),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(args.out_dir / "best_1d_bohm_profile_overlay.png", dpi=220)
    figure.savefig(args.out_dir / "best_1d_bohm_profile_overlay.svg")
    plt.close(figure)

    count_rows: list[dict[str, object]] = []
    count_data = {
        name: {int(float(row["nncoil"])): row for row in _rows(path / "best_by_coil_count.csv")}
        for name, path in inputs.items()
    }
    for count in sorted(set(count_data["dimension"]) & set(count_data["flexible_sdf"])):
        for name in inputs:
            row = count_data[name][count]
            count_rows.append(
                {
                    "representation": name,
                    "nncoil": count,
                    "bohm_max_deviation": float(row["bohm_max_deviation"]),
                    "mean_density": float(row["mean_density"]),
                    "height_span": float(row["height_span"]),
                    "size_span": float(row.get("size_span") or 0.0),
                }
            )
    _write(args.out_dir / "best_by_coil_count_comparison.csv", count_rows)

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)
    for name in inputs:
        rows = [row for row in count_rows if row["representation"] == name]
        counts = [int(row["nncoil"]) for row in rows]
        axes[0].plot(
            counts,
            [100.0 * float(row["bohm_max_deviation"]) for row in rows],
            "o-",
            linewidth=2.2,
            color=colors[name],
            label=labels[name],
        )
        axes[1].plot(
            counts,
            [float(row["mean_density"]) / 1.0e17 for row in rows],
            "o-",
            linewidth=2.2,
            color=colors[name],
            label=labels[name],
        )
    axes[0].set(
        title="Best uniformity by exact coil count",
        xlabel="coil count",
        ylabel="Maximum local deviation [%]",
    )
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1.2)
    axes[1].set(
        title="Density constraint",
        xlabel="coil count",
        ylabel=r"Mean density [$10^{17}$ m$^{-3}$]",
    )
    for axis in axes:
        axis.set_xticks(sorted(count_data["dimension"]))
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(args.out_dir / "coil_count_comparison.png", dpi=210)
    figure.savefig(args.out_dir / "coil_count_comparison.svg")
    plt.close(figure)

    summary_rows = []
    for name in inputs:
        best = summaries[name]["best"]
        summary_rows.append(
            {
                "representation": name,
                "nncoil": int(best["nncoil"]),
                "bohm_max_deviation": float(best["bohm_max_deviation"]),
                "mean_density": float(best["mean_density"]),
                "height_span": float(best["height_span"]),
                "size_span": float(best.get("size_span", 0.0)),
            }
        )
    _write(args.out_dir / "comparison_summary.csv", summary_rows)


if __name__ == "__main__":
    main()
