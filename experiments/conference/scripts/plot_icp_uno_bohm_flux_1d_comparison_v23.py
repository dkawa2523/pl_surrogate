"""Plot focused 1D Bohm-flux comparisons for three middle-coil layouts.

This post-processing script reads the locked COMSOL/UNO comparison arrays
produced for the accepted target-aware SDF-UNO v14 evaluation.  It does not
modify or retrain either surrogate and does not modify the source dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = (
    ROOT
    / "reports/icp_conference_materials/uno_structure_target_retrained_v14"
    / "raw_comparison"
)
DEFAULT_OUT = ROOT / "reports/icp_conference_materials/uno_bohm_flux_1d_comparison_v23"

CASES = ("left", "anchor", "right")
CASE_TITLES = {
    "left": "Middle coil shifted left 2.5 cm",
    "anchor": "Original equal spacing",
    "right": "Middle coil shifted right 2.5 cm",
}

INK = "#172033"
BLACK = "#171A1F"
BLUE = "#0072B2"
ORANGE = "#D55E00"
MID = "#667085"
GRID = "#D8DEE9"
WHITE = "#FFFFFF"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _relative_l2(prediction: np.ndarray, truth: np.ndarray) -> float:
    return 100.0 * float(np.linalg.norm(prediction - truth)) / max(
        float(np.linalg.norm(truth)), 1.0e-30
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[str]:
    names: list[str] = []
    for suffix, kwargs in (
        ("png", {"dpi": 240}),
        ("pdf", {}),
        ("svg", {}),
    ):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", facecolor=WHITE, **kwargs)
        names.append(path.name)
    plt.close(fig)
    return names


def _style_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["bottom", "left"]].set_color(INK)
    axis.tick_params(colors=INK, labelsize=9.5)


def _header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.055, 0.965, title, ha="left", va="top", fontsize=19, weight="bold", color=INK)
    fig.text(0.055, 0.915, subtitle, ha="left", va="top", fontsize=10.5, color=MID)


def _plot_profiles(
    out_dir: Path,
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    sdf: np.ndarray,
) -> list[str]:
    scaled_truth = truth / 1.0e20
    scaled_dimension = dimension / 1.0e20
    scaled_sdf = sdf / 1.0e20
    values = np.concatenate((scaled_truth.ravel(), scaled_dimension.ravel(), scaled_sdf.ravel()))
    pad = 0.06 * float(np.ptp(values))
    limits = (max(0.0, float(values.min() - pad)), float(values.max() + pad))

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.76, bottom=0.17, wspace=0.14)
    _header(
        fig,
        "Wafer-near 1D Bohm flux: COMSOL vs UNO inference",
        "Same operating conditions and scale in all panels; 20 equal-area radial bins, averaged over the 10 plasma-grid layers nearest the wafer.",
    )

    for index, (axis, case) in enumerate(zip(axes, CASES, strict=True)):
        axis.plot(
            radius,
            scaled_truth[index],
            color=BLACK,
            linewidth=2.8,
            marker="o",
            markersize=4.3,
            markerfacecolor=WHITE,
            markeredgewidth=1.3,
            label="COMSOL",
            zorder=4,
        )
        axis.plot(
            radius,
            scaled_dimension,
            color=BLUE,
            linewidth=2.3,
            linestyle=":",
            marker="^",
            markersize=4.0,
            markevery=2,
            label="Dimension-UNO",
            zorder=3,
        )
        axis.plot(
            radius,
            scaled_sdf[index],
            color=ORANGE,
            linewidth=2.4,
            linestyle="--",
            marker="s",
            markersize=3.8,
            markevery=2,
            label="SDF-UNO",
            zorder=3,
        )
        axis.set_title(CASE_TITLES[case], fontsize=11.2, weight="bold", color=INK, pad=12)
        axis.set_xlim(float(radius.min()), float(radius.max()))
        axis.set_ylim(*limits)
        axis.set_xlabel("Wafer radius r  (cm)", fontsize=10.5, color=INK)
        _style_axis(axis)

        dim_error = _relative_l2(dimension, truth[index])
        sdf_error = _relative_l2(sdf[index], truth[index])
        axis.text(
            0.04,
            0.055,
            "Relative L2 error\n"
            f"Dimension  {dim_error:5.2f}%\n"
            f"SDF             {sdf_error:5.2f}%",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=9.0,
            color=INK,
            bbox={"facecolor": WHITE, "edgecolor": GRID, "alpha": 0.94, "pad": 4.0},
        )

    axes[0].set_ylabel(r"Bohm ion flux  ($10^{20}$ m$^{-2}$ s$^{-1}$)", fontsize=10.5, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.855),
        ncol=3,
        frameon=False,
        fontsize=10.0,
        handlelength=3.2,
    )
    fig.text(
        0.985,
        0.035,
        r"Bohm definition: $\Gamma_B=n_i\sqrt{eT_e/m_{\mathrm{Ar}^+}}$",
        ha="right",
        va="bottom",
        fontsize=9.0,
        color=MID,
    )
    return _save(fig, out_dir, "00_bohm_flux_1d_comsol_vs_uno")


def _plot_pointwise_error(
    out_dir: Path,
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    sdf: np.ndarray,
) -> list[str]:
    dimension_error = 100.0 * (dimension[None, :] - truth) / truth
    sdf_error = 100.0 * (sdf - truth) / truth
    absolute_limit = max(
        5.0,
        1.08 * float(np.max(np.abs(np.concatenate((dimension_error.ravel(), sdf_error.ravel()))))),
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.072, right=0.985, top=0.72, bottom=0.18, wspace=0.14)
    _header(
        fig,
        "Where does each UNO inference differ from COMSOL?",
        "Signed pointwise error = 100 x (UNO - COMSOL) / COMSOL. Zero means exact agreement; positive values are overprediction.",
    )
    for index, (axis, case) in enumerate(zip(axes, CASES, strict=True)):
        axis.axhline(0.0, color=BLACK, linewidth=1.2, zorder=2)
        axis.plot(
            radius,
            dimension_error[index],
            color=BLUE,
            linewidth=2.3,
            linestyle=":",
            marker="^",
            markersize=4.0,
            markevery=2,
            label="Dimension-UNO",
            zorder=3,
        )
        axis.plot(
            radius,
            sdf_error[index],
            color=ORANGE,
            linewidth=2.4,
            linestyle="--",
            marker="s",
            markersize=3.8,
            markevery=2,
            label="SDF-UNO",
            zorder=3,
        )
        axis.fill_between(radius, -5.0, 5.0, color=GRID, alpha=0.32, zorder=1)
        axis.set_title(CASE_TITLES[case], fontsize=11.2, weight="bold", color=INK, pad=12)
        axis.set_xlim(float(radius.min()), float(radius.max()))
        axis.set_ylim(-absolute_limit, absolute_limit)
        axis.set_xlabel("Wafer radius r  (cm)", fontsize=10.5, color=INK)
        _style_axis(axis)
    axes[0].set_ylabel("Signed error from COMSOL  (%)", fontsize=10.5, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.835),
        ncol=2,
        frameon=False,
        fontsize=10.0,
        handlelength=3.2,
    )
    fig.text(0.985, 0.04, "Gray band: within +/-5% of COMSOL", ha="right", color=MID, fontsize=9.0)
    return _save(fig, out_dir, "01_bohm_flux_1d_pointwise_error")


def _write_profiles(
    path: Path,
    radius: np.ndarray,
    truth: np.ndarray,
    dimension: np.ndarray,
    sdf: np.ndarray,
) -> None:
    fieldnames = [
        "case",
        "radial_bin",
        "radius_cm",
        "comsol_flux_m2_s",
        "dimension_uno_flux_m2_s",
        "sdf_uno_flux_m2_s",
        "dimension_pointwise_error_pct",
        "sdf_pointwise_error_pct",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for case_index, case in enumerate(CASES):
            for bin_index, radius_cm in enumerate(radius):
                target = float(truth[case_index, bin_index])
                dim_value = float(dimension[bin_index])
                sdf_value = float(sdf[case_index, bin_index])
                writer.writerow(
                    {
                        "case": case,
                        "radial_bin": bin_index + 1,
                        "radius_cm": float(radius_cm),
                        "comsol_flux_m2_s": target,
                        "dimension_uno_flux_m2_s": dim_value,
                        "sdf_uno_flux_m2_s": sdf_value,
                        "dimension_pointwise_error_pct": 100.0 * (dim_value - target) / target,
                        "sdf_pointwise_error_pct": 100.0 * (sdf_value - target) / target,
                    }
                )


def main() -> None:
    args = _args()
    source_dir = args.source_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays_path = source_dir / "comparison_arrays.npz"
    validation_path = source_dir / "validation_summary.json"
    if not arrays_path.is_file() or not validation_path.is_file():
        raise FileNotFoundError(f"missing locked comparison source in {source_dir}")

    with np.load(arrays_path, allow_pickle=False) as pack:
        radius = np.asarray(pack["radial_centers"], dtype=np.float64)
        truth = np.asarray(pack["comsol_wafer_profiles"], dtype=np.float64)
        sdf = np.asarray(pack["sdf_wafer_profiles"], dtype=np.float64)
        dimension = np.asarray(pack["dimension_wafer_profile"], dtype=np.float64)
    validation = json.loads(validation_path.read_text(encoding="utf-8"))

    if truth.shape != (3, radius.size) or sdf.shape != truth.shape or dimension.shape != radius.shape:
        raise ValueError(
            f"unexpected profile shapes: truth={truth.shape}, sdf={sdf.shape}, "
            f"dimension={dimension.shape}, radius={radius.shape}"
        )
    if not np.all(np.isfinite(truth)) or np.any(truth <= 0.0):
        raise ValueError("COMSOL Bohm profiles contain non-positive or non-finite values")

    generated = []
    generated += _plot_profiles(out_dir, radius, truth, dimension, sdf)
    generated += _plot_pointwise_error(out_dir, radius, truth, dimension, sdf)
    _write_profiles(out_dir / "bohm_flux_1d_profiles.csv", radius, truth, dimension, sdf)
    generated.append("bohm_flux_1d_profiles.csv")

    metrics = {}
    for index, case in enumerate(CASES):
        metrics[case] = {
            "dimension_relative_l2_error_pct": _relative_l2(dimension, truth[index]),
            "sdf_relative_l2_error_pct": _relative_l2(sdf[index], truth[index]),
            "dimension_mean_absolute_pointwise_error_pct": float(
                np.mean(np.abs(100.0 * (dimension - truth[index]) / truth[index]))
            ),
            "sdf_mean_absolute_pointwise_error_pct": float(
                np.mean(np.abs(100.0 * (sdf[index] - truth[index]) / truth[index]))
            ),
        }
    metrics["three_case_mean"] = {
        "dimension_relative_l2_error_pct": float(
            np.mean([metrics[case]["dimension_relative_l2_error_pct"] for case in CASES])
        ),
        "sdf_relative_l2_error_pct": float(
            np.mean([metrics[case]["sdf_relative_l2_error_pct"] for case in CASES])
        ),
    }
    summary = {
        "schema": "icp_uno_bohm_flux_1d_comparison_v23",
        "source_arrays": str(arrays_path.relative_to(ROOT)).replace("\\", "/"),
        "source_validation": str(validation_path.relative_to(ROOT)).replace("\\", "/"),
        "comsol_version": validation.get("comsol_version"),
        "comsol_study": validation.get("study"),
        "dimension_run": validation.get("dimension_run"),
        "sdf_run": validation.get("sdf_run"),
        "radial_bins": int(radius.size),
        "radial_binning": "equal_area",
        "wafer_layers": 10,
        "bohm_definition": "Gamma_B = ni * sqrt(e * Te / m_Ar+)",
        "metrics": metrics,
        "required_caveat": validation.get("required_caveat"),
        "generated_files": generated,
    }
    (out_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    readme = f"""# 1D Bohm flux: COMSOL vs UNO inference

- Main overlay: `00_bohm_flux_1d_comsol_vs_uno.svg`
- Pointwise error: `01_bohm_flux_1d_pointwise_error.svg`
- Numeric profiles: `bohm_flux_1d_profiles.csv`

The comparison uses the accepted SDF-UNO v14 external evaluation and the
unchanged Dimension-UNO checkpoint. Bohm flux is computed identically for
COMSOL and inference as `Gamma_B = ni * sqrt(e * Te / m_Ar+)`, averaged over
the 10 plasma-grid layers nearest the wafer and aggregated into 20 equal-area
radial bins. The shifted COMSOL cases are validation-only and were not added
to training.

Three-case mean relative-L2 error:

- Dimension-UNO: {metrics['three_case_mean']['dimension_relative_l2_error_pct']:.2f}%
- SDF-UNO: {metrics['three_case_mean']['sdf_relative_l2_error_pct']:.2f}%
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
