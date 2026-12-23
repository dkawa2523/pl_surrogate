"""Plot 2D plasma fields for the optimized Dimension-UNO and SDF-UNO designs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.icp_stage4.scripts.bohm_flux_core import (
    ARGON_ION_MASS,
    E_CHARGE,
)
from scripts.build_icp_axisymmetric_bohm_conference_v1 import (
    COLORS,
    REPRESENTATIONS,
    _predict_best_fields,
    _surrogate,
)


LABELS = {"dimension": "Dimension UNO", "union_sdf": "SDF-UNO"}
QUANTITIES = (
    ("ne", 1.0e-17, r"$n_e$ [$10^{17}$ m$^{-3}$]", "viridis"),
    ("ni", 1.0e-17, r"$n_i$ [$10^{17}$ m$^{-3}$]", "viridis"),
    ("Te", 1.0, r"$T_e$ [eV]", "plasma"),
    ("phi", 1.0, r"$\phi$ [V]", "coolwarm"),
    (
        "bohm",
        1.0e-20,
        r"$\Gamma_\mathrm{Bohm}$ [$10^{20}$ m$^{-2}$ s$^{-1}$]",
        "magma",
    ),
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=Path(
            "runs/icp_axisymmetric_operator_case_v1/"
            "optimization_fair_uno_train1237_optseed4099_halfsize_gap"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(
            "reports/icp_conference_materials/"
            "uno_train1237_optseed4099_halfsize_gap"
        ),
    )
    parser.add_argument("--dimension-run", type=Path, default=None)
    parser.add_argument("--sdf-run", type=Path, default=None)
    parser.add_argument("--fixed-coils", type=int, default=None)
    return parser.parse_args()


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(
            stem.with_suffix(f".{suffix}"),
            dpi=220,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _coil_geometry(best: dict[str, Any]) -> list[tuple[float, float, float]]:
    count = int(best["nncoil"])
    return [
        (
            float(best[f"r_center_{slot + 1:02d}"]),
            float(best[f"z_center_{slot + 1:02d}"]),
            float(best.get(f"coil_size_{slot + 1:02d}", best["llcoil"])),
        )
        for slot in range(count)
    ]


def _decorate(
    ax: plt.Axes,
    surrogate: Any,
    best: dict[str, Any],
    *,
    show_coils: bool = True,
) -> None:
    if show_coils:
        for center_r, center_z, size in _coil_geometry(best):
            ax.add_patch(
                Rectangle(
                    (center_r - 0.5 * size, center_z - 0.5 * size),
                    size,
                    size,
                    facecolor="none",
                    edgecolor="#E41A1C",
                    linewidth=1.2,
                    zorder=6,
                )
            )
    ax.contour(
        surrogate.r_np,
        surrogate.z_np,
        surrogate.selector_np.astype(float),
        levels=[0.5],
        colors=["#00FF7F"],
        linewidths=1.0,
        zorder=5,
    )
    ax.set(
        xlabel="r",
        ylabel="z",
        xlim=(float(surrogate.r_np.min()), float(surrogate.r_np.max())),
        ylim=(float(surrogate.z_np.min()), float(surrogate.z_np.max())),
        aspect="equal",
    )


def _physical_arrays(fields: dict[str, Any], plasma: np.ndarray) -> dict[str, np.ndarray]:
    arrays = {
        name: fields[name][0].detach().cpu().numpy().astype(np.float64)
        for name in ("ne", "ni", "Te", "phi")
    }
    arrays["bohm"] = np.maximum(arrays["ni"], 1.0e8) * np.sqrt(
        np.maximum(arrays["Te"], 0.05) * E_CHARGE / ARGON_ION_MASS
    )
    return {
        name: np.where(plasma, value, np.nan) for name, value in arrays.items()
    }


def _limits(
    arrays: dict[str, dict[str, np.ndarray]], name: str, scale: float
) -> tuple[float, float]:
    values = np.concatenate(
        [
            (scale * arrays[representation][name][np.isfinite(arrays[representation][name])])
            for representation in REPRESENTATIONS
        ]
    )
    low, high = float(values.min()), float(values.max())
    if name == "phi":
        bound = max(abs(low), abs(high))
        return -bound, bound
    return low, high


def _single_design_figure(
    representation: str,
    surrogate: Any,
    best: dict[str, Any],
    arrays: dict[str, np.ndarray],
    common_limits: dict[str, tuple[float, float]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.7), constrained_layout=True)
    for ax, (name, scale, label, cmap) in zip(
        axes.flat[:5], QUANTITIES, strict=True
    ):
        vmin, vmax = common_limits[name]
        image = ax.pcolormesh(
            surrogate.r_np,
            surrogate.z_np,
            scale * arrays[name],
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
        _decorate(ax, surrogate, best)
        ax.set_title(label)
        fig.colorbar(image, ax=ax, shrink=0.88)
    axes.flat[5].axis("off")
    axes.flat[5].text(
        0.04,
        0.92,
        (
            f"{LABELS[representation]}\n"
            f"Active coils: {int(best['nncoil'])}\n"
            f"$D_{{max}}$: {100.0 * float(best['bohm_max_deviation']):.2f}%\n"
            f"Mean Bohm flux: {float(best['mean_bohm_flux']):.4e}\n"
            f"Mean density: {float(best['mean_density']):.4e} m$^{{-3}}$\n\n"
            "Red rectangles: optimized coils\n"
            "Green contour: wafer-near 10-layer band\n"
            "Fields outside the plasma mask are omitted."
        ),
        va="top",
        fontsize=11,
        linespacing=1.45,
    )
    fig.suptitle(
        f"Predicted 2D fields at the {LABELS[representation]} optimum",
        fontsize=15,
    )
    _save(fig, out_dir / f"best_2d_fields_{representation}")


def _comparison_figure(
    surrogates: dict[str, Any],
    summaries: dict[str, dict[str, Any]],
    arrays: dict[str, dict[str, np.ndarray]],
    common_limits: dict[str, tuple[float, float]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(5, 3, figsize=(12.0, 18.0), constrained_layout=True)
    for row, (name, scale, label, cmap) in enumerate(QUANTITIES):
        vmin, vmax = common_limits[name]
        for column, representation in enumerate(REPRESENTATIONS):
            surrogate = surrogates[representation]
            image = axes[row, column].pcolormesh(
                surrogate.r_np,
                surrogate.z_np,
                scale * arrays[representation][name],
                shading="auto",
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                rasterized=True,
            )
            _decorate(
                axes[row, column],
                surrogate,
                summaries[representation]["best"],
            )
            axes[row, column].set_title(
                f"{LABELS[representation]}: {label}", fontsize=10
            )
            fig.colorbar(image, ax=axes[row, column], shrink=0.83)

        difference = scale * (
            arrays["union_sdf"][name] - arrays["dimension"][name]
        )
        finite = difference[np.isfinite(difference)]
        bound = float(np.max(np.abs(finite)))
        image = axes[row, 2].pcolormesh(
            surrogates["dimension"].r_np,
            surrogates["dimension"].z_np,
            difference,
            shading="auto",
            cmap="RdBu_r",
            vmin=-bound,
            vmax=bound,
            rasterized=True,
        )
        _decorate(
            axes[row, 2],
            surrogates["dimension"],
            summaries["dimension"]["best"],
            show_coils=False,
        )
        axes[row, 2].set_title(f"SDF − Dimension: {label}", fontsize=10)
        fig.colorbar(image, ax=axes[row, 2], shrink=0.83)
    fig.suptitle(
        "Predicted 2D plasma fields at the optimized conditions\n"
        "(common scales for Dimension and SDF; difference shown separately)",
        fontsize=15,
    )
    _save(fig, out_dir / "best_2d_fields_dimension_vs_sdf")


def main() -> int:
    args = _args()
    run = args.run.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    source_roots = {
        "dimension": (
            args.dimension_run.resolve() if args.dimension_run is not None else run
        ),
        "union_sdf": args.sdf_run.resolve() if args.sdf_run is not None else run,
    }
    summaries = {
        representation: json.loads(
            (
                source_roots[representation]
                / representation
                / "summary.json"
            ).read_text(encoding="utf-8")
        )
        for representation in REPRESENTATIONS
    }
    if args.fixed_coils is not None:
        import csv

        for representation in REPRESENTATIONS:
            path = (
                source_roots[representation]
                / representation
                / "best_by_coil_count.csv"
            )
            with path.open(encoding="utf-8-sig", newline="") as stream:
                candidates = [
                    row
                    for row in csv.DictReader(stream)
                    if int(row["nncoil"]) == int(args.fixed_coils)
                ]
            if len(candidates) != 1:
                raise ValueError(
                    f"expected one {representation} row for N={args.fixed_coils}"
                )
            summaries[representation]["best"] = dict(candidates[0])
    surrogates = {
        representation: _surrogate(representation, summaries[representation])
        for representation in REPRESENTATIONS
    }
    fields = {
        representation: _predict_best_fields(
            representation,
            surrogates[representation],
            summaries[representation]["best"],
        )
        for representation in REPRESENTATIONS
    }
    arrays = {
        representation: _physical_arrays(
            fields[representation], surrogates[representation].plasma_np
        )
        for representation in REPRESENTATIONS
    }
    common_limits = {
        name: _limits(arrays, name, scale)
        for name, scale, _, _ in QUANTITIES
    }

    np.savez_compressed(
        out_dir / "best_2d_field_data.npz",
        r=surrogates["dimension"].r_np,
        z=surrogates["dimension"].z_np,
        plasma_mask=surrogates["dimension"].plasma_np,
        wafer_band=surrogates["dimension"].selector_np,
        **{
            f"{representation}_{name}": arrays[representation][name]
            for representation in REPRESENTATIONS
            for name, _, _, _ in QUANTITIES
        },
    )
    for representation in REPRESENTATIONS:
        _single_design_figure(
            representation,
            surrogates[representation],
            summaries[representation]["best"],
            arrays[representation],
            common_limits,
            out_dir,
        )
    _comparison_figure(surrogates, summaries, arrays, common_limits, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
