#!/usr/bin/env python3
"""Plot a publication-ready electron-density comparison for FFNO and DenseMLP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from plasma_surrogate.core.dataset_io import load_dataset
from plot_gec_ccp_all_best_publication_fields import (
    _draw_background,
    _draw_contours,
    _image_kwargs,
    _load_masks,
    load_gec_predictor,
    _masked,
    _output_vars,
    _percent_error,
    _predict_case,
    _read_best_runs,
    _read_case_ids,
    _read_yaml,
    _rel_rmse,
)


CASE_ID = "case_td003_pp0_3_gamma_004__steady"
FIELD = "ne"
TRAIN_SIZES = (54, 24)
MODELS = (
    ("ffno", "FFNO"),
    ("global_densemlp", "DenseMLP"),
)
DEFAULT_MANIFESTS = {
    54: Path("runs/gec_ccp_training_size_ablation_v1/summary_all_models/selection_manifest_n54.csv"),
    24: Path("runs/gec_ccp_training_size_ablation_v1/summary_all_models/selection_manifest_n24.csv"),
}
DEFAULT_OUT = Path(
    "reports/gec_conference_materials/training_size_ablation/"
    "ccp_ffno_densemlp_ne_error_by_training_size"
)


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", default=CASE_ID)
    parser.add_argument("--manifest-n54", type=Path, default=DEFAULT_MANIFESTS[54])
    parser.add_argument("--manifest-n24", type=Path, default=DEFAULT_MANIFESTS[24])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args()


def _load_predictions(
    manifests: dict[int, Path],
    case_id: str,
) -> tuple[dict[str, Any], Any, np.ndarray, dict[tuple[str, int], np.ndarray], dict[tuple[str, int], float], dict[tuple[str, int], str]]:
    selected_runs = {size: _read_best_runs(path) for size, path in manifests.items()}
    first_run = Path(selected_runs[54][MODELS[0][0]]["run_root"])
    dataset = load_dataset(_read_yaml(first_run / "resolved_config.yaml"), run_dir=Path("."))
    cases = {str(case["case_id"]): case for case in dataset.cases}
    if case_id not in cases:
        raise KeyError(f"case {case_id!r} is not present in the dataset")
    case = cases[case_id]
    masks = _load_masks(Path(dataset.geometry_root), case=case)
    truth = np.asarray(case["y"][FIELD], dtype=np.float64)
    predictions: dict[tuple[str, int], np.ndarray] = {}
    errors: dict[tuple[str, int], float] = {}
    run_roots: dict[tuple[str, int], str] = {}

    for model, _display_name in MODELS:
        for size in TRAIN_SIZES:
            spec = selected_runs[size][model]
            run_root = Path(spec["run_root"])
            split_file = run_root / "preprocessing" / "split" / "split_interp_v1.json"
            if case_id not in _read_case_ids(split_file):
                raise ValueError(f"case {case_id!r} is not in the fixed interpolation test split: {run_root}")
            cfg = _read_yaml(run_root / "resolved_config.yaml")
            output_vars = _output_vars(run_root)
            if FIELD not in output_vars:
                raise ValueError(f"{FIELD!r} is not an output of {run_root}")
            engine = load_gec_predictor(run_root, "interp", model, cfg, Path(dataset.geometry_root))
            pred = np.asarray(_predict_case(engine, case, output_vars)[FIELD], dtype=np.float64)
            if pred.shape != truth.shape:
                raise ValueError(f"shape mismatch for {model} n{size}: {pred.shape} != {truth.shape}")
            predictions[(model, size)] = pred
            errors[(model, size)] = _rel_rmse(truth[masks.target], pred[masks.target])
            run_roots[(model, size)] = run_root.as_posix()
    return case, masks, truth, predictions, errors, run_roots


def _format_axis(ax: Any, *, show_y: bool, show_x: bool) -> None:
    ax.tick_params(direction="in", top=True, right=True, length=4.0, width=0.9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.set_xlabel(r"$r$ [mm]" if show_x else "")
    ax.set_ylabel(r"$z$ [mm]" if show_y else "")
    ax.tick_params(labelleft=show_y, labelbottom=show_x)


def _plot(
    *,
    case_id: str,
    case_conditions: dict[str, float],
    masks: Any,
    truth: np.ndarray,
    predictions: dict[tuple[str, int], np.ndarray],
    errors: dict[tuple[str, int], float],
    out: Path,
) -> None:
    scale = 1.0e15
    finite = truth[masks.target][np.isfinite(truth[masks.target])]
    vmax = float(np.max(finite) / scale)
    if not np.isfinite(vmax) or vmax <= 0.0:
        raise ValueError("electron-density fields do not contain a positive finite value")

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(11.8, 7.8),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.08, "hspace": 0.16},
    )
    error_limit = 30.0
    errors_spatial = {
        key: _percent_error(truth, pred, masks.target)
        for key, pred in predictions.items()
    }
    fig.subplots_adjust(left=0.14, right=0.88, bottom=0.10, top=0.84)
    column_titles = (
        "Ground truth",
        rf"Signed error ($N_{{\mathrm{{train}}}}=54$)",
        rf"Signed error ($N_{{\mathrm{{train}}}}=24$)",
    )
    density_image = None
    error_image = None
    for row, (model, display_name) in enumerate(MODELS):
        row_fields = (truth, errors_spatial[(model, 54)], errors_spatial[(model, 24)])
        for col, field in enumerate(row_fields):
            ax = axes[row, col]
            _draw_background(ax, masks)
            if col == 0:
                density_image = ax.imshow(
                    _masked(field / scale, masks),
                    **_image_kwargs(masks),
                    cmap="turbo",
                    vmin=0.0,
                    vmax=vmax,
                    interpolation="bilinear",
                )
            else:
                error_image = ax.imshow(
                    _masked(field, masks),
                    **_image_kwargs(masks),
                    cmap="coolwarm",
                    vmin=-error_limit,
                    vmax=error_limit,
                    interpolation="nearest",
                )
            _draw_contours(ax, masks)
            _format_axis(ax, show_y=(col == 0), show_x=(row == 1))
            if row == 0:
                ax.set_title(column_titles[col], pad=8, fontweight="semibold")
            if col > 0:
                train_size = 54 if col == 1 else 24
                ax.text(
                    0.97,
                    0.04,
                    f"rel. RMSE {100.0 * errors[(model, train_size)]:.2f}%",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=10.5,
                    color="black",
                    bbox={"facecolor": "white", "alpha": 0.88, "edgecolor": "#555555", "pad": 2.5},
                )
        row_box = axes[row, 0].get_position()
        fig.text(
            0.025,
            0.5 * (row_box.y0 + row_box.y1),
            display_name,
            rotation=90,
            ha="center",
            va="center",
            fontsize=17,
            fontweight="bold",
        )

    if density_image is None or error_image is None:
        raise RuntimeError("no panels were plotted")
    density_colorbar_ax = fig.add_axes([0.905, 0.55, 0.021, 0.27])
    density_cbar = fig.colorbar(density_image, cax=density_colorbar_ax)
    density_cbar.set_label(r"$n_e$ [$10^{15}$ m$^{-3}$]", labelpad=10)
    density_cbar.ax.tick_params(labelsize=11)
    error_colorbar_ax = fig.add_axes([0.905, 0.15, 0.021, 0.27])
    error_cbar = fig.colorbar(error_image, cax=error_colorbar_ax)
    error_cbar.set_label("Signed error [% of truth peak]", labelpad=10)
    error_cbar.set_ticks([-30, -15, 0, 15, 30])
    error_cbar.ax.tick_params(labelsize=11)
    fig.suptitle(
        "Electron-density error vs. training-set size",
        x=0.505,
        y=0.955,
        fontsize=21,
        fontweight="semibold",
    )
    fig.text(
        0.505,
        0.895,
        (
            "Common medium test case: "
            f"PP0={case_conditions['PP0']:g}, "
            f"Td={case_conditions['Td']:g}, "
            rf"$\gamma$={case_conditions['gamma']:g}, "
            f"PA={case_conditions['PA']:g}"
        ),
        ha="center",
        va="center",
        fontsize=12,
        color="#333333",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(out.with_suffix(suffix))
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    manifests = {54: args.manifest_n54, 24: args.manifest_n24}
    case, masks, truth, predictions, errors, run_roots = _load_predictions(manifests, args.case_id)
    _plot(
        case_id=args.case_id,
        case_conditions={str(k): float(v) for k, v in dict(case["cond"]).items()},
        masks=masks,
        truth=truth,
        predictions=predictions,
        errors=errors,
        out=args.out,
    )
    metadata = {
        "case_id": args.case_id,
        "case_conditions": {str(k): float(v) for k, v in dict(case["cond"]).items()},
        "split": "interp",
        "case_label": "medium",
        "field": FIELD,
        "units": "m^-3",
        "common_color_scale": True,
        "color_scale_min_m3": 0.0,
        "color_scale_max_m3": float(
            max(np.max(truth[masks.target]), *(np.max(value[masks.target]) for value in predictions.values()))
        ),
        "error_definition": "100 * (prediction - truth) / max(abs(truth)) within plasma target",
        "error_color_scale_percent": [-30.0, 30.0],
        "panel_layout": ["ground_truth", "signed_error_n54", "signed_error_n24"],
        "relative_rmse": {
            f"{model}_n{size}": float(errors[(model, size)])
            for model, _display_name in MODELS
            for size in TRAIN_SIZES
        },
        "run_roots": {
            f"{model}_n{size}": run_roots[(model, size)]
            for model, _display_name in MODELS
            for size in TRAIN_SIZES
        },
        "selection_manifests": {f"n{size}": path.as_posix() for size, path in manifests.items()},
        "outputs": [args.out.with_suffix(suffix).as_posix() for suffix in (".png", ".pdf", ".svg")],
        "generation_command": (
            ".\\.venv-torch\\Scripts\\python.exe "
            "scripts/plot_gec_ccp_density_training_size_comparison.py"
        ),
    }
    args.out.with_name(args.out.name + "_metadata").with_suffix(".json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(args.out.with_suffix(".png"))
    print(json.dumps(metadata["relative_rmse"], indent=2))


if __name__ == "__main__":
    main()
