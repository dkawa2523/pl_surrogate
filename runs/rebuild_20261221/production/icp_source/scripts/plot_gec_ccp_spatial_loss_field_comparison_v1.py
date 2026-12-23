#!/usr/bin/env python3
"""Compare 2-D GEC-CCP fields with and without spatial loss terms."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from plasma_surrogate.core.dataset_io import load_dataset


ROOT = Path("runs/gec_ccp_spatial_loss_field_comparison_v1")
WITHOUT_RUN = Path("runs/gec_ccp_loss_ablation_v1/point_huber/n78/ffno")
WITH_RUN = Path("runs/gec_ccp_loss_ablation_v1/spatial_composite/n78/ffno")
HELPER_PATH = Path("scripts/plot_gec_ccp_all_best_publication_fields.py")
FIELDS = ("ne", "ni", "Te", "phi")
LABELS = {"ne": r"$n_e$", "ni": r"$n_i$", "Te": r"$T_e$", "phi": r"$\phi$"}
TITLE_LABELS = {
    "ne": "Electron density ne",
    "ni": "Ion density ni",
    "Te": "Electron temperature Te",
    "phi": "Electric potential phi",
}


def load_helper():
    spec = importlib.util.spec_from_file_location("_gec_publication_helper", HELPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(HELPER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.OUT_ROOT = ROOT
    return module


def boundary_band(mask: np.ndarray, width: int = 2) -> np.ndarray:
    active = np.asarray(mask, dtype=bool)
    edge = np.zeros_like(active)
    edge[1:-1, 1:-1] = active[1:-1, 1:-1] & ~(
        active[:-2, 1:-1] & active[2:, 1:-1] & active[1:-1, :-2] & active[1:-1, 2:]
    )
    band = edge.copy()
    frontier = edge.copy()
    for _ in range(max(0, width - 1)):
        grown = frontier.copy()
        grown[1:, :] |= frontier[:-1, :]
        grown[:-1, :] |= frontier[1:, :]
        grown[:, 1:] |= frontier[:, :-1]
        grown[:, :-1] |= frontier[:, 1:]
        frontier = grown & active & ~band
        band |= frontier
    return band


def rel_rmse(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    t = np.asarray(truth, dtype=np.float64)[mask]
    p = np.asarray(pred, dtype=np.float64)[mask]
    return float(np.sqrt(np.mean((p-t)**2)) / max(np.sqrt(np.mean(t*t)), 1e-30))


def normalized_rmse(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    t = np.asarray(truth, dtype=np.float64)[mask]
    p = np.asarray(pred, dtype=np.float64)[mask]
    scale = max(float(np.max(np.abs(t))), 1e-30)
    return float(np.sqrt(np.mean((p-t)**2)) / scale)


def masked(arr: np.ndarray, mask: np.ndarray) -> np.ma.MaskedArray:
    return np.ma.array(np.asarray(arr, dtype=np.float64), mask=~mask)


def main() -> int:
    helper = load_helper()
    ROOT.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    cfg_without = helper._read_yaml(WITHOUT_RUN / "resolved_config.yaml")
    cfg_with = helper._read_yaml(WITH_RUN / "resolved_config.yaml")
    dataset = load_dataset(cfg_without, run_dir=Path("."))
    cases = {str(case["case_id"]): case for case in dataset.cases}
    ids_without = helper._read_case_ids(WITHOUT_RUN / "preprocessing/split/split_interp_v1.json")
    ids_with = helper._read_case_ids(WITH_RUN / "preprocessing/split/split_interp_v1.json")
    if ids_without != ids_with:
        raise ValueError("test case order differs between the two runs")
    engine_without = helper.load_gec_predictor(WITHOUT_RUN, "interp", "ffno", cfg_without, Path(dataset.geometry_root))
    engine_with = helper.load_gec_predictor(WITH_RUN, "interp", "ffno", cfg_with, Path(dataset.geometry_root))

    predictions: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    rows: list[dict[str, object]] = []
    masks_by_case = {}
    for case_id in ids_without:
        case = cases[case_id]
        masks = helper._load_masks(Path(dataset.geometry_root), case=case)
        masks_by_case[case_id] = masks
        pred_without = helper._predict_case(engine_without, case, list(FIELDS))
        pred_with = helper._predict_case(engine_with, case, list(FIELDS))
        predictions[case_id] = {"without": pred_without, "with": pred_with}
        band = boundary_band(masks.target, width=2)
        row: dict[str, object] = {"case_id": case_id}
        case_scores = []
        for field in FIELDS:
            truth = np.asarray(case["y"][field], dtype=np.float64)
            no_rel = rel_rmse(truth, pred_without[field], masks.target)
            yes_rel = rel_rmse(truth, pred_with[field], masks.target)
            row[f"rel_rmse_without_{field}"] = no_rel
            row[f"rel_rmse_with_{field}"] = yes_rel
            row[f"gradient_error_without_{field}"] = helper._rel_gradient_error(
                truth, pred_without[field], masks.target, r_coords=masks.r_mm, z_coords=masks.z_mm)
            row[f"gradient_error_with_{field}"] = helper._rel_gradient_error(
                truth, pred_with[field], masks.target, r_coords=masks.r_mm, z_coords=masks.z_mm)
            row[f"boundary_nrmse_without_{field}"] = normalized_rmse(truth, pred_without[field], band)
            row[f"boundary_nrmse_with_{field}"] = normalized_rmse(truth, pred_with[field], band)
            case_scores.append(no_rel)
        row["selection_score_without_mean_rel_rmse"] = float(np.mean(case_scores))
        rows.append(row)

    rows.sort(key=lambda row: float(row["selection_score_without_mean_rel_rmse"]))
    representative = rows[len(rows)//2]
    case_id = str(representative["case_id"])
    case = cases[case_id]
    masks = masks_by_case[case_id]
    preds = predictions[case_id]
    band = boundary_band(masks.target, width=2)
    extent = masks.extent
    aspect = "auto" if extent is not None else "equal"

    with (ROOT / "case_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    (ROOT / "selected_case.txt").write_text(
        f"selection=median point-Huber mean relative RMSE on held-out test\ncase_id={case_id}\n", encoding="utf-8")

    summary_rows = []
    for field in FIELDS:
        truth = np.asarray(case["y"][field], dtype=np.float64)
        pred_no = preds["without"][field]
        pred_yes = preds["with"][field]
        active_values = np.concatenate([truth[masks.target], pred_no[masks.target], pred_yes[masks.target]])
        vmin, vmax = np.nanpercentile(active_values, [.5, 99.5])
        if field in {"ne", "ni", "Te"}:
            vmin = max(0.0, float(vmin))
        peak = max(float(np.nanmax(np.abs(truth[masks.target]))), 1e-30)
        err_no = np.abs(pred_no-truth) / peak * 100.0
        err_yes = np.abs(pred_yes-truth) / peak * 100.0
        err_max = max(float(np.nanpercentile(err_no[masks.target], 99)), float(np.nanpercentile(err_yes[masks.target], 99)), 1e-6)
        fig, axes = plt.subplots(1, 5, figsize=(16, 4.2), constrained_layout=True)
        fig.suptitle(
            f"{TITLE_LABELS[field]}  —  held-out 2-D field with and without spatial losses",
            fontsize=17, fontweight="bold")
        field_maps = (truth, pred_no, pred_yes)
        titles = (
            "Ground truth",
            f"Point Huber only\nrel.RMSE={rel_rmse(truth,pred_no,masks.target):.3%}",
            f"With spatial losses\nrel.RMSE={rel_rmse(truth,pred_yes,masks.target):.3%}",
        )
        for ax, values, title in zip(axes[:3], field_maps, titles):
            im = ax.imshow(masked(values, masks.target), origin="lower", extent=extent, aspect=aspect,
                           cmap="viridis", vmin=vmin, vmax=vmax)
            ax.contour(masks.target.astype(float), levels=[.5], colors="white", linewidths=.45,
                       origin="lower", extent=extent)
            ax.set_title(title)
        boundary_no = normalized_rmse(truth, pred_no, band)
        boundary_yes = normalized_rmse(truth, pred_yes, band)
        error_titles = (
            f"Absolute error: Point Huber only\nboundary NRMSE={boundary_no:.3%}",
            f"Absolute error: With spatial losses\nboundary NRMSE={boundary_yes:.3%}",
        )
        for ax, values, title in zip(axes[3:], (err_no, err_yes), error_titles):
            im_err = ax.imshow(masked(values, masks.target), origin="lower", extent=extent, aspect=aspect,
                               cmap="magma", vmin=0, vmax=err_max)
            ax.contour(band.astype(float), levels=[.5], colors="#00FFFF", linewidths=.6,
                       origin="lower", extent=extent)
            ax.set_title(title)
        for ax in axes:
            ax.set_xlabel("r [mm]" if extent is not None else "x [pixel]")
        axes[0].set_ylabel("z [mm]" if extent is not None else "y [pixel]")
        fig.colorbar(im, ax=axes[:3], shrink=.80, label="physical value")
        fig.colorbar(im_err, ax=axes[3:], shrink=.80, label="absolute error / truth peak [%]")
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(ROOT / f"field_{field}.{suffix}", dpi=260 if suffix == "png" else None)
        plt.close(fig)
        summary_rows.append({
            "field": field,
            "case_id": case_id,
            "rel_rmse_without": rel_rmse(truth, pred_no, masks.target),
            "rel_rmse_with": rel_rmse(truth, pred_yes, masks.target),
            "gradient_error_without": helper._rel_gradient_error(truth, pred_no, masks.target, r_coords=masks.r_mm, z_coords=masks.z_mm),
            "gradient_error_with": helper._rel_gradient_error(truth, pred_yes, masks.target, r_coords=masks.r_mm, z_coords=masks.z_mm),
            "boundary_nrmse_without": normalized_rmse(truth, pred_no, band),
            "boundary_nrmse_with": normalized_rmse(truth, pred_yes, band),
        })
    with (ROOT / "selected_case_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_rows[0].keys())
        writer.writeheader(); writer.writerows(summary_rows)
    print(ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
