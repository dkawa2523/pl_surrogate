from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from plasma_surrogate.core.dataset_io import load_dataset
from plasma_surrogate.infer import Predictor
from plot_gec_ccp_all_best_publication_fields import SPLIT_FILES, _predict_case, load_gec_predictor


DISPLAY_VARS = ("ne", "ni", "Te", "phi")


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return dict(data or {})


def _load_case_ids(split_path: Path) -> list[str]:
    with split_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return [str(v) for v in payload.get("test", [])]


def _build_summary_fields(
    *,
    dataset_cases: dict[str, dict[str, Any]],
    case_ids: list[str],
    ffno_engine: Predictor,
    global_engine: Predictor,
) -> dict[str, dict[str, np.ndarray]]:
    truth_acc = {name: [] for name in DISPLAY_VARS}
    global_acc = {name: [] for name in DISPLAY_VARS}
    ffno_acc = {name: [] for name in DISPLAY_VARS}
    for case_id in case_ids:
        case = dataset_cases[case_id]
        ffno = _predict_case(ffno_engine, case, list(DISPLAY_VARS))
        baseline = _predict_case(global_engine, case, list(DISPLAY_VARS))
        for name in DISPLAY_VARS:
            truth_acc[name].append(np.asarray(case["y"][name], dtype=np.float64))
            global_acc[name].append(baseline[name])
            ffno_acc[name].append(ffno[name])
    return {
        "truth": {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in truth_acc.items()},
        "global": {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in global_acc.items()},
        "ffno": {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in ffno_acc.items()},
    }


def _make_plot(
    *,
    summary: dict[str, dict[str, dict[str, np.ndarray]]],
    ffno_row: dict[str, str],
    global_row: dict[str, str],
    out_path: Path,
) -> None:
    col_specs = [
        ("interp", "truth", "GT\ninterp"),
        ("interp", "global", "GLOBAL-MLP\ninterp"),
        ("interp", "ffno", "FFNO\ninterp"),
        ("interp", "global_err", "|GLOBAL-GT|\ninterp"),
        ("interp", "ffno_err", "|FFNO-GT|\ninterp"),
        ("extrap", "truth", "GT\nextrap"),
        ("extrap", "global", "GLOBAL-MLP\nextrap"),
        ("extrap", "ffno", "FFNO\nextrap"),
        ("extrap", "global_err", "|GLOBAL-GT|\nextrap"),
        ("extrap", "ffno_err", "|FFNO-GT|\nextrap"),
    ]
    fig, axes = plt.subplots(nrows=len(DISPLAY_VARS), ncols=len(col_specs), figsize=(30, 13), constrained_layout=True)
    for col_idx, (_, _, title) in enumerate(col_specs):
        axes[0, col_idx].set_title(title, fontsize=11)

    for row_idx, var_name in enumerate(DISPLAY_VARS):
        field_samples = []
        error_samples = []
        for split_name in ("interp", "extrap"):
            field_samples.extend(
                [
                    summary[split_name]["truth"][var_name],
                    summary[split_name]["global"][var_name],
                    summary[split_name]["ffno"][var_name],
                ]
            )
            error_samples.extend(
                [
                    np.abs(summary[split_name]["global"][var_name] - summary[split_name]["truth"][var_name]),
                    np.abs(summary[split_name]["ffno"][var_name] - summary[split_name]["truth"][var_name]),
                ]
            )
        field_concat = np.concatenate([x.ravel() for x in field_samples if np.isfinite(x).any()])
        field_lo, field_hi = np.percentile(field_concat[np.isfinite(field_concat)], [2, 98])
        if np.isclose(field_lo, field_hi):
            field_lo -= 1.0
            field_hi += 1.0
        err_concat = np.concatenate([x.ravel() for x in error_samples if np.isfinite(x).any()])
        err_hi = float(np.percentile(err_concat[np.isfinite(err_concat)], 98))
        if not np.isfinite(err_hi) or err_hi <= 0.0:
            err_hi = 1.0

        field_axes = []
        err_axes = []
        field_im = None
        err_im = None
        for col_idx, (split_name, mode, _) in enumerate(col_specs):
            ax = axes[row_idx, col_idx]
            truth = summary[split_name]["truth"][var_name]
            global_pred = summary[split_name]["global"][var_name]
            ffno_pred = summary[split_name]["ffno"][var_name]
            if mode == "truth":
                img = truth
                field_im = ax.imshow(img, origin="lower", cmap="cividis", vmin=field_lo, vmax=field_hi)
                field_axes.append(ax)
            elif mode == "global":
                img = global_pred
                field_im = ax.imshow(img, origin="lower", cmap="cividis", vmin=field_lo, vmax=field_hi)
                field_axes.append(ax)
            elif mode == "ffno":
                img = ffno_pred
                field_im = ax.imshow(img, origin="lower", cmap="cividis", vmin=field_lo, vmax=field_hi)
                field_axes.append(ax)
            elif mode == "global_err":
                img = np.abs(global_pred - truth)
                err_im = ax.imshow(img, origin="lower", cmap="magma", vmin=0.0, vmax=err_hi)
                err_axes.append(ax)
            else:
                img = np.abs(ffno_pred - truth)
                err_im = ax.imshow(img, origin="lower", cmap="magma", vmin=0.0, vmax=err_hi)
                err_axes.append(ax)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                axes[row_idx, col_idx].set_ylabel(f"{var_name}", fontsize=11)
        if field_im is not None:
            fig.colorbar(field_im, ax=field_axes, fraction=0.018, pad=0.01)
        if err_im is not None:
            fig.colorbar(err_im, ax=err_axes, fraction=0.018, pad=0.01)

    fig.suptitle(
        "FFNO vs GLOBAL-MLP Spatial Summary with Ground Truth\n"
        f"Primary metric: FFNO={ffno_row.get('primary_metric_value', '')} | "
        f"GLOBAL-MLP={global_row.get('primary_metric_value', '')}",
        fontsize=16,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ffno-run",
        default=r"runs/periodic_real_tuned_v83/benchmark_m7_ffno_isolated_mainline",
    )
    parser.add_argument(
        "--global-run",
        default=r"runs/periodic_real_tuned_v48/benchmark_m7_global_frozen_ref_v2",
    )
    parser.add_argument(
        "--ffno-config",
        required=True,
    )
    parser.add_argument(
        "--global-config",
        required=True,
    )
    parser.add_argument(
        "--output",
        default=r"runs/periodic_real_tuned_v83/benchmark_m7_ffno_isolated_mainline/analysis/ffno_vs_global_mlp_spatial_summary_dual_with_gt.png",
    )
    args = parser.parse_args()

    ffno_root = Path(args.ffno_run)
    global_root = Path(args.global_run)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_path.with_suffix(".json")

    ffno_cfg = _load_yaml(Path(args.ffno_config))
    global_cfg = _load_yaml(Path(args.global_config))
    dataset = load_dataset(ffno_cfg, run_dir=Path("."))
    dataset_cases = {str(case["case_id"]): case for case in dataset.cases}
    geometry_root = Path(dataset.geometry_root)

    ffno_row = None
    with (ffno_root / "leaderboard.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["model_id"] == "ffno":
                ffno_row = row
                break
    global_row = None
    with (global_root / "leaderboard.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["model_id"] == "global_mlp":
                global_row = row
                break
    if ffno_row is None or global_row is None:
        raise RuntimeError("leaderboard rows for ffno/global_mlp not found")

    summary_payload: dict[str, Any] = {
        "ffno_run": str(ffno_root),
        "global_run": str(global_root),
        "output": str(out_path),
        "splits": {},
    }
    summary_fields: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for split_name, split_file in SPLIT_FILES.items():
        ffno_cases = set(_load_case_ids(ffno_root / "preprocessing" / "split" / split_file))
        global_cases = set(_load_case_ids(global_root / "preprocessing" / "split" / split_file))
        if not ffno_cases or ffno_cases != global_cases:
            raise ValueError(f"Expected matching held-out case IDs for split={split_name}")
        case_ids = sorted(ffno_cases)
        ffno_engine = load_gec_predictor(ffno_root, split_name, "ffno", ffno_cfg, geometry_root)
        global_engine = load_gec_predictor(global_root, split_name, "global_mlp", global_cfg, geometry_root)
        summary_fields[split_name] = _build_summary_fields(
            dataset_cases=dataset_cases,
            case_ids=case_ids,
            ffno_engine=ffno_engine,
            global_engine=global_engine,
        )
        summary_payload["splits"][split_name] = {
            "n_common_cases": len(case_ids),
            "case_ids": case_ids,
        }

    _make_plot(summary=summary_fields, ffno_row=ffno_row, global_row=global_row, out_path=out_path)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(out_path)
    print(meta_path)


if __name__ == "__main__":
    main()
