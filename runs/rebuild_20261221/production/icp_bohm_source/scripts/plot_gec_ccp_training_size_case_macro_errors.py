#!/usr/bin/env python3
"""Plot all-model case-macro field and gradient errors for the GEC-CCP ablation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, PercentFormatter
import numpy as np


TRAIN_SIZES = (24, 36, 48, 54)
FIELDS = ("ne", "ni", "Te", "phi")
MODEL_META = {
    "global_mlp": ("Global MLP", "Neural network", "#08306B", "o"),
    "global_resmlp": ("ResMLP", "Neural network", "#2171B5", "s"),
    "global_densemlp": ("DenseMLP", "Neural network", "#6BAED6", "^"),
    "unet": ("U-Net", "Neural network", "#54278F", "D"),
    "unetpp": ("U-Net++", "Neural network", "#9E9AC8", "P"),
    "fno": ("FNO", "Neural operator", "#B2182B", "o"),
    "ffno": ("FFNO", "Neural operator", "#EF8A62", "s"),
    "u_no": ("U-NO", "Neural operator", "#D6604D", "^"),
    "cno": ("CNO", "Neural operator", "#F4A261", "D"),
    "deeponet_pod": ("DeepONet", "Neural operator", "#8C510A", "P"),
    "deeponet_plasma": ("DeepONet Plasma", "Neural operator", "#7B2CBF", "X"),
}
PLOT_MODEL_IDS = tuple(
    model for model in MODEL_META if model not in {"u_no", "deeponet_plasma"}
)


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 20,
        "axes.titleweight": "semibold",
        "legend.fontsize": 12.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _finite(row: dict[str, str], columns: list[str]) -> np.ndarray:
    values = np.asarray([float(row[column]) for column in columns], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"non-finite metric values for model={row.get('model')} case={row.get('case_id')}")
    return values


def _aggregate(
    root: Path,
    *,
    global_mlp_spatial_root: Path | None = None,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    reference_cases: set[str] | None = None
    for train_size in TRAIN_SIZES:
        source = root / "spatial" / f"n{train_size}" / "spatial_plot_summary.csv"
        rows = [row for row in _read_csv(source) if str(row.get("split")) == "interp"]
        models = {str(row["model"]) for row in rows}
        if models != set(MODEL_META):
            raise ValueError(f"model set mismatch at n{train_size}: {sorted(models)}")
        for model, (label, family, _color, _marker) in MODEL_META.items():
            model_source = source
            model_rows = rows
            if model == "global_mlp" and global_mlp_spatial_root is not None:
                model_source = (
                    global_mlp_spatial_root
                    / f"n{train_size}"
                    / "spatial_plot_summary.csv"
                )
                model_rows = [
                    row
                    for row in _read_csv(model_source)
                    if str(row.get("split")) == "interp"
                ]
                override_models = {str(row["model"]) for row in model_rows}
                if override_models != {"global_mlp"}:
                    raise ValueError(
                        f"Global MLP override must contain only global_mlp at n{train_size}: "
                        f"{sorted(override_models)}"
                    )
            selected = [row for row in model_rows if str(row["model"]) == model]
            case_ids = {str(row["case_id"]) for row in selected}
            if len(selected) != 13 or len(case_ids) != 13:
                raise ValueError(f"expected 13 unique test cases at n{train_size} {model}")
            if reference_cases is None:
                reference_cases = case_ids
            elif case_ids != reference_cases:
                raise ValueError(f"test case IDs changed at n{train_size} {model}")
            case_rmse = np.asarray(
                [np.mean(_finite(row, [f"rel_rmse_{field}" for field in FIELDS])) for row in selected],
                dtype=np.float64,
            )
            case_gradient = np.asarray(
                [
                    np.mean(
                        _finite(row, [f"rel_gradient_error_{field}" for field in FIELDS])
                    )
                    for row in selected
                ],
                dtype=np.float64,
            )
            result: dict[str, Any] = {
                "model_id": model,
                "model": label,
                "family": family,
                "train_size": train_size,
                "n_test_cases": len(selected),
                "source_spatial_summary": model_source.as_posix(),
            }
            for name, values in (("relative_rmse", case_rmse), ("relative_gradient_error", case_gradient)):
                result[f"case_macro_mean_{name}"] = float(np.mean(values))
                result[f"case_macro_median_{name}"] = float(np.median(values))
                result[f"case_macro_p90_{name}"] = float(np.quantile(values, 0.90))
                result[f"case_macro_worst_{name}"] = float(np.max(values))
                result[f"case_macro_std_{name}"] = float(np.std(values, ddof=1))
            output.append(result)
    lookup = {(row["model_id"], row["train_size"]): row for row in output}
    for row in output:
        baseline = lookup[(row["model_id"], 54)]
        for name in ("relative_rmse", "relative_gradient_error"):
            row[f"case_macro_mean_{name}_ratio_vs_n54"] = float(
                row[f"case_macro_mean_{name}"] / baseline[f"case_macro_mean_{name}"]
            )
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(stem.with_suffix(suffix))


def _export_publication_bundle(root: Path, publication_dir: Path) -> None:
    publication_dir.mkdir(parents=True, exist_ok=True)
    stems = {
        "all_models_case_macro_relative_rmse": "ccp_case_macro_relative_rmse_by_training_size",
        "all_models_case_macro_relative_gradient_error": (
            "ccp_case_macro_relative_gradient_error_by_training_size"
        ),
    }
    for source_stem, destination_stem in stems.items():
        for suffix in (".png", ".pdf", ".svg"):
            shutil.copy2(
                root / f"{source_stem}{suffix}",
                publication_dir / f"{destination_stem}{suffix}",
            )
    for filename in (
        "case_macro_errors_by_training_size.csv",
        "case_macro_plot_provenance.json",
    ):
        shutil.copy2(root / filename, publication_dir / filename)


def _plot(rows: list[dict[str, Any]], *, metric: str, ylabel: str, title: str, stem: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 8.8))
    fig.subplots_adjust(left=0.105, right=0.985, top=0.88, bottom=0.31)
    family_handles: dict[str, list[Any]] = {"Neural network": [], "Neural operator": []}
    family_labels: dict[str, list[str]] = {"Neural network": [], "Neural operator": []}
    for model in PLOT_MODEL_IDS:
        label, family, color, marker = MODEL_META[model]
        selected = sorted(
            [row for row in rows if row["model_id"] == model],
            key=lambda row: int(row["train_size"]),
        )
        line, = ax.plot(
            [int(row["train_size"]) for row in selected],
            [float(row[metric]) for row in selected],
            color=color,
            marker=marker,
            linewidth=2.9,
            markersize=14.0,
            markeredgecolor="white",
            markeredgewidth=1.9,
            linestyle="--" if family == "Neural network" else "-",
            label=label,
            zorder=3,
        )
        family_handles[family].append(line)
        family_labels[family].append(label)
    ax.set_yscale("log")
    if metric == "case_macro_mean_relative_rmse":
        ax.set_ylim(0.01, 0.30)
        major_ticks = (0.01, 0.02, 0.03, 0.05, 0.10, 0.20, 0.30)
    else:
        ax.set_ylim(0.05, 0.60)
        major_ticks = (0.05, 0.10, 0.20, 0.30, 0.50)
    ax.yaxis.set_major_locator(FixedLocator(major_ticks))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_xticks(TRAIN_SIZES)
    ax.set_xlim(22.0, 56.0)
    ax.set_xlabel("Number of training conditions")
    ax.set_ylabel(f"{ylabel} [log scale]")
    ax.set_title(title, pad=12)
    ax.tick_params(axis="both", which="major", labelsize=14, length=6, width=1.2)
    ax.grid(True, which="major", color="#D0D4D8", linewidth=0.85, zorder=0)
    ax.grid(True, which="minor", axis="y", color="#ECEFF1", linewidth=0.5, zorder=0)
    nn_legend = ax.legend(
        family_handles["Neural network"],
        family_labels["Neural network"],
        loc="upper center",
        bbox_to_anchor=(0.27, -0.17),
        ncol=3,
        frameon=False,
        title="Neural Networks",
        title_fontsize=14,
        markerscale=1.2,
    )
    ax.add_artist(nn_legend)
    ax.legend(
        family_handles["Neural operator"],
        family_labels["Neural operator"],
        loc="upper center",
        bbox_to_anchor=(0.77, -0.17),
        ncol=2,
        frameon=False,
        title="Neural Operators",
        title_fontsize=14,
        markerscale=1.2,
    )
    _save(fig, stem)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("runs/gec_ccp_training_size_ablation_v1/summary_all_models"),
    )
    parser.add_argument(
        "--global-mlp-spatial-root",
        type=Path,
        default=None,
        help=(
            "Optional n24/n36/n48/n54 spatial-summary root used to replace only "
            "Global MLP while retaining all other model results."
        ),
    )
    parser.add_argument(
        "--publication-dir",
        type=Path,
        default=None,
        help="Optional directory receiving publication-named figure and provenance copies.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.global_mlp_spatial_root is not None:
        original_csv = args.root / "case_macro_errors_by_training_size.csv"
        backup_csv = args.root / "case_macro_errors_by_training_size_original_global_mlp.csv"
        if original_csv.exists() and not backup_csv.exists():
            shutil.copy2(original_csv, backup_csv)
        for stem in (
            "all_models_case_macro_relative_rmse",
            "all_models_case_macro_relative_gradient_error",
        ):
            for suffix in (".png", ".pdf", ".svg"):
                original_plot = args.root / f"{stem}{suffix}"
                backup_plot = args.root / f"{stem}_original_global_mlp{suffix}"
                if original_plot.exists() and not backup_plot.exists():
                    shutil.copy2(original_plot, backup_plot)
    rows = _aggregate(
        args.root,
        global_mlp_spatial_root=args.global_mlp_spatial_root,
    )
    _write_csv(args.root / "case_macro_errors_by_training_size.csv", rows)
    _plot(
        rows,
        metric="case_macro_mean_relative_rmse",
        ylabel="Case-macro relative RMSE (%)",
        title="Field-value error vs. training-set size",
        stem=args.root / "all_models_case_macro_relative_rmse",
    )
    provenance = {
        "all_other_models_spatial_root": (args.root / "spatial").as_posix(),
        "global_mlp_spatial_root": (
            None
            if args.global_mlp_spatial_root is None
            else args.global_mlp_spatial_root.as_posix()
        ),
        "global_mlp_replaced": args.global_mlp_spatial_root is not None,
        "train_sizes": list(TRAIN_SIZES),
        "test_cases_per_model_and_size": 13,
        "plotted_model_ids": list(PLOT_MODEL_IDS),
        "excluded_from_plots": ["u_no", "deeponet_plasma"],
        "metrics": ["case_macro_relative_rmse", "case_macro_relative_gradient_error"],
        "y_scale": "log",
        "figure_size_inches": [11.0, 8.8],
        "height_to_width_ratio": 0.8,
    }
    (args.root / "case_macro_plot_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _plot(
        rows,
        metric="case_macro_mean_relative_gradient_error",
        ylabel="Case-macro relative gradient error (%)",
        title="Spatial-gradient error vs. training-set size",
        stem=args.root / "all_models_case_macro_relative_gradient_error",
    )
    global_note = (
        "Global MLP uses the validation-selected regularized run; the remaining plotted "
        "models use the original fixed-split ablation runs."
        if args.global_mlp_spatial_root is not None
        else "All models use the original fixed-split ablation runs."
    )
    report_lines = [
        "# GEC-CCP all-model case-macro errors",
        "",
        global_note,
        "All curves use the same 13 fixed interpolation-test cases.",
        "U-NO and DeepONet Plasma are retained in the numeric CSV but excluded from the publication plots.",
        "",
        "[![Case-macro relative RMSE](all_models_case_macro_relative_rmse.png)](all_models_case_macro_relative_rmse.png)",
        "",
        "[![Case-macro relative gradient error](all_models_case_macro_relative_gradient_error.png)](all_models_case_macro_relative_gradient_error.png)",
        "",
        "- [Current numeric results](case_macro_errors_by_training_size.csv)",
        "- [Plot provenance](case_macro_plot_provenance.json)",
    ]
    if args.global_mlp_spatial_root is not None:
        report_lines.append(
            "- [Pre-update results](case_macro_errors_by_training_size_original_global_mlp.csv)"
        )
    (args.root / "case_macro_index.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )
    if args.publication_dir is not None:
        _export_publication_bundle(args.root, args.publication_dir)
    print(args.root / "all_models_case_macro_relative_rmse.png")
    print(args.root / "all_models_case_macro_relative_gradient_error.png")


if __name__ == "__main__":
    main()
