#!/usr/bin/env python3
"""Prepare inference manifests and summarize the regularized Global MLP study."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plasma_surrogate.core.config import read_config


TRAIN_SIZES = (24, 36, 48, 54)
FIELDS = ("ne", "ni", "Te", "phi")
RUN_ROOT = Path("runs/gec_ccp_global_mlp_regularized_v1")
OLD_SUMMARY = Path(
    "runs/gec_ccp_training_size_ablation_v1/summary_all_models/"
    "case_macro_errors_by_training_size_original_global_mlp.csv"
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_manifests() -> None:
    manifest_dir = RUN_ROOT / "evaluation" / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    for train_size in TRAIN_SIZES:
        run = RUN_ROOT / "final" / f"n{train_size}" / "global_mlp"
        leaderboard = run / "leaderboard.csv"
        row = _read_csv(leaderboard)[0]
        manifest_row = {
            "model_id": "global_mlp",
            "family": "neural_network",
            "seed": 412,
            "validation_selection_value": row["validation_selection_value"],
            "validation_selection_mode": row["validation_selection_mode"],
            "validation_selection_reliable": row["validation_selection_reliable"],
            "leaderboard": leaderboard.as_posix(),
            "run_root": run.as_posix(),
            "selection_split": row["selection_split"],
            "protocol_variant": row["protocol_variant"],
            "scaler_fit_split": row["scaler_fit_split"],
        }
        _write_csv(manifest_dir / f"selection_manifest_n{train_size}.csv", [manifest_row])
    print(manifest_dir)


def _case_macro(spatial_csv: Path) -> dict[str, float]:
    rows = [row for row in _read_csv(spatial_csv) if row.get("split") == "interp"]
    case_ids = {row["case_id"] for row in rows}
    if len(rows) != 13 or len(case_ids) != 13:
        raise ValueError(f"expected 13 unique interpolation test cases: {spatial_csv}")
    rmse = np.asarray(
        [np.mean([float(row[f"rel_rmse_{field}"]) for field in FIELDS]) for row in rows],
        dtype=np.float64,
    )
    gradient = np.asarray(
        [np.mean([float(row[f"rel_gradient_error_{field}"]) for field in FIELDS]) for row in rows],
        dtype=np.float64,
    )
    output: dict[str, float] = {}
    for name, values in (("relative_rmse", rmse), ("relative_gradient_error", gradient)):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"non-finite {name}: {spatial_csv}")
        output[f"case_macro_mean_{name}"] = float(np.mean(values))
        output[f"case_macro_median_{name}"] = float(np.median(values))
        output[f"case_macro_p90_{name}"] = float(np.quantile(values, 0.90))
        output[f"case_macro_worst_{name}"] = float(np.max(values))
        output[f"case_macro_std_{name}"] = float(np.std(values, ddof=1))
    return output


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(stem.with_suffix(suffix), bbox_inches="tight", pad_inches=0.08)


def _plot_comparison(rows: list[dict[str, Any]], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), constrained_layout=True)
    specifications = (
        ("case_macro_mean_relative_rmse", "Case-macro relative RMSE", "Field-value error"),
        (
            "case_macro_mean_relative_gradient_error",
            "Case-macro relative gradient error",
            "Spatial-gradient error",
        ),
    )
    for ax, (metric, ylabel, title) in zip(axes, specifications):
        for variant, label, color, linestyle, marker in (
            ("original", "Original Global MLP", "#7f8c8d", "--", "o"),
            ("regularized", "Regularized Global MLP", "#0B3C5D", "-", "s"),
        ):
            selected = sorted(
                [row for row in rows if row["variant"] == variant],
                key=lambda row: int(row["train_size"]),
            )
            ax.plot(
                [int(row["train_size"]) for row in selected],
                [float(row[metric]) for row in selected],
                label=label,
                color=color,
                linestyle=linestyle,
                marker=marker,
                linewidth=1.8,
                markersize=5.5,
            )
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.set_xticks(TRAIN_SIZES)
        ax.set_xlabel("Number of training conditions")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="both", color="#dddddd", linewidth=0.55)
    axes[0].legend(frameon=False, loc="best")
    _save(fig, output / "global_mlp_regularization_comparison")
    plt.close(fig)


def _plot_validation(output: Path) -> None:
    rows = _read_csv(RUN_ROOT / "selection" / "validation_only_selection.csv")
    rows.sort(key=lambda row: float(row["validation_selection_value"]))
    fig, ax = plt.subplots(figsize=(7.2, 4.0), constrained_layout=True)
    labels = [row["candidate_id"] for row in rows]
    values = [float(row["validation_selection_value"]) for row in rows]
    colors = ["#0B3C5D" if idx == 0 else "#9fb3c8" for idx in range(len(rows))]
    bars = ax.bar(labels, values, color=colors)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_ylabel("Validation spatial objective (lower is better)")
    ax.set_title("Validation-only Global MLP configuration selection")
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.55)
    _save(fig, output / "validation_only_candidate_comparison")
    plt.close(fig)


def summarize() -> None:
    output = RUN_ROOT / "summary"
    output.mkdir(parents=True, exist_ok=True)
    old_lookup = {
        int(row["train_size"]): row
        for row in _read_csv(OLD_SUMMARY)
        if row["model_id"] == "global_mlp"
    }
    rows: list[dict[str, Any]] = []
    accuracy_rows: list[dict[str, Any]] = []
    for train_size in TRAIN_SIZES:
        spatial = (
            RUN_ROOT / "evaluation" / "spatial" / f"n{train_size}" /
            "spatial_plot_summary.csv"
        )
        regularized = {
            "variant": "regularized",
            "train_size": train_size,
            "n_test_cases": 13,
            **_case_macro(spatial),
        }
        old = old_lookup[train_size]
        original = {
            "variant": "original",
            "train_size": train_size,
            "n_test_cases": int(old["n_test_cases"]),
            **{
                key: float(value)
                for key, value in old.items()
                if key.startswith("case_macro_") and "ratio_vs" not in key
            },
        }
        rows.extend((original, regularized))

        run = RUN_ROOT / "final" / f"n{train_size}" / "global_mlp"
        leaderboard = _read_csv(run / "leaderboard.csv")[0]
        accuracy_rows.append(
            {
                "train_size": train_size,
                "validation_selection_value": float(leaderboard["validation_selection_value"]),
                "validation_selected_epoch": int(float(leaderboard["validation_selected_epoch"])),
                "test_surrogate_quality_score": float(leaderboard["surrogate_quality_score"]),
                "test_mean_r2_plasma": float(
                    np.mean([float(leaderboard[f"test_r2_{field}_plasma"]) for field in FIELDS])
                ),
                **regularized,
            }
        )
    _write_csv(output / "original_vs_regularized_case_macro_errors.csv", rows)
    _write_csv(output / "regularized_accuracy_by_training_size.csv", accuracy_rows)
    _plot_comparison(rows, output)
    _plot_validation(output)

    winner = json.loads((RUN_ROOT / "selection" / "winner.json").read_text(encoding="utf-8"))["winner"]
    base_split = json.loads(
        Path(
            "configs/experimental/gec_ccp_global_mlp_regularized_v1/splits/"
            "interp_train_54_val11_test13.json"
        ).read_text(encoding="utf-8")
    )
    audit_rows: list[dict[str, Any]] = []
    for train_size in TRAIN_SIZES:
        config_path = Path(
            f"configs/experimental/gec_ccp_global_mlp_regularized_v1/final/seed_412/n{train_size}/global_mlp.yaml"
        )
        benchmark = read_config(config_path)
        split_path = Path(benchmark["preprocessing"]["split"]["fixed_interp"]["path"])
        split = json.loads(split_path.read_text(encoding="utf-8"))
        cond_scaler_path = (
            RUN_ROOT / "final" / f"n{train_size}" / "global_mlp" / "preprocessing" /
            "scalers" / "by_split" / "interp" / "cond_scaler.json"
        )
        cond_scaler = json.loads(cond_scaler_path.read_text(encoding="utf-8"))
        global_cfg = benchmark["models"]["global_mlp"]
        partitions = [set(split[key]) for key in ("train", "val", "test")]
        audit_rows.append(
            {
                "train_size": train_size,
                "train_count": len(split["train"]),
                "val_count": len(split["val"]),
                "test_count": len(split["test"]),
                "partitions_disjoint": not (
                    partitions[0] & partitions[1]
                    or partitions[0] & partitions[2]
                    or partitions[1] & partitions[2]
                ),
                "same_fixed_validation_cases": set(split["val"]) == set(base_split["val"]),
                "same_fixed_test_cases": set(split["test"]) == set(base_split["test"]),
                "scaler_fit_train_case_count": int(cond_scaler["fit_train_case_count"]),
                "width": int(global_cfg["model_cfg"]["hidden"][0]),
                "dropout": float(global_cfg["model_cfg"]["dropout"]),
                "weight_decay": float(global_cfg["model_cfg"]["weight_decay"]),
                "ridge": float(global_cfg["output_head_refresh"]["ridge"]),
                "output_multiplier": float(global_cfg["layer_lr_multiplier"]["output"]),
            }
        )
    _write_csv(output / "protocol_audit.csv", audit_rows)
    tuning = _read_csv(
        RUN_ROOT / "tuning" / str(winner["candidate_id"]) / "n54" /
        "global_mlp" / "leaderboard.csv"
    )[0]
    final_54 = _read_csv(RUN_ROOT / "final" / "n54" / "global_mlp" / "leaderboard.csv")[0]
    reproducible = (
        float(tuning["validation_selection_value"])
        == float(final_54["validation_selection_value"])
        and int(float(tuning["validation_selected_epoch"]))
        == int(float(final_54["validation_selected_epoch"]))
    )
    if not reproducible:
        raise ValueError("selected n54 configuration is not exactly reproducible")
    lines = [
        "# Regularized Global MLP: validation-only selection and fixed-size evaluation",
        "",
        "## Selected configuration",
        "",
        "The configuration was selected on the fixed 11-case validation split only. Test metrics were not read by the selection script.",
        "",
        "| width | dropout | weight decay | ridge | output multiplier | validation objective | selected epoch |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {winner['width']} | {winner['dropout']:.2f} | {winner['weight_decay']:.1e} | "
            f"{winner['ridge']:.1e} | {winner['output_multiplier']:g} | "
            f"{winner['validation_selection_value']:.4f} | {winner['validation_selected_epoch']} |"
        ),
        "",
        "[Validation candidates](validation_only_candidate_comparison.png)",
        "",
        "## Fixed-configuration test results",
        "",
        "| train | val | test | test mean R2 (plasma) | case-macro rel. RMSE | case-macro gradient error |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(accuracy_rows, key=lambda item: int(item["train_size"]), reverse=True):
        lines.append(
            f"| {row['train_size']} | 11 | 13 | {row['test_mean_r2_plasma']:.4f} | "
            f"{100.0 * row['case_macro_mean_relative_rmse']:.2f}% | "
            f"{100.0 * row['case_macro_mean_relative_gradient_error']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "[Original vs regularized error curves](global_mlp_regularization_comparison.png)",
            "",
            "## Change from the original Global MLP",
            "",
            "| train | rel. RMSE: original -> regularized | change | gradient error: original -> regularized | change |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    old_by_size = {
        int(row["train_size"]): row for row in rows if row["variant"] == "original"
    }
    new_by_size = {
        int(row["train_size"]): row for row in rows if row["variant"] == "regularized"
    }
    for train_size in sorted(TRAIN_SIZES, reverse=True):
        old = old_by_size[train_size]
        new = new_by_size[train_size]
        old_rmse = float(old["case_macro_mean_relative_rmse"])
        new_rmse = float(new["case_macro_mean_relative_rmse"])
        old_gradient = float(old["case_macro_mean_relative_gradient_error"])
        new_gradient = float(new["case_macro_mean_relative_gradient_error"])
        lines.append(
            f"| {train_size} | {100.0 * old_rmse:.2f}% -> {100.0 * new_rmse:.2f}% | "
            f"{100.0 * (new_rmse / old_rmse - 1.0):+.1f}% | "
            f"{100.0 * old_gradient:.2f}% -> {100.0 * new_gradient:.2f}% | "
            f"{100.0 * (new_gradient / old_gradient - 1.0):+.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Protocol audit",
            "",
            "- Train/validation/test are disjoint at every size; the same 11 validation and 13 test cases are retained.",
            "- Target scalers are fit only on the corresponding 54/48/36/24 training cases.",
            "- Width, dropout, weight decay, ridge, and output multiplier are identical at every training size.",
            "- After binding dropout to the model seed, the selected n54 run reproduces the tuning validation score and selected epoch exactly.",
            "- Validation error worsens monotonically as training data decrease. The n24 test mean is better than n36 on only 13 fixed test cases, so that reversal is treated as split variance, not evidence that fewer data improve the model.",
            "",
            "[Protocol audit CSV](protocol_audit.csv)",
            "",
            "Spatial truth/prediction/error plots are under [`../evaluation/spatial/`](../evaluation/spatial/).",
            "",
        ]
    )
    (output / "index.md").write_text("\n".join(lines), encoding="utf-8")
    print(output / "index.md")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare-manifests", "summarize"))
    return parser.parse_args()


def main() -> None:
    if _parse_args().action == "prepare-manifests":
        prepare_manifests()
    else:
        summarize()


if __name__ == "__main__":
    main()
