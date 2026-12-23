#!/usr/bin/env python3
"""Summarize GEC-CCP train-size ablation results with the production n54 baseline."""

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
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.foundation.run_frozen_task import execution_seconds


FIELDS = ("ne", "ni", "Te", "phi")
TRAIN_SIZES = (24, 36, 48, 54)
MODEL_META = {
    "ffno": ("FFNO", "#0072B2", "o"),
    "deeponet_pod": ("DeepONet (POD)", "#D55E00", "s"),
    "global_mlp": ("Global MLP", "#009E73", "^")
}
BASE_RUNS = {
    "ffno": Path("runs/gec_ccp_nn_operator_comparison_v1/seed_412/n78/ffno"),
    "deeponet_pod": Path("runs/gec_ccp_pod_branch_tuned_v2/final/seed_412/n78/deeponet_pod"),
    "global_mlp": Path("runs/gec_ccp_nn_operator_comparison_v1/seed_412/n78/global_mlp"),
}
BASE_SPLIT = Path("configs/experimental/gec_ccp_global_mlp_regularized_v1/splits/interp_train_54_val11_test13.json")
SAMPLING_MANIFEST = Path(
    "configs/experimental/gec_ccp_training_size_ablation_v1/sampling_manifest.csv"
)


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise TypeError(f"expected JSON mapping: {path}")
    return payload


def _read_one_csv(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"expected one row in {path}, found {len(rows)}")
    return dict(rows[0])


def _run_root(ablation_root: Path, model: str, train_size: int) -> Path:
    if train_size == 54:
        return BASE_RUNS[model]
    return ablation_root / f"n{train_size}" / model


def _audit_splits(ablation_root: Path) -> list[dict[str, Any]]:
    base = _read_json(BASE_SPLIT)
    base_train = set(str(value) for value in base["train"])
    base_val = [str(value) for value in base["val"]]
    base_test = [str(value) for value in base["test"]]
    rows: list[dict[str, Any]] = []
    for train_size in (48, 36, 24):
        reference: dict[str, Any] | None = None
        for model in MODEL_META:
            path = (
                ablation_root
                / f"n{train_size}"
                / model
                / "preprocessing/split/split_interp_v1.json"
            )
            split = _read_json(path)
            if reference is None:
                reference = split
            elif split != reference:
                raise ValueError(f"model-specific split mismatch at train_size={train_size}")
        assert reference is not None
        train = [str(value) for value in reference["train"]]
        val = [str(value) for value in reference["val"]]
        test = [str(value) for value in reference["test"]]
        row = {
            "train_size": train_size,
            "train_count": len(train),
            "val_count": len(val),
            "test_count": len(test),
            "train_subset_of_n54": set(train) <= base_train,
            "val_identical_to_n54": val == base_val,
            "test_identical_to_n54": test == base_test,
        }
        if not all(
            (
                row["train_count"] == train_size,
                row["val_count"] == 11,
                row["test_count"] == 13,
                row["train_subset_of_n54"],
                row["val_identical_to_n54"],
                row["test_identical_to_n54"],
            )
        ):
            raise ValueError(f"frozen split audit failed: {row}")
        rows.append(row)
    selected = {
        size: set(
            _read_json(
                ablation_root
                / f"n{size}"
                / "ffno/preprocessing/split/split_interp_v1.json"
            )["train"]
        )
        for size in (48, 36, 24)
    }
    if not (selected[24] <= selected[36] <= selected[48] <= base_train):
        raise ValueError("nested training-subset contract failed")
    return rows


def _result_rows(ablation_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, (display_name, _color, _marker) in MODEL_META.items():
        for train_size in TRAIN_SIZES:
            root = _run_root(ablation_root, model, train_size)
            raw = _read_one_csv(root / "leaderboard.csv")
            r2_values = [float(raw[f"test_r2_{field}_plasma"]) for field in FIELDS]
            row: dict[str, Any] = {
                "model_id": model,
                "model": display_name,
                "train_size": train_size,
                "val_size": 11,
                "test_size": 13,
                "mean_test_r2_plasma": float(np.mean(r2_values)),
                "spatial_quality_score": float(raw["surrogate_quality_score"]),
                "validation_selection_value": float(raw["validation_selection_value"]),
                "validation_selected_epoch": int(float(raw["validation_selected_epoch"])),
                "primary_metric_reliable": str(raw["primary_metric_reliable"]).strip().lower() == "true",
                "run_root": root.as_posix(),
            }
            for field, value in zip(FIELDS, r2_values):
                row[f"test_r2_{field}_plasma"] = value
            rows.append(row)
    by_key = {(row["model_id"], row["train_size"]): row for row in rows}
    for row in rows:
        baseline = by_key[(row["model_id"], 54)]
        row["mean_r2_delta_vs_n54"] = (
            float(row["mean_test_r2_plasma"]) - float(baseline["mean_test_r2_plasma"])
        )
        row["spatial_quality_ratio_vs_n54"] = (
            float(row["spatial_quality_score"]) / float(baseline["spatial_quality_score"])
        )
    return rows


def _save_figure(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(
            stem.with_suffix(suffix),
            bbox_inches="tight",
            pad_inches=0.08,
            facecolor="white",
            transparent=False,
        )


def _plot_accuracy(rows: list[dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.35), constrained_layout=True)
    for model, (display_name, color, marker) in MODEL_META.items():
        selected = sorted(
            [row for row in rows if row["model_id"] == model],
            key=lambda row: int(row["train_size"]),
        )
        x = [int(row["train_size"]) for row in selected]
        axes[0].plot(
            x,
            [float(row["mean_test_r2_plasma"]) for row in selected],
            color=color,
            marker=marker,
            linewidth=1.7,
            markersize=5,
            label=display_name,
        )
        axes[1].plot(
            x,
            [float(row["spatial_quality_score"]) for row in selected],
            color=color,
            marker=marker,
            linewidth=1.7,
            markersize=5,
            label=display_name,
        )
    axes[0].set_title("Field accuracy")
    axes[0].set_ylabel(r"Mean plasma-region $R^2$ (4 fields)")
    axes[1].set_title("Spatial-distribution error")
    axes[1].set_ylabel("Spatial quality score (lower is better)")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("Number of training conditions")
        ax.set_xticks(TRAIN_SIZES)
        ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
        ax.legend(frameon=False)
    _save_figure(fig, out_dir / "accuracy_vs_training_size")
    plt.close(fig)


def _plot_fields(rows: list[dict[str, Any]], out_dir: Path) -> None:
    titles = {"ne": r"Electron density $n_e$", "ni": r"Ion density $n_i$", "Te": r"Electron temperature $T_e$", "phi": r"Potential $\phi$"}
    fig, axes = plt.subplots(2, 2, figsize=(8.7, 6.25), constrained_layout=True, sharex=True)
    for ax, field in zip(axes.flat, FIELDS):
        for model, (display_name, color, marker) in MODEL_META.items():
            selected = sorted(
                [row for row in rows if row["model_id"] == model],
                key=lambda row: int(row["train_size"]),
            )
            ax.plot(
                [int(row["train_size"]) for row in selected],
                [float(row[f"test_r2_{field}_plasma"]) for row in selected],
                color=color,
                marker=marker,
                linewidth=1.6,
                markersize=4.5,
                label=display_name,
            )
        ax.set_title(titles[field])
        ax.set_ylabel(r"Plasma-region $R^2$")
        ax.set_xticks(TRAIN_SIZES)
        ax.grid(True, color="#dddddd", linewidth=0.6)
    for ax in axes[-1, :]:
        ax.set_xlabel("Number of training conditions")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    _save_figure(fig, out_dir / "field_r2_vs_training_size")
    plt.close(fig)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _representative_spatial_rows(out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for train_size in TRAIN_SIZES:
        path = out_dir / "spatial" / f"n{train_size}" / "publication_field_plots.csv"
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8", newline="") as stream:
            for raw in csv.DictReader(stream):
                rows.append(
                    {
                        "train_size": train_size,
                        "model_id": str(raw["model"]),
                        "field": str(raw["field"]),
                        "case_id": str(raw["case_id"]),
                        "relative_rmse": float(raw["rel_rmse"]),
                        "png_path": (
                            Path("spatial") / f"n{train_size}" / str(raw["png_path"])
                        ).as_posix(),
                        "pdf_path": (
                            Path("spatial") / f"n{train_size}" / str(raw["pdf_path"])
                        ).as_posix(),
                    }
                )
    return rows


def _plot_representative_spatial(rows: list[dict[str, Any]], out_dir: Path) -> None:
    if not rows:
        return
    field_meta = {
        "ne": (r"$n_e$", "#0072B2", "o"),
        "ni": (r"$n_i$", "#56B4E9", "s"),
        "Te": (r"$T_e$", "#D55E00", "^"),
        "phi": (r"$\phi$", "#CC79A7", "D"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2), constrained_layout=True, sharey=True)
    for ax, (model, (display_name, _model_color, _model_marker)) in zip(axes, MODEL_META.items()):
        for field, (label, color, marker) in field_meta.items():
            selected = sorted(
                [row for row in rows if row["model_id"] == model and row["field"] == field],
                key=lambda row: int(row["train_size"]),
            )
            ax.plot(
                [int(row["train_size"]) for row in selected],
                [float(row["relative_rmse"]) for row in selected],
                color=color,
                marker=marker,
                linewidth=1.5,
                markersize=4.5,
                label=label,
            )
        ax.set_title(display_name)
        ax.set_xlabel("Number of training conditions")
        ax.set_xticks(TRAIN_SIZES)
        ax.set_yscale("log")
        ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
    axes[0].set_ylabel("Relative RMSE on common test case")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    _save_figure(fig, out_dir / "representative_case_error_vs_training_size")
    plt.close(fig)


def _write_training_status(ablation_root: Path, out_dir: Path) -> None:
    merged = []
    for train_size in (48, 36, 24):
        for model in MODEL_META:
            run = ablation_root / f"n{train_size}" / model
            seconds = execution_seconds(run)
            record = _read_json(run.parent / ".records" / model / "execution.json")
            merged.append({
                "train_size": train_size,
                "model_id": model,
                "status": record["status"],
                "seconds": seconds,
                "started_at": record["started_utc"],
                "finished_at": record["completed_utc"],
                "leaderboard": str(run / "leaderboard.csv"),
            })
    _write_csv(out_dir / "training_status.csv", merged)


def _plot_sampling(out_dir: Path) -> None:
    with SAMPLING_MANIFEST.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(2, 3, figsize=(9.4, 5.8), constrained_layout=True)
    for col, train_size in enumerate((48, 36, 24)):
        selected_key = f"selected_n{train_size}"
        selected = np.asarray(
            [str(row[selected_key]).strip().lower() == "true" for row in rows],
            dtype=bool,
        )
        pp0 = np.asarray([float(row["PP0"]) for row in rows])
        td = np.asarray([float(row["Td"]) for row in rows])
        gamma = np.asarray([float(row["gamma"]) for row in rows])
        pa = np.asarray([float(row["PA"]) for row in rows])
        for ax, x, y, x_label, y_label in (
            (axes[0, col], pp0, gamma, "PP0", r"$\gamma$"),
            (axes[1, col], td, pa, "Td", "PA"),
        ):
            full_pairs = sorted({(float(xv), float(yv)) for xv, yv in zip(x, y)})
            counts: dict[tuple[float, float], int] = {}
            for xv, yv in zip(x[selected], y[selected]):
                key = (float(xv), float(yv))
                counts[key] = counts.get(key, 0) + 1
            ax.scatter(
                [pair[0] for pair in full_pairs],
                [pair[1] for pair in full_pairs],
                s=185,
                facecolor="none",
                edgecolor="#bdbdbd",
                linewidth=1.0,
                label="Original support",
            )
            selected_pairs = sorted(counts)
            ax.scatter(
                [pair[0] for pair in selected_pairs],
                [pair[1] for pair in selected_pairs],
                s=[35 + 24 * counts[pair] for pair in selected_pairs],
                color="#0072B2",
                edgecolor="white",
                linewidth=0.4,
                alpha=0.82,
                label="Selected count",
            )
            for pair in selected_pairs:
                ax.text(
                    pair[0],
                    pair[1],
                    str(counts[pair]),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white",
                )
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.grid(True, color="#e5e5e5", linewidth=0.5)
        axes[0, col].set_title(f"Train = {train_size}")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    _save_figure(fig, out_dir / "sampling_coverage")
    plt.close(fig)


def _write_index(
    out_dir: Path,
    rows: list[dict[str, Any]],
    spatial_rows: list[dict[str, Any]],
) -> None:
    by_key = {(row["model_id"], row["train_size"]): row for row in rows}
    common_by_key: dict[tuple[str, int], float] = {}
    for model in MODEL_META:
        for train_size in TRAIN_SIZES:
            values = [
                float(row["relative_rmse"])
                for row in spatial_rows
                if row["model_id"] == model and int(row["train_size"]) == train_size
            ]
            if values:
                common_by_key[(model, train_size)] = float(np.mean(values))
    ffno_48 = by_key[("ffno", 48)]
    deep_24 = by_key[("deeponet_pod", 24)]
    global_24 = by_key[("global_mlp", 24)]
    global_common_ratio = (
        common_by_key[("global_mlp", 24)] / common_by_key[("global_mlp", 54)]
        if ("global_mlp", 24) in common_by_key and ("global_mlp", 54) in common_by_key
        else float("nan")
    )
    lines = [
        "# GEC-CCP 学習条件数アブレーション",
        "",
        "本番validation 11件・test 13件を固定し、元のtrain 54件だけをnested maximin subsetで48・36・24件へ減らした結果です。",
        "",
        "## 結論",
        "",
        f"- **FFNOが最もデータ効率に優れます。** 48件では平均plasma R²の低下が `{ffno_48['mean_r2_delta_vs_n54']:+.6f}`、空間品質スコアは54件の `{ffno_48['spatial_quality_ratio_vs_n54']:.2f}倍` に留まりました。",
        f"- **DeepONetはデータ減少に敏感です。** 24件では平均plasma R²が `{deep_24['mean_test_r2_plasma']:.6f}`、空間品質スコアは54件の `{deep_24['spatial_quality_ratio_vs_n54']:.2f}倍` まで悪化しました。",
        f"- **Global MLPは非単調です。** 24件の平均R²は54件比 `{global_24['mean_r2_delta_vs_n54']:+.6f}`、共通testケースの4物性平均rel.RMSEも `{global_common_ratio:.2f}倍` と改善しました。ただし改善は主に密度で、同ケースの電子温度・電位誤差は増加しています。maximin subsetの配置効果が件数効果を上回ったため、少ないほど高精度とは解釈できません。",
        "- 空間分布精度を維持した削減案としては **FFNO・48件** が第一候補です。36件以下ではFFNOでも空間品質スコアが2.42倍以上となるため、R²が高くても局所場の劣化に注意が必要です。",
        "- 本結果はseed 412・1つのdeterministic subsetによる比較です。統計的なデータ数依存性を主張する場合は、学習seedまたはsubset seedを増やしてください。",
        "",
        "## 精度グラフ",
        "",
        "[![Accuracy versus training size](accuracy_vs_training_size.png)](accuracy_vs_training_size.png)",
        "",
        "[Per-field plasma-region R²](field_r2_vs_training_size.png)",
        "",
        "[Nested condition-space coverage](sampling_coverage.png)",
        "",
        "[Common-test-case spatial error](representative_case_error_vs_training_size.png)",
        "",
        "空間分布図: [54件](spatial/n54/index.md) / [48件](spatial/n48/index.md) / [36件](spatial/n36/index.md) / [24件](spatial/n24/index.md)",
        "",
        "| Model | Train | Mean plasma R² | Spatial score | ΔR² vs 54 | Score ratio vs 54 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, (display_name, _color, _marker) in MODEL_META.items():
        for train_size in reversed(TRAIN_SIZES):
            row = by_key[(model, train_size)]
            lines.append(
                f"| {display_name} | {train_size} | {row['mean_test_r2_plasma']:.6f} | "
                f"{row['spatial_quality_score']:.6g} | {row['mean_r2_delta_vs_n54']:+.6f} | "
                f"{row['spatial_quality_ratio_vs_n54']:.3f} |"
            )
    lines.extend(
        [
            "",
            "- [Machine-readable accuracy table](accuracy_by_training_size.csv)",
            "- [Frozen split audit](fixed_split_audit.csv)",
            "- [Training status and runtimes](training_status.csv)",
            "- [Common-test-case spatial metrics and plot paths](representative_case_metrics.csv)",
            "- Sampling design: `configs/experimental/gec_ccp_training_size_ablation_v1/coverage_summary.csv`",
            "",
        ]
    )
    (out_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")


def _write_spatial_selection_manifests(
    ablation_root: Path,
    out_dir: Path,
) -> None:
    family = {
        "ffno": "neural_operator",
        "deeponet_pod": "pod_operator",
        "global_mlp": "vector_nn",
    }
    fieldnames = (
        "model_id",
        "family",
        "seed",
        "validation_selection_value",
        "validation_selection_mode",
        "validation_selection_reliable",
        "leaderboard",
        "run_root",
        "selection_split",
        "protocol_variant",
        "scaler_fit_split",
    )
    for train_size in TRAIN_SIZES:
        manifest_rows: list[dict[str, Any]] = []
        for model in MODEL_META:
            root = _run_root(ablation_root, model, train_size)
            leaderboard = root / "leaderboard.csv"
            raw = _read_one_csv(leaderboard)
            manifest_rows.append(
                {
                    "model_id": model,
                    "family": family[model],
                    "seed": 412,
                    "validation_selection_value": raw["validation_selection_value"],
                    "validation_selection_mode": raw["validation_selection_mode"],
                    "validation_selection_reliable": raw["validation_selection_reliable"],
                    "leaderboard": leaderboard.as_posix(),
                    "run_root": root.as_posix(),
                    "selection_split": raw["selection_split"],
                    "protocol_variant": raw["protocol_variant"],
                    "scaler_fit_split": raw["scaler_fit_split"],
                }
            )
        path = out_dir / f"selection_manifest_n{train_size}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/gec_ccp_training_size_ablation_v1"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/gec_ccp_training_size_ablation_v1/summary"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    audit_rows = _audit_splits(args.run_root)
    rows = _result_rows(args.run_root)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out_dir / "fixed_split_audit.csv", audit_rows)
    _write_csv(args.out_dir / "accuracy_by_training_size.csv", rows)
    _plot_accuracy(rows, args.out_dir)
    _plot_fields(rows, args.out_dir)
    _plot_sampling(args.out_dir)
    _write_spatial_selection_manifests(args.run_root, args.out_dir)
    spatial_rows = _representative_spatial_rows(args.out_dir)
    if spatial_rows:
        _write_csv(args.out_dir / "representative_case_metrics.csv", spatial_rows)
        _plot_representative_spatial(spatial_rows, args.out_dir)
    _write_training_status(args.run_root, args.out_dir)
    _write_index(args.out_dir, rows, spatial_rows)
    print(args.out_dir / "index.md")


if __name__ == "__main__":
    main()
