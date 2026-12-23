#!/usr/bin/env python3
"""Summarize the complete 11-model GEC-CCP training-size ablation."""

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


FIELDS = ("ne", "ni", "Te", "phi")
TRAIN_SIZES = (24, 36, 48, 54)
MODEL_META = {
    "global_mlp": ("Global MLP", "Neural network", "#009E73", "o"),
    "global_resmlp": ("ResMLP", "Neural network", "#56B4E9", "s"),
    "global_densemlp": ("DenseMLP", "Neural network", "#0072B2", "^"),
    "unet": ("U-Net", "Neural network", "#CC79A7", "D"),
    "unetpp": ("U-Net++", "Neural network", "#E69F00", "P"),
    "fno": ("FNO", "Neural operator", "#0072B2", "o"),
    "ffno": ("FFNO", "Neural operator", "#56B4E9", "s"),
    "u_no": ("U-NO", "Neural operator", "#009E73", "^"),
    "cno": ("CNO", "Neural operator", "#E69F00", "D"),
    "deeponet_pod": ("POD-DeepONet", "Neural operator", "#D55E00", "P"),
    "deeponet_plasma": ("DeepONet Plasma", "Neural operator", "#CC79A7", "X"),
}
BASE_RUNS = {
    model: Path("runs/gec_ccp_nn_operator_comparison_v1/seed_412/n78") / model
    for model in ("global_mlp", "global_resmlp", "global_densemlp", "unet", "fno", "ffno", "u_no")
}
BASE_RUNS.update(
    {
        model: Path("runs/gec_ccp_nn_operator_comparison_v2_single_run_additions/seed_412/n78") / model
        for model in ("unetpp", "cno", "deeponet_plasma")
    }
)
BASE_RUNS["deeponet_pod"] = Path(
    "runs/gec_ccp_pod_branch_tuned_v2/final/seed_412/n78/deeponet_pod"
)
BASE_SPLIT = Path("configs/experimental/gec_ccp_global_mlp_regularized_v1/splits/interp_train_54_val11_test13.json")


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7,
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
        raise TypeError(f"expected mapping: {path}")
    return payload


def _read_one_csv(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f"expected one row in {path}, found {len(rows)}")
    return dict(rows[0])


def _run_root(run_root: Path, model: str, train_size: int) -> Path:
    return BASE_RUNS[model] if train_size == 54 else run_root / f"n{train_size}" / model


def _audit_splits(run_root: Path) -> list[dict[str, Any]]:
    base = _read_json(BASE_SPLIT)
    base_train = set(str(value) for value in base["train"])
    base_val = [str(value) for value in base["val"]]
    base_test = [str(value) for value in base["test"]]
    rows: list[dict[str, Any]] = []
    previous = base_train
    for train_size in (48, 36, 24):
        reference: dict[str, Any] | None = None
        for model in MODEL_META:
            split = _read_json(
                run_root / f"n{train_size}" / model / "preprocessing/split/split_interp_v1.json"
            )
            if reference is None:
                reference = split
            elif split != reference:
                raise ValueError(f"split mismatch at n{train_size}: {model}")
        assert reference is not None
        train = set(str(value) for value in reference["train"])
        row = {
            "train_size": train_size,
            "train_count": len(train),
            "val_count": len(reference["val"]),
            "test_count": len(reference["test"]),
            "nested_in_previous": train <= previous,
            "val_identical_to_n54": [str(value) for value in reference["val"]] == base_val,
            "test_identical_to_n54": [str(value) for value in reference["test"]] == base_test,
        }
        if not all(
            (
                row["train_count"] == train_size,
                row["val_count"] == 11,
                row["test_count"] == 13,
                row["nested_in_previous"],
                row["val_identical_to_n54"],
                row["test_identical_to_n54"],
            )
        ):
            raise ValueError(f"split audit failed: {row}")
        rows.append(row)
        previous = train
    return rows


def _result_rows(run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model, (label, family, _color, _marker) in MODEL_META.items():
        for train_size in TRAIN_SIZES:
            root = _run_root(run_root, model, train_size)
            raw = _read_one_csv(root / "leaderboard.csv")
            r2 = [float(raw[f"test_r2_{field}_plasma"]) for field in FIELDS]
            row: dict[str, Any] = {
                "model_id": model,
                "model": label,
                "family": family,
                "train_size": train_size,
                "mean_test_r2_plasma": float(np.mean(r2)),
                "spatial_quality_score": float(raw["surrogate_quality_score"]),
                "validation_selection_value": float(raw["validation_selection_value"]),
                "validation_selected_epoch": int(float(raw["validation_selected_epoch"])),
                "run_root": root.as_posix(),
            }
            for field, value in zip(FIELDS, r2):
                row[f"test_r2_{field}_plasma"] = value
            rows.append(row)
    lookup = {(row["model_id"], row["train_size"]): row for row in rows}
    for row in rows:
        baseline = lookup[(row["model_id"], 54)]
        row["mean_r2_delta_vs_n54"] = float(row["mean_test_r2_plasma"]) - float(
            baseline["mean_test_r2_plasma"]
        )
        row["spatial_quality_ratio_vs_n54"] = float(row["spatial_quality_score"]) / float(
            baseline["spatial_quality_score"]
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(
            stem.with_suffix(suffix),
            bbox_inches="tight",
            pad_inches=0.08,
            facecolor="white",
            transparent=False,
        )


def _plot_by_family(rows: list[dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.5), constrained_layout=True)
    for row_idx, family in enumerate(("Neural network", "Neural operator")):
        for model, (label, model_family, color, marker) in MODEL_META.items():
            if model_family != family:
                continue
            selected = sorted(
                [row for row in rows if row["model_id"] == model],
                key=lambda row: int(row["train_size"]),
            )
            x = [int(row["train_size"]) for row in selected]
            axes[row_idx, 0].plot(
                x,
                [float(row["mean_test_r2_plasma"]) for row in selected],
                color=color,
                marker=marker,
                linewidth=1.45,
                markersize=4.5,
                label=label,
            )
            axes[row_idx, 1].plot(
                x,
                [float(row["spatial_quality_score"]) for row in selected],
                color=color,
                marker=marker,
                linewidth=1.45,
                markersize=4.5,
                label=label,
            )
        axes[row_idx, 0].set_ylabel(f"{family}\nMean plasma-region $R^2$")
        axes[row_idx, 1].set_ylabel("Spatial quality score")
        axes[row_idx, 1].set_yscale("log")
        for ax in axes[row_idx]:
            ax.set_xticks(TRAIN_SIZES)
            ax.grid(True, which="major", color="#dddddd", linewidth=0.55)
            ax.legend(frameon=False, ncol=2)
    axes[0, 0].set_title("Field accuracy")
    axes[0, 1].set_title("Spatial-distribution error (lower is better)")
    for ax in axes[-1]:
        ax.set_xlabel("Number of training conditions")
    _save(fig, out_dir / "all_models_accuracy_vs_training_size")
    plt.close(fig)


def _plot_heatmaps(rows: list[dict[str, Any]], out_dir: Path) -> None:
    models = list(MODEL_META)
    lookup = {(row["model_id"], row["train_size"]): row for row in rows}
    r2 = np.asarray(
        [[float(lookup[(model, size)]["mean_test_r2_plasma"]) for size in TRAIN_SIZES] for model in models]
    )
    ratio = np.asarray(
        [[float(lookup[(model, size)]["spatial_quality_ratio_vs_n54"]) for size in TRAIN_SIZES] for model in models]
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 5.8), constrained_layout=True)
    images = (
        axes[0].imshow(r2, aspect="auto", cmap="viridis", vmin=min(0.9, float(r2.min())), vmax=1.0),
        axes[1].imshow(np.log10(ratio), aspect="auto", cmap="magma", vmin=-0.15, vmax=max(1.0, float(np.log10(ratio).max()))),
    )
    for ax, title in zip(axes, (r"Mean plasma-region $R^2$", "Spatial-score ratio vs n54")):
        ax.set_title(title)
        ax.set_xticks(range(len(TRAIN_SIZES)), labels=TRAIN_SIZES)
        ax.set_yticks(range(len(models)), labels=[MODEL_META[model][0] for model in models])
        ax.set_xlabel("Number of training conditions")
    for i in range(len(models)):
        for j in range(len(TRAIN_SIZES)):
            axes[0].text(j, i, f"{r2[i, j]:.3f}", ha="center", va="center", color="white", fontsize=7)
            axes[1].text(j, i, f"{ratio[i, j]:.2f}×", ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(images[0], ax=axes[0], fraction=0.035, pad=0.02)
    fig.colorbar(images[1], ax=axes[1], fraction=0.035, pad=0.02, label=r"$\log_{10}$(ratio)")
    _save(fig, out_dir / "all_models_accuracy_heatmaps")
    plt.close(fig)


def _write_selection_manifests(run_root: Path, out_dir: Path) -> None:
    fields = (
        "model_id", "family", "seed", "validation_selection_value", "validation_selection_mode",
        "validation_selection_reliable", "leaderboard", "run_root", "selection_split",
        "protocol_variant", "scaler_fit_split",
    )
    for train_size in TRAIN_SIZES:
        output: list[dict[str, Any]] = []
        for model, (_label, family, _color, _marker) in MODEL_META.items():
            root = _run_root(run_root, model, train_size)
            leaderboard = root / "leaderboard.csv"
            raw = _read_one_csv(leaderboard)
            output.append(
                {
                    "model_id": model,
                    "family": family.lower().replace(" ", "_"),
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
        with (out_dir / f"selection_manifest_n{train_size}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output)


def _spatial_summary(out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for train_size in TRAIN_SIZES:
        path = out_dir / "spatial" / f"n{train_size}" / "publication_field_plots.csv"
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8", newline="") as stream:
            raw_rows = list(csv.DictReader(stream))
        for model in MODEL_META:
            values = [float(row["rel_rmse"]) for row in raw_rows if row["model"] == model]
            if len(values) != len(FIELDS):
                raise ValueError(f"missing common-case fields: n{train_size} {model}")
            rows.append(
                {
                    "model_id": model,
                    "model": MODEL_META[model][0],
                    "family": MODEL_META[model][1],
                    "train_size": train_size,
                    "common_case_mean_relative_rmse": float(np.mean(values)),
                }
            )
    return rows


def _plot_spatial_heatmap(rows: list[dict[str, Any]], out_dir: Path) -> None:
    if not rows:
        return
    models = list(MODEL_META)
    lookup = {(row["model_id"], row["train_size"]): row for row in rows}
    values = np.asarray(
        [[float(lookup[(model, size)]["common_case_mean_relative_rmse"]) for size in TRAIN_SIZES] for model in models]
    )
    fig, ax = plt.subplots(figsize=(5.7, 5.7), constrained_layout=True)
    image = ax.imshow(np.log10(values), aspect="auto", cmap="magma")
    ax.set_xticks(range(len(TRAIN_SIZES)), labels=TRAIN_SIZES)
    ax.set_yticks(range(len(models)), labels=[MODEL_META[model][0] for model in models])
    ax.set_xlabel("Number of training conditions")
    ax.set_title("Common-test-case mean relative RMSE")
    for i in range(len(models)):
        for j in range(len(TRAIN_SIZES)):
            ax.text(j, i, f"{100.0 * values[i, j]:.1f}%", ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.025, label=r"$\log_{10}$(relative RMSE)")
    _save(fig, out_dir / "all_models_common_case_spatial_error")
    plt.close(fig)


def _write_index(out_dir: Path, rows: list[dict[str, Any]], spatial: list[dict[str, Any]]) -> None:
    lookup = {(row["model_id"], row["train_size"]): row for row in rows}
    spatial_lookup = (
        {(row["model_id"], row["train_size"]): row for row in spatial} if spatial else {}
    )
    lines = [
        "# GEC-CCP 全11モデル：学習条件数アブレーション",
        "",
        "本番validation 11件・test 13件を固定し、train 54・48・36・24件を同一seed 412で比較しています。",
        "",
        "[![All-model accuracy](all_models_accuracy_vs_training_size.png)](all_models_accuracy_vs_training_size.png)",
        "",
        "[精度ヒートマップ](all_models_accuracy_heatmaps.png)",
    ]
    if spatial:
        lines.extend(["", "[共通testケース空間誤差](all_models_common_case_spatial_error.png)"])
    case_macro_available = (out_dir / "case_macro_errors_by_training_size.csv").exists()
    if case_macro_available:
        lines.extend(
            [
                "",
                "## 全testケースのcase-macro誤差",
                "",
                "[![Case-macro relative RMSE](all_models_case_macro_relative_rmse.png)](all_models_case_macro_relative_rmse.png)",
                "",
                "[![Case-macro relative gradient error](all_models_case_macro_relative_gradient_error.png)](all_models_case_macro_relative_gradient_error.png)",
                "",
                "各case・各物性で相対誤差を計算し、4物性を均等平均してから固定test 13件を平均しています。勾配誤差は、両側の隣接点もplasmaである内部点だけを使い、マスク境界への人工的なゼロ落ちを除外しています。",
                "",
                "- [case-macro全数値CSV](case_macro_errors_by_training_size.csv)",
            ]
        )
    lines.extend(
        [
            "",
            "| Model | Family | n54 R² | n48 R² | n36 R² | n24 R² | n24 spatial ratio |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model, (label, family, _color, _marker) in MODEL_META.items():
        values = [lookup[(model, size)] for size in (54, 48, 36, 24)]
        lines.append(
            f"| {label} | {family} | "
            + " | ".join(f"{float(row['mean_test_r2_plasma']):.6f}" for row in values)
            + f" | {float(values[-1]['spatial_quality_ratio_vs_n54']):.2f}× |"
        )
    lines.extend(
        [
            "",
            "## 結論",
            "",
            "- U-NOは全学習数で平均test R²が最高で、24件でも0.998140を維持しました。FFNO（0.997556）、FNO（0.995714）が続きます。",
            "- 48件では主要モデルの平均R²低下は小さい一方、36件以下では空間誤差の増加が先に現れます。したがって、平均R²だけで学習データ削減を判断できません。",
            "- 24件の集約空間品質スコアは、54件比でU-NO 9.00倍、POD-DeepONet 8.03倍、FFNO 5.25倍、FNO 4.17倍へ悪化しました。U-NOの倍率が大きいのは、54件時の誤差が非常に小さいためでもあります。",
            "- Global MLPは学習数に対して単調に悪化しませんが、絶対精度と共通ケース誤差が一貫して低水準です。少数データへの頑健性ではなく、モデル容量不足による高い誤差床と解釈します。",
        ]
    )
    if spatial_lookup:
        lines.extend(
            [
                "",
                "共通testケース（4物性平均relative RMSE）の代表値：",
                "",
                "| Model | n54 | n48 | n36 | n24 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for model in ("u_no", "ffno", "fno", "cno", "deeponet_pod"):
            label = MODEL_META[model][0]
            values = [
                100.0 * float(spatial_lookup[(model, size)]["common_case_mean_relative_rmse"])
                for size in (54, 48, 36, 24)
            ]
            lines.append(f"| {label} | " + " | ".join(f"{value:.1f}%" for value in values) + " |")
    lines.extend(
        [
            "",
            "## 比較条件と解釈上の注意",
            "",
            "- 78条件をtrain 54 / validation 11 / test 13に分割した本番seed 412を基準に、trainだけをmaximinで48→36→24件へ入れ子状に間引きました。validationとtestのcase IDは全モデル・全学習数で同一です。",
            "- 各モデルのアーキテクチャ、損失、epochなどは採用済み54件設定を固定し、少数データ向けの再チューニングは行っていません。",
            "- 共通ケース空間誤差は1つの固定testケースを可視化比較した補助指標です。全test条件の傾向には集約空間品質スコアを併用してください。",
            "- seed 412の単一分割・各1学習の比較であり、モデル順位の統計的不確実性は評価していません。",
            "",
            "- [全数値CSV](all_models_accuracy_by_training_size.csv)",
            "- [固定split監査](fixed_split_audit.csv)",
            "- 空間分布: [54件](spatial/n54/index.md) / [48件](spatial/n48/index.md) / [36件](spatial/n36/index.md) / [24件](spatial/n24/index.md)",
            "",
        ]
    )
    (out_dir / "index.md").write_text("\n".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/gec_ccp_training_size_ablation_v1"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/gec_ccp_training_size_ablation_v1/summary_all_models"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    audit = _audit_splits(args.run_root)
    rows = _result_rows(args.run_root)
    _write_csv(args.out_dir / "fixed_split_audit.csv", audit)
    _write_csv(args.out_dir / "all_models_accuracy_by_training_size.csv", rows)
    _plot_by_family(rows, args.out_dir)
    _plot_heatmaps(rows, args.out_dir)
    _write_selection_manifests(args.run_root, args.out_dir)
    spatial = _spatial_summary(args.out_dir)
    if spatial:
        _write_csv(args.out_dir / "common_case_spatial_summary.csv", spatial)
        _plot_spatial_heatmap(spatial, args.out_dir)
    _write_index(args.out_dir, rows, spatial)
    print(args.out_dir / "index.md")


if __name__ == "__main__":
    main()
